package controller

import (
	"fmt"
	"strconv"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
)

// Communication-aware scaling model.
//
// The Amdahl model fits one penalty alpha, which assumes the overhead grows linearly
// with the node count. Data-parallel training does not behave that way: a ring
// AllReduce costs 2(n-1) latency hops plus 2(n-1)/n of the gradient volume per step,
// so efficiency drops sharply at the first added node and then flattens. This model
// builds the predicted time from the per-step costs the training script measures:
//
//	T(n)    = serial(n) + steps(n) * step(n)
//	steps(n) = W / (samplesPerNodeStep * n)
//	step(n)  = compute + dataload + AR(n)
//	AR(n)    = 2(n-1) * L + 2(n-1)/n * S / B        (0 at n = 1)
//
// compute and dataload are the measured per-step means of the series; serial is
// wall-clock training time minus the training loop (model load, evaluation, save);
// S is the gradient volume on the wire (halved for a bf16 exchange); L and 1/B are
// fitted by least squares to the measured AllReduce time per step of multi-node runs
// on the same machine type. The offline prototype is CommModel in
// script/solver_whatif.py; both implement the same equations.
//
// A second form of AR(n), selected with scalingModel "bytes":
//
//	AR(n) = S * (a + b * (n-2))    for n >= 2, 0 at n = 1
//
// Time proportional to the bytes exchanged, with a per-byte cost a at two nodes that
// grows by b for every further node. Zero at one node and proportionality to the bytes
// follow from the algorithm and from the measured bf16 runs (AllReduce time halves
// with the bytes); the linear growth is fitted, not derived: the ring cost model above
// predicts a per-byte cost that levels off, and a per-hop term that does not shrink
// with the bytes, and the E3 series contradicted both (docs/PROJECT.md section 2).

// commParams holds a fitted communication-aware model for one job.
type commParams struct {
	compute, dataload float64 // seconds per optimizer step and node
	perNode           float64 // samples per node per optimizer step
	gradBytes         float64 // gradient size in bytes (fp32)
	wireFactor        float64 // share of gradBytes on the wire for the job being solved
	work              float64 // total samples W
	latency           float64 // L: seconds per ring hop and optimizer step
	invBandwidth      float64 // 1/B: seconds per GB on the wire
	serialMulti       float64 // serial seconds for n > 1
	serialSingle      float64 // serial seconds for n = 1
	// form selects AR(n): commFormRing (L and 1/B) or commFormBytes (byteCost, byteGrowth).
	form        string
	byteCost    float64 // a: seconds per GB on the wire at two nodes
	byteGrowth  float64 // b: seconds per GB added by every node beyond two
	hasMulti    bool
	hasSingle   bool
	networkRuns int // multi-node runs the network fit used
}

// wireFactor is the fraction of the fp32 gradient volume sent for a dtype.
func wireFactor(dtype string) float64 {
	if dtype == "bf16" {
		return 0.5
	}
	return 1.0
}

func (c *commParams) allReduce(n float64) float64 {
	if n <= 1 {
		return 0
	}
	if c.form == commFormBytes {
		return c.gradBytes * c.wireFactor / 1e9 * (c.byteCost + c.byteGrowth*(n-2))
	}
	hops := 2 * (n - 1)
	gb := 2 * (n - 1) / n * c.gradBytes * c.wireFactor / 1e9
	return hops*c.latency + gb*c.invBandwidth
}

// Forms of the AllReduce cost (commParams.form).
const (
	commFormRing  = "ring"
	commFormBytes = "bytes"
)

func (c *commParams) serial(n float64) float64 {
	switch {
	case n > 1 && c.hasMulti:
		return c.serialMulti
	case n <= 1 && c.hasSingle:
		return c.serialSingle
	case c.hasMulti:
		return c.serialMulti
	default:
		return c.serialSingle
	}
}

// predict returns the predicted wall-clock training seconds at n nodes.
func (c *commParams) predict(n float64) float64 {
	steps := c.work / (c.perNode * n)
	return c.serial(n) + steps*(c.compute+c.dataload+c.allReduce(n))
}

// describe is the parameter summary for events and logs.
func (c *commParams) describe() string {
	if c.form == commFormBytes {
		return fmt.Sprintf("compute %.2fs + dataload %.3fs per step, AllReduce %.3fs/GB at 2 nodes + %.3fs/GB per further node from %d multi-node runs, serial %.0fs",
			c.compute, c.dataload, c.byteCost, c.byteGrowth, c.networkRuns, c.serial(2))
	}
	bw := "unknown"
	if c.invBandwidth > 0 {
		bw = fmt.Sprintf("%.0f MB/s", 1e3/c.invBandwidth)
	}
	return fmt.Sprintf("compute %.2fs + dataload %.3fs per step, AllReduce L=%.0fms/hop B=%s from %d multi-node runs, serial %.0fs",
		c.compute, c.dataload, c.latency*1e3, bw, c.networkRuns, c.serial(2))
}

// stepEntry is a history entry with its per-step fields parsed.
type stepEntry struct {
	nodes                   float64
	compute, dataload, ar   float64
	inner, training, work   float64
	perNode                 float64
	gradBytes, wireFraction float64
}

// parseStepEntry returns the per-step view of a history entry, or false when the
// entry was written without per-step measurements (older operator or uninstrumented run).
func parseStepEntry(h trainingv1.DistributedTrainingHistorySpec) (stepEntry, bool) {
	f := func(s string) (float64, bool) {
		if s == "" {
			return 0, false
		}
		v, err := strconv.ParseFloat(s, 64)
		return v, err == nil
	}
	compute, ok1 := f(h.StepComputeSeconds)
	dataload, ok2 := f(h.StepDataloadSeconds)
	ar, ok3 := f(h.StepAllReduceSeconds)
	inner, ok4 := f(h.InnerSeconds)
	if !ok1 || !ok2 || !ok3 || !ok4 || h.SamplesPerNodeStep <= 0 || h.GradSizeBytes <= 0 || compute <= 0 {
		return stepEntry{}, false
	}
	return stepEntry{
		nodes:        float64(h.Nodes),
		compute:      compute,
		dataload:     dataload,
		ar:           ar,
		inner:        inner,
		training:     h.TrainingSeconds.AsApproximateFloat64(),
		work:         h.TotalWork.AsApproximateFloat64(),
		perNode:      float64(h.SamplesPerNodeStep),
		gradBytes:    float64(h.GradSizeBytes),
		wireFraction: wireFactor(h.GradCommDtype),
	}, true
}

// estimateCommModel fits the communication-aware model. series is the history of the
// job's config hash (compute, data load, serial time, work); network is every history
// entry of the same machine type (any config hash), from which the multi-node runs fit
// the AllReduce cost — the interconnect is a property of the cluster, not the workload.
// jobDtype is the gradient dtype of the job being solved. Returns nil and the reason
// when the history cannot support the model.
func estimateCommModel(series, network []trainingv1.DistributedTrainingHistorySpec, jobDtype string) (*commParams, string) {
	return estimateCommModelForm(series, network, jobDtype, commFormRing)
}

// estimateCommModelForm is estimateCommModel with the form of the AllReduce cost chosen.
func estimateCommModelForm(
	series, network []trainingv1.DistributedTrainingHistorySpec, jobDtype, form string,
) (*commParams, string) {
	var es []stepEntry
	for _, h := range series {
		if e, ok := parseStepEntry(h); ok {
			es = append(es, e)
		}
	}
	if len(es) == 0 {
		return nil, "no history entry of this configuration carries per-step measurements"
	}
	var net []stepEntry
	for _, h := range network {
		if e, ok := parseStepEntry(h); ok && e.nodes > 1 && e.ar > 0 {
			net = append(net, e)
		}
	}
	if len(net) == 0 {
		return nil, "no multi-node run of this machine type carries per-step measurements"
	}

	cp := &commParams{wireFactor: wireFactor(jobDtype), networkRuns: len(net), form: form}
	var multiSer, singleSer []float64
	for _, e := range es {
		cp.compute += e.compute
		cp.dataload += e.dataload
		cp.perNode += e.perNode
		cp.gradBytes += e.gradBytes
		cp.work += e.work
		if e.nodes > 1 {
			multiSer = append(multiSer, e.training-e.inner)
		} else {
			singleSer = append(singleSer, e.training-e.inner)
		}
	}
	k := float64(len(es))
	cp.compute /= k
	cp.dataload /= k
	cp.perNode /= k
	cp.gradBytes /= k
	cp.work /= k
	if len(multiSer) > 0 {
		cp.serialMulti, cp.hasMulti = average(multiSer), true
	}
	if len(singleSer) > 0 {
		cp.serialSingle, cp.hasSingle = average(singleSer), true
	}
	if form == commFormBytes {
		cp.byteCost, cp.byteGrowth = fitBytes(net)
		if cp.byteCost <= 0 {
			return nil, "network fit failed (no positive per-byte cost)"
		}
		return cp, ""
	}
	cp.latency, cp.invBandwidth = fitNetwork(net)
	if cp.invBandwidth <= 0 {
		return nil, "network fit failed (no positive bandwidth)"
	}
	return cp, ""
}

// fitBytes fits AR = gb*a + gb*(n-2)*b by least squares, gb = wire bytes in GB. Two
// parameters need two distinct node counts and a > 0, b >= 0; otherwise b = 0 and a is
// fitted through the origin.
func fitBytes(net []stepEntry) (byteCost, byteGrowth float64) {
	var sxx, syy, sxy, sxt, syt float64
	distinct := map[float64]bool{}
	for _, e := range net {
		x := e.gradBytes * e.wireFraction / 1e9
		y := x * (e.nodes - 2)
		sxx += x * x
		syy += y * y
		sxy += x * y
		sxt += x * e.ar
		syt += y * e.ar
		distinct[e.nodes] = true
	}
	if len(distinct) >= 2 {
		if det := sxx*syy - sxy*sxy; det > 0 {
			a := (syy*sxt - sxy*syt) / det
			b := (sxx*syt - sxy*sxt) / det
			if a > 0 && b >= 0 {
				return a, b
			}
		}
	}
	if sxx == 0 {
		return 0, 0
	}
	return sxt / sxx, 0
}

// fitNetwork fits AR = hops*L + gb*invB by least squares, where hops = 2(n-1) and
// gb = 2(n-1)/n * wire bytes in GB. Two parameters need two distinct node counts and a
// physical solution (L >= 0, invB > 0); otherwise the fit is bandwidth only through the
// origin (L = 0).
func fitNetwork(net []stepEntry) (latency, invBandwidth float64) {
	var sxx, syy, sxy, sxt, syt float64
	distinct := map[float64]bool{}
	for _, e := range net {
		x := 2 * (e.nodes - 1)
		y := 2 * (e.nodes - 1) / e.nodes * e.gradBytes * e.wireFraction / 1e9
		sxx += x * x
		syy += y * y
		sxy += x * y
		sxt += x * e.ar
		syt += y * e.ar
		distinct[e.nodes] = true
	}
	if len(distinct) >= 2 {
		if det := sxx*syy - sxy*sxy; det > 0 {
			l := (syy*sxt - sxy*syt) / det
			ib := (sxx*syt - sxy*sxt) / det
			if l >= 0 && ib > 0 {
				return l, ib
			}
		}
	}
	if syy == 0 {
		return 0, 0
	}
	return 0, syt / syy
}
