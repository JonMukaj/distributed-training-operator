package controller

import (
	"fmt"
	"math"
	"testing"

	"k8s.io/apimachinery/pkg/api/resource"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
)

type stepFixture struct {
	nodes                                  int32
	compute, dataload, ar, inner, training string
}

const (
	e1GradBytes = 1621336064
	e1Work      = 35840
)

// e1Fixture holds the archived E1 batch-16 runs (results/e1-n*-b16).
var e1Fixture = []stepFixture{
	{nodes: 1, compute: "3.0538970437518267", dataload: "0.04443721624087867", ar: "0.0", inner: "434.5516", training: "460.0"},
	{nodes: 2, compute: "2.932468095508857", dataload: "0.04721016258208913", ar: "3.1794255261777047", inner: "436.9754", training: "512.0"},
	{nodes: 5, compute: "2.99870687727687", dataload: "0.06948496019999766", ar: "5.367254658203126", inner: "245.245", training: "344.0"},
	{nodes: 7, compute: "2.971163070107525", dataload: "0.05767474929412481", ar: "6.343265438304227", inner: "197.9067", training: "302.0"},
	{nodes: 10, compute: "2.969956444156263", dataload: "0.07685260900000851", ar: "9.286788396661931", inner: "174.627", training: "279.0"},
}

func historyFrom(fx []stepFixture, skipNodes int32) []trainingv1.DistributedTrainingHistorySpec {
	var out []trainingv1.DistributedTrainingHistorySpec
	for _, f := range fx {
		if f.nodes == skipNodes {
			continue
		}
		out = append(out, trainingv1.DistributedTrainingHistorySpec{
			Nodes:                f.nodes,
			MachineType:          "n3-A100x1-spot",
			TrainingSeconds:      resource.MustParse(f.training),
			TotalWork:            *resource.NewQuantity(e1Work, resource.DecimalSI),
			GradSizeBytes:        e1GradBytes,
			SamplesPerNodeStep:   256,
			InnerSeconds:         f.inner,
			StepComputeSeconds:   f.compute,
			StepDataloadSeconds:  f.dataload,
			StepAllReduceSeconds: f.ar,
		})
	}
	return out
}

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

// TestCommModelMatchesPrototype locks the Go model to the offline prototype
// (script/solver_whatif.py CommModel): same fit, same predictions on the E1 archives.
func TestCommModelMatchesPrototype(t *testing.T) {
	cases := []struct {
		heldOut          int32
		wantT, wantL, ib float64
	}{
		{5, 338.9015781327793, 0.2746082067060435, 1.346673162048792},
		{10, 235.9119013786442, 0.11215610492815263, 1.7722894484302252},
	}
	for _, c := range cases {
		h := historyFrom(e1Fixture, c.heldOut)
		cp, why := estimateCommModel(h, h, "fp32")
		if cp == nil {
			t.Fatalf("held-out %d: no model: %s", c.heldOut, why)
		}
		if !near(cp.latency, c.wantL, 1e-6) || !near(cp.invBandwidth, c.ib, 1e-6) {
			t.Errorf("held-out %d: L=%v invB=%v, want %v %v", c.heldOut, cp.latency, cp.invBandwidth, c.wantL, c.ib)
		}
		if got := cp.predict(float64(c.heldOut)); !near(got, c.wantT, 0.01) {
			t.Errorf("held-out %d: predicted %.4f s, prototype %.4f s", c.heldOut, got, c.wantT)
		}
	}
	all := historyFrom(e1Fixture, -1)
	cp, _ := estimateCommModel(all, all, "fp32")
	if got := cp.predict(2); !near(got, 490.77647184449495, 0.01) {
		t.Errorf("all points, n=2: %.4f, prototype 490.7765", got)
	}
	if got := cp.predict(10); !near(got, 262.27357333759505, 0.01) {
		t.Errorf("all points, n=10: %.4f, prototype 262.2736", got)
	}
}

// TestCommModelRecoversSyntheticNetwork: history generated from known parameters is
// fitted back exactly, and a bf16 job is predicted with half the wire volume.
func TestCommModelRecoversSyntheticNetwork(t *testing.T) {
	const c, d, lat, invB, serMulti, serSingle = 3.0, 0.05, 0.25, 1.4, 95.0, 25.0
	ar := func(n, wire float64) float64 {
		if n == 1 {
			return 0
		}
		return 2*(n-1)*lat + 2*(n-1)/n*e1GradBytes*wire/1e9*invB
	}
	total := func(n, wire float64) (inner, training float64) {
		inner = e1Work / (256 * n) * (c + d + ar(n, wire))
		ser := serMulti
		if n == 1 {
			ser = serSingle
		}
		return inner, inner + ser
	}
	fx := make([]stepFixture, 0, 4)
	for _, n := range []float64{1, 2, 5, 10} {
		in, tr := total(n, 1)
		fx = append(fx, stepFixture{nodes: int32(n), compute: "3", dataload: "0.05",
			ar: fmt.Sprintf("%.12f", ar(n, 1)), inner: fmt.Sprintf("%.9f", in), training: fmt.Sprintf("%.9f", tr)})
	}
	h := historyFrom(fx, -1)
	cp, why := estimateCommModel(h, h, "fp32")
	if cp == nil {
		t.Fatal(why)
	}
	if !near(cp.latency, lat, 1e-6) || !near(cp.invBandwidth, invB, 1e-6) {
		t.Errorf("fit L=%v invB=%v, want %v %v", cp.latency, cp.invBandwidth, lat, invB)
	}
	for _, n := range []float64{2, 3, 7} {
		_, want := total(n, 1)
		if got := cp.predict(n); !near(got, want, 1e-3) {
			t.Errorf("n=%v: %.4f, want %.4f", n, got, want)
		}
	}
	bf, _ := estimateCommModel(h, h, "bf16")
	_, want := total(4, 0.5)
	if got := bf.predict(4); !near(got, want, 1e-3) {
		t.Errorf("bf16 n=4: %.4f, want %.4f", got, want)
	}
}

func TestCommModelFallbacks(t *testing.T) {
	plain := []trainingv1.DistributedTrainingHistorySpec{{Nodes: 2, GradSizeBytes: e1GradBytes}}
	if cp, why := estimateCommModel(plain, plain, "fp32"); cp != nil || why == "" {
		t.Errorf("entries without per-step fields must not build a model (got %v, %q)", cp, why)
	}
	oneNode := historyFrom(e1Fixture[:1], -1)
	if cp, why := estimateCommModel(oneNode, oneNode, "fp32"); cp != nil || why == "" {
		t.Errorf("no multi-node run: want no model (got %v, %q)", cp, why)
	}
	// One node count in the series, network from another series: the model works,
	// where Amdahl could only assume linear scaling.
	if cp, why := estimateCommModel(oneNode, historyFrom(e1Fixture, -1), "fp32"); cp == nil {
		t.Errorf("1-node series with a network history: %s", why)
	}
	// A single multi-node count fits bandwidth only.
	two := historyFrom(e1Fixture[:2], -1)
	cp, _ := estimateCommModel(two, two, "fp32")
	if cp == nil || cp.latency != 0 || cp.invBandwidth <= 0 {
		t.Errorf("one multi-node count: want bandwidth-only fit, got %+v", cp)
	}
}

// TestLinearSearchMatchesMonotoneBinarySearch: with the Amdahl model (monotone T and
// cost) the linear scans return what the former binary searches returned.
func TestLinearSearchMatchesMonotoneBinarySearch(t *testing.T) {
	mp := modelParams{alpha: 0.3, pBaseline: 80, w: 35840, tProvAvg: 400}
	for _, target := range []float64{100, 200, 250, 300, 400, 1000} {
		want := int32(10)
		for n := int32(2); n <= 10; n++ {
			if predT(n, mp) <= target {
				want = n
				break
			}
		}
		if got := minNodesForTime(10, target, mp); got != want {
			t.Errorf("target %v: got n=%d, want %d", target, got, want)
		}
	}
	for _, budget := range []float64{0.1, 0.5, 1, 2, 5} {
		want := int32(2)
		for n := int32(10); n >= 2; n-- {
			if predCost(n, mp, 1.08) <= budget {
				want = n
				break
			}
		}
		if got := maxNodesForBudget(10, budget, mp, 1.08); got != want {
			t.Errorf("budget %v: got n=%d, want %d", budget, got, want)
		}
	}
	// A communication-aware model replaces the Amdahl prediction.
	h := historyFrom(e1Fixture, -1)
	cp, _ := estimateCommModel(h, h, "fp32")
	mp.comm = cp
	if predT(5, mp) != cp.predict(5) || mp.scalingModelName() != scalingModelCommunication {
		t.Error("predT must use the communication-aware model when attached")
	}
}

// TestBytesModelMatchesPrototype locks the "bytes" form (AR = S(a + b(n-2))) to the
// offline prototype (script/solver_whatif.py CommModel(form="bytes")) on the E1 archives.
func TestBytesModelMatchesPrototype(t *testing.T) {
	cases := []struct {
		heldOut         int32
		wantT, wantA, b float64
	}{
		{5, 327.12441971485106, 1.8623178078406772, 0.46263603229711364},
		{10, 252.5389281304074, 2.007983684910915, 0.3949749101704449},
	}
	for _, c := range cases {
		h := historyFrom(e1Fixture, c.heldOut)
		cp, why := estimateCommModelForm(h, h, "fp32", commFormBytes)
		if cp == nil {
			t.Fatalf("held-out %d: no model: %s", c.heldOut, why)
		}
		if !near(cp.byteCost, c.wantA, 1e-6) || !near(cp.byteGrowth, c.b, 1e-6) {
			t.Errorf("held-out %d: a=%v b=%v, want %v %v", c.heldOut, cp.byteCost, cp.byteGrowth, c.wantA, c.b)
		}
		if got := cp.predict(float64(c.heldOut)); !near(got, c.wantT, 0.01) {
			t.Errorf("held-out %d: predicted %.4f s, prototype %.4f s", c.heldOut, got, c.wantT)
		}
	}
	all := historyFrom(e1Fixture, -1)
	cp, _ := estimateCommModelForm(all, all, "fp32", commFormBytes)
	if got := cp.predict(2); !near(got, 522.5387836095648, 0.01) {
		t.Errorf("all points, n=2: %.4f, prototype 522.5388", got)
	}
	if got := cp.predict(10); !near(got, 264.6455182909793, 0.01) {
		t.Errorf("all points, n=10: %.4f, prototype 264.6455", got)
	}
	mp := modelParams{comm: cp}
	if mp.scalingModelName() != scalingModelBytes {
		t.Errorf("scalingModelName = %q, want %q", mp.scalingModelName(), scalingModelBytes)
	}
}

// TestBytesModelProperties: no exchange on one node, a bf16 job pays half the fp32
// AllReduce time at every node count, and a single multi-node count falls back to b = 0.
func TestBytesModelProperties(t *testing.T) {
	all := historyFrom(e1Fixture, -1)
	fp, _ := estimateCommModelForm(all, all, "fp32", commFormBytes)
	bf, _ := estimateCommModelForm(all, all, "bf16", commFormBytes)
	if fp.allReduce(1) != 0 {
		t.Errorf("AllReduce at one node = %v, want 0", fp.allReduce(1))
	}
	for _, n := range []float64{2, 6, 10} {
		if !near(bf.allReduce(n), fp.allReduce(n)/2, 1e-9) {
			t.Errorf("n=%v: bf16 AllReduce %v, want half of %v", n, bf.allReduce(n), fp.allReduce(n))
		}
	}
	var two []trainingv1.DistributedTrainingHistorySpec
	for _, h := range all {
		if h.Nodes <= 2 {
			two = append(two, h)
		}
	}
	cp, why := estimateCommModelForm(two, two, "fp32", commFormBytes)
	if cp == nil {
		t.Fatalf("one multi-node count: no model: %s", why)
	}
	if cp.byteGrowth != 0 || cp.byteCost <= 0 {
		t.Errorf("one multi-node count: a=%v b=%v, want a > 0 and b = 0", cp.byteCost, cp.byteGrowth)
	}
}
