// Package pytorch implements the backend.JobBackend interface for Kubeflow PyTorchJob.
package pytorch

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"time"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	"sigs.k8s.io/controller-runtime/pkg/client"
	logf "sigs.k8s.io/controller-runtime/pkg/log"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
	"github.com/JonMukaj/distributed-training-operator/internal/backend"
	"github.com/JonMukaj/distributed-training-operator/internal/backend/collect"
)

// Compile-time assertion that *Backend satisfies backend.JobBackend.
var _ backend.JobBackend = (*Backend)(nil)

// Backend implements JobBackend for Kubeflow PyTorchJob.
type Backend struct {
	// nodePoolLabelKey is the node label that carries the node-pool / node-group
	// name on the current cloud (GKE: cloud.google.com/gke-nodepool; Hyperstack:
	// the --hyperstack-nodepool-label flag). Replica pods are pinned to the
	// job's ephemeral pool with a nodeSelector on this key.
	nodePoolLabelKey string
}

// DefaultNodePoolLabelKey is used when New is given an empty key (GKE).
const DefaultNodePoolLabelKey = "cloud.google.com/gke-nodepool"

// New creates a PyTorch backend. nodePoolLabelKey should come from
// cloud.Provider.NodePoolLabelKey(); an empty value falls back to the GKE label.
func New(nodePoolLabelKey string) *Backend {
	if nodePoolLabelKey == "" {
		nodePoolLabelKey = DefaultNodePoolLabelKey
	}
	return &Backend{nodePoolLabelKey: nodePoolLabelKey}
}

// ---------------------------------------------------------------------------
// JobBackend implementation
// ---------------------------------------------------------------------------

// JobName implements backend.JobBackend.
func (b *Backend) JobName(job *trainingv1.DistributedTraining) string {
	return fmt.Sprintf("pj-%s", job.Name)
}

// GenerateManifest implements backend.JobBackend.
// Uses pytorchSpec directly for infrastructure (image, replicas, resources).
// If pytorchSpec.Command is set, uses it as-is (general distributed training).
// If pytorchSpec.Command is empty and model/dataset are set, builds a torchrun
// command from the LLM fine-tuning overlay fields.
func (b *Backend) GenerateManifest(job *trainingv1.DistributedTraining) (*unstructured.Unstructured, error) {
	ps := job.Spec.PytorchSpec
	if ps == nil {
		return nil, fmt.Errorf("pytorchSpec is required for pytorch backend")
	}

	name := b.JobName(job)
	masterReplicas := int64(ps.MasterReplicas)
	if masterReplicas == 0 {
		masterReplicas = 1
	}
	var workerReplicas int64
	// In objective mode the solver writes the replica split to ResolvedTopology.
	if job.Spec.Objective != nil {
		masterReplicas = int64(job.Status.ResolvedTopology.MasterReplicas)
		workerReplicas = int64(job.Status.ResolvedTopology.WorkerReplicas)
	} else if job.Spec.Topology.Nodes > 1 {
		workerReplicas = int64(job.Spec.Topology.Nodes) - masterReplicas
	}

	command, args := buildCommandAndArgs(job)
	envVars := buildEnvVars(job)
	volumes, volumeMounts := buildVolumes(job)
	resources := buildResources(job)
	nodeSel, tolerations := b.buildNodeSelector(job)

	obj := &unstructured.Unstructured{
		Object: map[string]any{
			"apiVersion": "kubeflow.org/v1",
			"kind":       "PyTorchJob",
			"metadata": map[string]any{
				"name":      name,
				"namespace": job.Namespace,
				"labels": map[string]any{
					"app":                                 name,
					"training.distributedtraining.io/job": job.Name,
				},
			},
			"spec": map[string]any{
				"pytorchReplicaSpecs": buildReplicaSpecs(masterReplicas, workerReplicas, ps.Image, command, args, envVars, volumes, volumeMounts, resources, nodeSel, tolerations),
			},
		},
	}
	return obj, nil
}

// GetPhase implements backend.JobBackend.
func (b *Backend) GetPhase(
	ctx context.Context,
	c client.Client,
	namespace, jobName string,
) (string, string, error) {
	pj := &unstructured.Unstructured{}
	pj.SetGroupVersionKind(schema.GroupVersionKind{
		Group: "kubeflow.org", Version: "v1", Kind: "PyTorchJob",
	})
	if err := c.Get(ctx, types.NamespacedName{Namespace: namespace, Name: jobName}, pj); err != nil {
		return "", "", fmt.Errorf("fetching PyTorchJob %s: %w", jobName, err)
	}
	phase, msg := parsePyTorchJobPhase(pj)
	return phase, msg, nil
}

// GetStartTime implements backend.JobBackend.
//
// Returns the lastTransitionTime of the PyTorchJob's `Running` condition.
// With a Master replica, Kubeflow Training Operator v1.7.0 sets that condition
// as soon as the MASTER pod is running; workers are not checked
// (pytorchjob_controller.go:391-396 at v1.7.0, gang scheduling off). So the
// master's scheduling and image pull are excluded from `training_seconds`,
// but on multi-node jobs the workers' start-up is not: torchrun on the master
// waits in rendezvous until every worker has joined. In the archived runs GPU
// memory first appears 90-120 s after this time on multi-node jobs against
// 30-60 s on 1-node jobs, i.e. roughly 45-60 s of worker start-up is counted
// as training time (docs/PROJECT.md §5, "Time attribution").
//
// status.startTime is deliberately NOT used: Kubeflow sets it when the job
// object is first reconciled, i.e. at creation, which on an ephemeral node
// inflated a 173 s training loop to a 399 s "training time" (measured on
// Hyperstack, 2026-11-02) and made the solver fit α≈1 to pure infrastructure
// overhead.
//
// Returns a zero time (with nil error) while the Running condition is not yet
// true — the controller treats that as "retry later."
func (b *Backend) GetStartTime(
	ctx context.Context,
	c client.Client,
	namespace, jobName string,
) (time.Time, error) {
	pj, err := getPyTorchJob(ctx, c, namespace, jobName)
	if err != nil {
		return time.Time{}, err
	}
	conditions, _, _ := unstructured.NestedSlice(pj.Object, "status", "conditions")
	return runningSince(conditions)
}

// runningSince returns the lastTransitionTime of a true `Running` condition,
// or zero if there is none. Pure function, unit-tested.
func runningSince(conditions []any) (time.Time, error) {
	for _, c := range conditions {
		cmap, ok := c.(map[string]any)
		if !ok || cmap["type"] != "Running" || cmap["status"] != "True" {
			continue
		}
		str, _ := cmap["lastTransitionTime"].(string)
		if str == "" {
			return time.Time{}, nil
		}
		t, err := time.Parse(time.RFC3339, str)
		if err != nil {
			return time.Time{}, fmt.Errorf("parsing Running condition lastTransitionTime %q: %w", str, err)
		}
		return t, nil
	}
	return time.Time{}, nil
}

func getPyTorchJob(ctx context.Context, c client.Client, namespace, jobName string) (*unstructured.Unstructured, error) {
	pj := &unstructured.Unstructured{}
	pj.SetGroupVersionKind(schema.GroupVersionKind{
		Group: "kubeflow.org", Version: "v1", Kind: "PyTorchJob",
	})
	if err := c.Get(ctx, types.NamespacedName{Namespace: namespace, Name: jobName}, pj); err != nil {
		return nil, fmt.Errorf("fetching PyTorchJob %s: %w", jobName, err)
	}
	return pj, nil
}

// GetEndTime implements backend.JobBackend.
//
// Returns PyTorchJob.status.completionTime — the wall-clock moment Kubeflow's
// training-operator marked the job complete. Right endpoint of
// `training_seconds` (left endpoint: GetStartTime, the Running condition).
//
// Returns a zero time (with nil error) if completionTime is not yet populated.
func (b *Backend) GetEndTime(
	ctx context.Context,
	c client.Client,
	namespace, jobName string,
) (time.Time, error) {
	return pytorchJobStatusTime(ctx, c, namespace, jobName, "completionTime")
}

// pytorchJobStatusTime reads an RFC3339 timestamp from
// PyTorchJob.status.<field>. Returns zero time if absent or empty.
func pytorchJobStatusTime(
	ctx context.Context,
	c client.Client,
	namespace, jobName, field string,
) (time.Time, error) {
	pj, err := getPyTorchJob(ctx, c, namespace, jobName)
	if err != nil {
		return time.Time{}, err
	}
	str, found, err := unstructured.NestedString(pj.Object, "status", field)
	if err != nil || !found || str == "" {
		return time.Time{}, nil
	}
	t, parseErr := time.Parse(time.RFC3339, str)
	if parseErr != nil {
		return time.Time{}, fmt.Errorf("parsing PyTorchJob status.%s %q: %w", field, str, parseErr)
	}
	return t, nil
}

// allResults maps the subset of HuggingFace Trainer's all_results.json we care about.
type allResults struct {
	TrainSamplesPerSecond float64 `json:"train_samples_per_second"`
	TrainLoss             float64 `json:"train_loss"`
	EvalLoss              float64 `json:"eval_loss"`
	Perplexity            float64 `json:"perplexity"`
	TrainRuntime          float64 `json:"train_runtime"`
	TrainSamples          int     `json:"train_samples"`
}

// transferProfile maps the data-transfer breakdown written by the instrumented
// training script to transfer_profile.json (see script.py / thesis Ch 4). It is
// optional: a job that does not produce the file still collects its regular
// results.
type transferProfile struct {
	AllReduceFraction     float64 `json:"allreduce_fraction"`
	DataloadFraction      float64 `json:"dataload_fraction"`
	ComputeFraction       float64 `json:"compute_fraction"`
	TotalAllReduceS       float64 `json:"total_allreduce_s"`
	GradSizeBytes         int64   `json:"grad_size_bytes"`
	TotalAllReduceBytes   int64   `json:"total_allreduce_bytes"`
	NFSReadBytes          int64   `json:"nfs_read_bytes"`
	NFSWriteBytes         int64   `json:"nfs_write_bytes"`
	CheckpointSizeBytes   int64   `json:"checkpoint_size_bytes"`
	AllReduceBandwidthMBs float64 `json:"allreduce_bandwidth_MBs"`
	NFSReadBandwidthMBs   float64 `json:"nfs_read_bandwidth_MBs"`
	NFSWriteBandwidthMBs  float64 `json:"nfs_write_bandwidth_MBs"`

	// Per-step costs: inputs of the solver's communication-aware model.
	NumSteps     int     `json:"num_steps"`
	AvgComputeS  float64 `json:"avg_compute_s"`
	AvgDataloadS float64 `json:"avg_dataload_s"`
	BatchSize    int     `json:"batch_size"`
	GradAccum    int     `json:"gradient_accumulation_steps"`
	// Absent in profiles older than image v2.7.0, which always sent fp32.
	GradCommDtype string `json:"grad_comm_dtype"`

	// NFS client counters (/proc/self/mountstats) from image v2.8.0 on: bytes the pod
	// actually fetched from / sent to the NFS server. nil when not reported or when
	// nothing is NFS-mounted.
	NFSServerReadBytes        *int64   `json:"nfs_server_read_bytes"`
	NFSServerWriteBytes       *int64   `json:"nfs_server_write_bytes"`
	NFSServerReadBandwidthMBs *float64 `json:"nfs_server_read_bandwidth_MBs"`
}

// CollectResults implements backend.JobBackend.
//
// Reads all_results.json written by the HuggingFace Trainer to
// /mnt/output/checkpoints/all_results.json on the configured output PVC, and
// (optionally) transfer_profile.json alongside it for the data-transfer metrics.
// OutputPVCName is required — the log-scraping fallback was removed so the
// operator can delete the worker node pool in parallel with result collection
// (the NFS server lives on a different pool, so PVC reads survive the worker
// teardown).
//
// Keys populated: "loss", "perplexity", "samplesPerSecond", "totalSamples", and
// — when transfer_profile.json is present — the "*Fraction", "*Bytes" and
// "*BandwidthMBs" transfer metrics.
func (b *Backend) CollectResults(
	ctx context.Context,
	c client.Client,
	job *trainingv1.DistributedTraining,
) (*trainingv1.JobResults, error) {
	if job.Spec.OutputPVCName == "" {
		return nil, fmt.Errorf("pytorch backend requires spec.outputPVCName to collect results")
	}
	cs, err := collect.NewClientset()
	if err != nil {
		return nil, err
	}
	// Keep the reader pod off the job's own node pool: the controller deletes
	// that pool while we read, and a reader placed there loses its node mid-exec.
	avoid := collect.AvoidNodes(b.nodePoolLabelKey, job.Spec.Hardware.NodePoolName)
	metrics, err := collectFromPVC(ctx, cs, job.Namespace, job.Spec.OutputPVCName, avoid)
	if err != nil {
		return nil, fmt.Errorf("reading all_results.json from PVC %s: %w", job.Spec.OutputPVCName, err)
	}
	return &trainingv1.JobResults{Metrics: metrics}, nil
}

func collectFromPVC(ctx context.Context, cs *kubernetes.Clientset, namespace, pvcName string, opts ...collect.ReaderOption) (map[string]string, error) {
	raw, err := collect.FromPVCFile(ctx, cs, namespace, pvcName, "checkpoints/all_results.json", opts...)
	if err != nil {
		return nil, err
	}
	var r allResults
	if err := json.Unmarshal(raw, &r); err != nil {
		return nil, fmt.Errorf("parsing all_results.json: %w", err)
	}
	metrics := make(map[string]string)
	if r.TrainSamplesPerSecond > 0 {
		metrics["samplesPerSecond"] = fmt.Sprintf("%.4f", r.TrainSamplesPerSecond)
	}
	// Store total samples processed for wall-clock-effective throughput
	// computation in history (W = totalSamples, P = totalSamples/T_wall).
	// This removes the inner-loop-vs-wall-clock throughput mismatch from the
	// solver fit.
	if r.TrainSamples > 0 {
		metrics["totalSamples"] = fmt.Sprintf("%d", r.TrainSamples)
	}
	// The training loop alone; wall-clock training time minus this is the serial
	// remainder the communication-aware solver model needs.
	if r.TrainRuntime > 0 {
		metrics["trainRuntimeSeconds"] = fmt.Sprintf("%.3f", r.TrainRuntime)
	}
	loss := r.EvalLoss
	if loss == 0 {
		loss = r.TrainLoss
	}
	if loss > 0 {
		metrics["loss"] = fmt.Sprintf("%.4f", loss)
		ppl := r.Perplexity
		if ppl == 0 {
			ppl = math.Exp(loss)
		}
		metrics["perplexity"] = fmt.Sprintf("%.4f", ppl)
	}

	// Optional data-transfer breakdown. Absent file → skip (not every job is
	// instrumented); the regular results above are still returned.
	addTransferMetrics(ctx, cs, namespace, pvcName, metrics, opts...)

	return metrics, nil
}

// addTransferMetrics reads transfer_profile.json from the PVC (if present) and
// folds its fields into the metrics map. A missing or unparseable file is logged
// and ignored so result collection never fails on its account.
func addTransferMetrics(ctx context.Context, cs *kubernetes.Clientset, namespace, pvcName string, metrics map[string]string, opts ...collect.ReaderOption) {
	log := logf.FromContext(ctx)
	raw, err := collect.FromPVCFile(ctx, cs, namespace, pvcName, "checkpoints/transfer_profile.json", opts...)
	if err != nil {
		log.Info("No transfer_profile.json found — skipping transfer metrics", "pvc", pvcName, "reason", err.Error())
		return
	}
	var tp transferProfile
	if err := json.Unmarshal(raw, &tp); err != nil {
		log.Error(err, "Could not parse transfer_profile.json — skipping transfer metrics", "pvc", pvcName)
		return
	}
	foldTransferMetrics(tp, metrics)
}

// foldTransferMetrics writes a transferProfile's fields into the metrics map
// using the operator's camelCase metric keys. Pure function, kept separate for
// testing the script.py → operator contract.
func foldTransferMetrics(tp transferProfile, metrics map[string]string) {
	metrics["allreduceFraction"] = fmt.Sprintf("%.6f", tp.AllReduceFraction)
	metrics["dataloadFraction"] = fmt.Sprintf("%.6f", tp.DataloadFraction)
	metrics["computeFraction"] = fmt.Sprintf("%.6f", tp.ComputeFraction)
	metrics["totalAllreduceSeconds"] = fmt.Sprintf("%.4f", tp.TotalAllReduceS)
	metrics["gradSizeBytes"] = fmt.Sprintf("%d", tp.GradSizeBytes)
	metrics["totalAllreduceBytes"] = fmt.Sprintf("%d", tp.TotalAllReduceBytes)
	metrics["nfsReadBytes"] = fmt.Sprintf("%d", tp.NFSReadBytes)
	metrics["nfsWriteBytes"] = fmt.Sprintf("%d", tp.NFSWriteBytes)
	metrics["checkpointSizeBytes"] = fmt.Sprintf("%d", tp.CheckpointSizeBytes)
	metrics["allreduceBandwidthMBs"] = fmt.Sprintf("%.4f", tp.AllReduceBandwidthMBs)
	metrics["nfsReadBandwidthMBs"] = fmt.Sprintf("%.4f", tp.NFSReadBandwidthMBs)
	metrics["nfsWriteBandwidthMBs"] = fmt.Sprintf("%.4f", tp.NFSWriteBandwidthMBs)

	// Per-step costs (only when the profile measured steps).
	if tp.NumSteps > 0 {
		metrics["stepComputeSeconds"] = fmt.Sprintf("%.6f", tp.AvgComputeS)
		metrics["stepDataloadSeconds"] = fmt.Sprintf("%.6f", tp.AvgDataloadS)
		metrics["stepAllreduceSeconds"] = fmt.Sprintf("%.6f", tp.TotalAllReduceS/float64(tp.NumSteps))
	}
	if tp.BatchSize > 0 && tp.GradAccum > 0 {
		metrics["samplesPerNodeStep"] = fmt.Sprintf("%d", tp.BatchSize*tp.GradAccum)
	}
	if tp.GradCommDtype != "" {
		metrics["gradCommDtype"] = tp.GradCommDtype // non-numeric: the Prometheus export skips it
	}
	if tp.NFSServerReadBytes != nil {
		metrics["nfsServerReadBytes"] = fmt.Sprintf("%d", *tp.NFSServerReadBytes)
	}
	if tp.NFSServerWriteBytes != nil {
		metrics["nfsServerWriteBytes"] = fmt.Sprintf("%d", *tp.NFSServerWriteBytes)
	}
	if tp.NFSServerReadBandwidthMBs != nil {
		metrics["nfsServerReadBandwidthMBs"] = fmt.Sprintf("%.4f", *tp.NFSServerReadBandwidthMBs)
	}
}

// ---------------------------------------------------------------------------
// Manifest sub-builders
// ---------------------------------------------------------------------------

// buildCommandAndArgs returns the container command and args.
// If pytorchSpec.Command is set → use first element as command, rest as args.
// Otherwise build torchrun from the LLM fine-tuning overlay.
func buildCommandAndArgs(job *trainingv1.DistributedTraining) ([]any, []any) {
	ps := job.Spec.PytorchSpec

	if len(ps.Command) > 0 {
		cmd := []any{ps.Command[0]}
		args := make([]any, len(ps.Command)-1)
		for i, a := range ps.Command[1:] {
			args[i] = a
		}
		return cmd, args
	}

	// Build torchrun command for LLM fine-tuning workload.
	torchrunArgs := buildTorchrunArgs(job)
	return []any{"torchrun"}, torchrunArgs
}

func buildTorchrunArgs(job *trainingv1.DistributedTraining) []any {
	spec := job.Spec
	ps := spec.PytorchSpec

	processesPerNode := int32(1)
	if spec.Topology.ProcessesPerNode > 0 {
		processesPerNode = spec.Topology.ProcessesPerNode
	}

	trainingScript := "/workspace/finetune.py"
	if spec.Model != nil && spec.Model.TrainingScript != "" {
		trainingScript = spec.Model.TrainingScript
	}

	// Node-level rendezvous variables: Kubeflow v1.7.0 injects PET_NNODES (pod count) and PET_NODE_RANK (pod
	// index) for torchrun. WORLD_SIZE and RANK would also work today, but only because spec.nprocPerNode is
	// left at "auto" (counted as 1); WORLD_SIZE is pods x nprocPerNode, so it breaks if that is ever set.
	args := []string{
		fmt.Sprintf("--nproc_per_node=%d", processesPerNode),
		"--nnodes=$(PET_NNODES)",
		"--node_rank=$(PET_NODE_RANK)",
		"--master_addr=$(MASTER_ADDR)",
		"--master_port=23456",
		trainingScript,
	}

	if spec.Model != nil && spec.Model.Name != "" {
		args = append(args, fmt.Sprintf("--model_name_or_path=%s", spec.Model.Name))
	}
	if spec.Dataset != nil && spec.Dataset.Name != "" {
		args = append(args, fmt.Sprintf("--dataset_name=%s", spec.Dataset.Name))
		if spec.Dataset.Split != "" {
			args = append(args, fmt.Sprintf("--dataset_split=%s", spec.Dataset.Split))
		}
		datasetCacheDir := spec.Dataset.CacheDirectory
		if datasetCacheDir == "" {
			cacheBase := "/mnt/output/hf-cache"
			if spec.Model != nil && spec.Model.CacheDir != "" {
				cacheBase = spec.Model.CacheDir
			}
			datasetCacheDir = cacheBase + "/datasets"
		}
		args = append(args, fmt.Sprintf("--dataset_cache_directory=%s", datasetCacheDir))
		if spec.Dataset.PromptWithInput != "" {
			args = append(args, fmt.Sprintf("--prompt_with_input=%s", spec.Dataset.PromptWithInput))
		}
		if spec.Dataset.PromptWithoutInput != "" {
			args = append(args, fmt.Sprintf("--prompt_without_input=%s", spec.Dataset.PromptWithoutInput))
		}
	}

	args = append(args, "--output_dir=/mnt/output/checkpoints")

	var t trainingv1.TrainingSpec
	if spec.Training != nil {
		t = *spec.Training
	}

	if t.BatchSize > 0 {
		args = append(args, fmt.Sprintf("--per_device_train_batch_size=%d", t.BatchSize))
	}
	evalBatch := t.EvalBatchSize
	if evalBatch == 0 {
		evalBatch = t.BatchSize
	}
	if evalBatch > 0 {
		args = append(args, fmt.Sprintf("--per_device_eval_batch_size=%d", evalBatch))
	}
	if t.LearningRate != "" {
		args = append(args, fmt.Sprintf("--learning_rate=%s", t.LearningRate))
	}
	if t.Epochs > 0 {
		args = append(args, fmt.Sprintf("--num_train_epochs=%d", t.Epochs))
	}
	args = append(args, fmt.Sprintf("--max_steps=%d", t.MaxSteps))
	if t.GradAccumulationSteps > 0 {
		args = append(args, fmt.Sprintf("--gradient_accumulation_steps=%d", t.GradAccumulationSteps))
	}
	if t.MaxGradNorm != "" {
		args = append(args, fmt.Sprintf("--max_grad_norm=%s", t.MaxGradNorm))
	}
	if t.ValidationSplit != "" {
		args = append(args, fmt.Sprintf("--validation_split_percentage=%s", t.ValidationSplit))
	}
	if t.WarmupSteps > 0 {
		args = append(args, fmt.Sprintf("--warmup_steps=%d", t.WarmupSteps))
	}
	if t.LoggingSteps > 0 {
		args = append(args, fmt.Sprintf("--logging_steps=%d", t.LoggingSteps))
	}
	if t.SaveTotalLimit > 0 {
		args = append(args, fmt.Sprintf("--save_total_limit=%d", t.SaveTotalLimit))
	}
	if t.SaveStrategy != "" {
		args = append(args, fmt.Sprintf("--save_strategy=%s", t.SaveStrategy))
	}
	if t.OverwriteOutputDir {
		args = append(args, "--overwrite_output_dir=True")
	}

	args = append(args, "--do_train=True", "--do_eval=True")

	switch spec.Optimization.MixedPrecision {
	case trainingv1.MixedPrecisionBF16:
		args = append(args, "--bf16=True")
		if spec.Optimization.BF16FullEval {
			args = append(args, "--bf16_full_eval=True")
		}
	case trainingv1.MixedPrecisionFP32:
		args = append(args, "--bf16=False", "--fp16=False")
	}

	if spec.Optimization.LoRA.Enabled {
		lora := spec.Optimization.LoRA
		args = append(args,
			"--use_lora=True",
			fmt.Sprintf("--lora_rank=%d", lora.Rank),
			fmt.Sprintf("--lora_alpha=%d", lora.Alpha),
			fmt.Sprintf("--lora_dropout=%s", lora.Dropout),
		)
		for _, m := range lora.TargetModules {
			args = append(args, fmt.Sprintf("--lora_target_modules=%s", m))
		}
	}

	// Detect GPU from pytorchSpec resources or hardware.type.
	gpu := hasGPUFromSpec(ps, spec.Hardware)
	if gpu {
		args = append(args, "--no_cuda=False")
	} else {
		args = append(args, "--no_cuda=True")
	}

	// DDP backend: explicit > default-by-hardware (gloo for CPU, nccl for GPU).
	ddpBackend := t.DDPBackend
	if ddpBackend == "" {
		if gpu {
			ddpBackend = "nccl"
		} else {
			ddpBackend = "gloo"
		}
	}
	args = append(args, fmt.Sprintf("--ddp_backend=%s", ddpBackend))

	if t.DDPFindUnusedParameters != nil {
		if *t.DDPFindUnusedParameters {
			args = append(args, "--ddp_find_unused_parameters=True")
		} else {
			args = append(args, "--ddp_find_unused_parameters=False")
		}
	}

	if t.UseFastTokenizer != nil {
		if *t.UseFastTokenizer {
			args = append(args, "--use_fast_tokenizer=True")
		} else {
			args = append(args, "--use_fast_tokenizer=False")
		}
	}

	if spec.ResumeFromCheckpoint != "" {
		args = append(args, fmt.Sprintf("--resume_from_checkpoint=%s", spec.ResumeFromCheckpoint))
	}

	result := make([]any, len(args))
	for i, a := range args {
		result[i] = a
	}
	return result
}

func buildEnvVars(job *trainingv1.DistributedTraining) []any {
	vars := []any{}

	// HF_TOKEN is the only env the operator injects dynamically — it wires a
	// Kubernetes Secret reference (valueFrom.secretKeyRef) that can't be
	// expressed cleanly via the static value-only pytorchSpec.env path below.
	// All other env vars (HF cache paths, LD_PRELOAD, etc.) must be set on
	// the DistributedTraining CR via spec.pytorchSpec.env so the operator stays
	// image- and workload-agnostic.
	if job.Spec.Model != nil {
		if hft := job.Spec.Model.HFTokenSecret; hft != nil {
			vars = append(vars, map[string]any{
				"name": "HF_TOKEN",
				"valueFrom": map[string]any{
					"secretKeyRef": map[string]any{"name": hft.Name, "key": hft.Key},
				},
			})
		}
	}

	// Append user-defined env vars from pytorchSpec.
	for _, e := range job.Spec.PytorchSpec.Env {
		entry := map[string]any{"name": e.Name, "value": e.Value}
		vars = append(vars, entry)
	}

	return vars
}

func buildVolumes(job *trainingv1.DistributedTraining) ([]any, []any) {
	volumes := []any{
		map[string]any{"name": "dshm", "emptyDir": map[string]any{"medium": "Memory"}},
	}
	mounts := []any{
		map[string]any{"name": "dshm", "mountPath": "/dev/shm"},
	}
	if job.Spec.OutputPVCName != "" {
		volumes = append(volumes, map[string]any{
			"name":                  "output",
			"persistentVolumeClaim": map[string]any{"claimName": job.Spec.OutputPVCName},
		})
		mounts = append(mounts, map[string]any{"name": "output", "mountPath": "/mnt/output"})
	}
	return volumes, mounts
}

// buildResources converts pytorchSpec.Resources into an unstructured map.
// Falls back to GPU resource limit derived from hardware spec if resources are empty.
func buildResources(job *trainingv1.DistributedTraining) map[string]any {
	ps := job.Spec.PytorchSpec
	if ps == nil {
		return map[string]any{}
	}

	// If pytorchSpec.Resources has limits set, convert them directly.
	if len(ps.Resources.Limits) > 0 || len(ps.Resources.Requests) > 0 {
		res := map[string]any{}
		if len(ps.Resources.Limits) > 0 {
			limits := map[string]any{}
			for k, v := range ps.Resources.Limits {
				limits[string(k)] = v.String()
			}
			res["limits"] = limits
		}
		if len(ps.Resources.Requests) > 0 {
			requests := map[string]any{}
			for k, v := range ps.Resources.Requests {
				requests[string(k)] = v.String()
			}
			res["requests"] = requests
		}
		return res
	}

	// Fallback: if hardware spec says GPU, add a default GPU limit.
	if job.Spec.Hardware.Type == trainingv1.HardwareGPU {
		gpuCount := job.Spec.Hardware.GPUCount
		if gpuCount == 0 {
			gpuCount = 1
		}
		return map[string]any{
			"limits": map[string]any{"nvidia.com/gpu": fmt.Sprintf("%d", gpuCount)},
		}
	}

	return map[string]any{}
}

// buildNodeSelector pins replica pods to the job's ephemeral node pool via the
// cloud provider's pool label (the controller fills hardware.nodePoolName before
// the manifest is generated) and tolerates the pool's taints. The reserved-pool
// taint is GKE-specific; Hyperstack node groups carry no taint, so the
// toleration is inert there.
func (b *Backend) buildNodeSelector(job *trainingv1.DistributedTraining) (map[string]any, []any) {
	poolName := job.Spec.Hardware.NodePoolName
	if poolName == "" {
		if hasGPUFromSpec(job.Spec.PytorchSpec, job.Spec.Hardware) {
			poolName = "gpu-pool"
		} else {
			poolName = "cpu-pool"
		}
	}
	nodeSelector := map[string]any{b.nodePoolLabelKey: poolName}
	tolerations := []any{
		map[string]any{"key": "reserved-pool", "operator": "Equal", "value": "true", "effect": "NoSchedule"},
	}
	if hasGPUFromSpec(job.Spec.PytorchSpec, job.Spec.Hardware) {
		tolerations = append(tolerations, map[string]any{
			"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule",
		})
	}
	return nodeSelector, tolerations
}

// hasGPU reports whether the job requires GPU hardware.
// Checks both the explicit hardware.type field and the nvidia.com/gpu resource limit.
func hasGPU(ps *trainingv1.PytorchSpec) bool {
	if ps == nil {
		return false
	}
	for k := range ps.Resources.Limits {
		if string(k) == "nvidia.com/gpu" {
			return true
		}
	}
	return false
}

// hasGPUFromSpec checks both pytorchSpec resource limits and hardware.type.
func hasGPUFromSpec(ps *trainingv1.PytorchSpec, hw trainingv1.HardwareSpec) bool {
	if hw.Type == trainingv1.HardwareGPU {
		return true
	}
	return hasGPU(ps)
}

func buildReplicaSpecs(
	masterReplicas, workerReplicas int64,
	image string,
	command, args, envVars, volumes, volumeMounts []any,
	resources map[string]any,
	nodeSelector map[string]any,
	tolerations []any,
) map[string]any {
	specs := map[string]any{
		"Master": map[string]any{
			"replicas":      masterReplicas,
			"restartPolicy": "OnFailure",
			"template":      replicaTemplate(image, command, args, envVars, volumes, volumeMounts, resources, nodeSelector, tolerations),
		},
	}
	if workerReplicas > 0 {
		specs["Worker"] = map[string]any{
			"replicas":      workerReplicas,
			"restartPolicy": "OnFailure",
			"template":      replicaTemplate(image, command, args, envVars, volumes, volumeMounts, resources, nodeSelector, tolerations),
		}
	}
	return specs
}

func replicaTemplate(
	image string,
	command, args, envVars, volumes, volumeMounts []any,
	resources map[string]any,
	nodeSelector map[string]any,
	tolerations []any,
) map[string]any {
	// No pod-level restartPolicy: Kubeflow overwrites it with the replica-level one (OnFailure, set in
	// buildReplicaSpecs) and emits a warning event on every pod when they differ.
	return map[string]any{
		"spec": map[string]any{
			"nodeSelector": nodeSelector,
			"tolerations":  tolerations,
			"volumes":      volumes,
			"containers": []any{
				map[string]any{
					"name":            "pytorch",
					"image":           image,
					"imagePullPolicy": "Always",
					"command":         command,
					"args":            args,
					"env":             envVars,
					"volumeMounts":    volumeMounts,
					"resources":       resources,
					"securityContext": map[string]any{"allowPrivilegeEscalation": false},
				},
			},
		},
	}
}

// ---------------------------------------------------------------------------
// Phase parsing
// ---------------------------------------------------------------------------

func parsePyTorchJobPhase(pj *unstructured.Unstructured) (string, string) {
	conditions, _, _ := unstructured.NestedSlice(pj.Object, "status", "conditions")
	for _, c := range conditions {
		cmap, ok := c.(map[string]any)
		if !ok {
			continue
		}
		if cmap["status"] != "True" {
			continue
		}
		switch cmap["type"] {
		case "Succeeded":
			return "Succeeded", fmt.Sprint(cmap["reason"])
		case "Failed":
			return "Failed", fmt.Sprint(cmap["reason"])
		}
	}
	return "Running", ""
}
