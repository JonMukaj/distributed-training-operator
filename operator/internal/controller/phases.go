package controller

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/log"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

const requeueAfter = 20 * time.Second

// provisioningTimeout bounds the Provisioning phase. Node-pool creation plus
// node Ready plus (for GPU jobs) the GPU device plugin coming up takes 5–8 min
// on Hyperstack and GKE; far beyond that something is wrong (quota, a device
// plugin that never schedules) and the job must fail instead of spinning while
// the nodes bill.
const provisioningTimeout = 30 * time.Minute

// nodeCleanupTimeout bounds how long the operator keeps retrying the removal of
// a deleted pool's Node objects while they still report Ready (kubelet
// heartbeat outliving the VM by ~40 s). Beyond it the nodes are presumed to be
// someone else's and left alone.
const nodeCleanupTimeout = 10 * time.Minute

// nodeCleanupRequeue is the retry interval while waiting for the kubelet
// heartbeat of deleted VMs to expire.
const nodeCleanupRequeue = 30 * time.Second

// ---------------------------------------------------------------------------
// Phase: Pending
// ---------------------------------------------------------------------------

func (r *DistributedTrainingReconciler) reconcilePending(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	log.FromContext(ctx).Info("phase: Pending — validating spec, will create ephemeral node pool")

	if err := validateSpec(job); err != nil {
		return r.setFailed(ctx, job, "invalid spec", err)
	}

	// Warn (non-blocking) when resumeFromCheckpoint is set on a non-pytorch backend.
	backend := job.Spec.Backend
	if backend == "" {
		backend = trainingv1.BackendPyTorch
	}
	if job.Spec.ResumeFromCheckpoint != "" && backend != trainingv1.BackendPyTorch {
		r.Recorder.Event(job, corev1.EventTypeWarning, "InvalidField",
			"spec.resumeFromCheckpoint is only supported for the pytorch backend and will be ignored")
	}

	if job.Status.StartTime == nil {
		patch := client.MergeFrom(job.DeepCopy())
		now := metav1.Now()
		job.Status.StartTime = &now
		if err := r.Status().Patch(ctx, job, patch); err != nil {
			return ctrl.Result{}, fmt.Errorf("setting StartTime: %w", err)
		}
	}

	// Run the topology solver when objective mode is active and topology is not yet resolved.
	if job.Spec.Objective != nil && job.Status.ResolvedTopology.Nodes == 0 {
		rt, err := r.runSolver(ctx, job)
		if err != nil {
			return r.setFailed(ctx, job, "topology solver failed", err)
		}
		patch := client.MergeFrom(job.DeepCopy())
		job.Status.ResolvedTopology = rt
		if err := r.Status().Patch(ctx, job, patch); err != nil {
			return ctrl.Result{}, fmt.Errorf("writing ResolvedTopology: %w", err)
		}
	}

	return r.setPhase(ctx, job, trainingv1.PhaseProvisioning,
		"spec validated, requesting node pool creation")
}

func validateSpec(job *trainingv1.DistributedTraining) error {
	backend := job.Spec.Backend
	if backend == "" {
		backend = trainingv1.BackendPyTorch
	}

	// Objective mode validation.
	if obj := job.Spec.Objective; obj != nil {
		if obj.TargetTime == "" && obj.MaxCost == "" {
			return fmt.Errorf("spec.objective requires at least one of targetTime or maxCost")
		}
		if obj.MaxNodes < 2 {
			return fmt.Errorf("spec.objective.maxNodes must be ≥ 2")
		}
		// Mutual exclusion: objective vs explicit topology.
		if backend == trainingv1.BackendSpark && job.Spec.Topology.Nodes > 0 {
			return fmt.Errorf("spec.objective and spec.topology.nodes are mutually exclusive — in objective mode the operator determines the topology")
		}
	}

	switch backend {
	case trainingv1.BackendPyTorch:
		ps := job.Spec.PytorchSpec
		if ps == nil {
			return fmt.Errorf("spec.pytorchSpec is required when backend is pytorch")
		}
		if ps.Image == "" {
			return fmt.Errorf("spec.pytorchSpec.image must not be empty")
		}

	case trainingv1.BackendSpark:
		if job.Spec.SparkSpec == nil {
			return fmt.Errorf("spec.sparkSpec is required when backend is spark")
		}
		// In objective mode topology.nodes is not required — the solver provides it.
		if job.Spec.Objective == nil && job.Spec.Topology.Nodes < 1 {
			return fmt.Errorf("spec.topology.nodes must be ≥ 1 for spark backend")
		}

	case trainingv1.BackendJob:
		// plain batch/v1 Job — no extra required fields

	default:
		return fmt.Errorf("unknown backend %q", backend)
	}
	return nil
}

// ---------------------------------------------------------------------------
// Phase: Provisioning
// ---------------------------------------------------------------------------

func (r *DistributedTrainingReconciler) reconcileProvisioning(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	logger := log.FromContext(ctx)
	poolName := r.nodePoolName(job)
	cfg := r.nodePoolConfig(job)

	// Objective mode: node count comes from the solver-written ResolvedTopology.
	if job.Spec.Objective != nil {
		if job.Status.ResolvedTopology.Nodes == 0 {
			return r.setFailed(ctx, job,
				"ResolvedTopology not set before Provisioning — solver bug", nil)
		}
		cfg.NodeCount = job.Status.ResolvedTopology.Nodes
	}

	if job.Status.GKEOperationID == "" {
		logger.Info("phase: Provisioning — creating ephemeral node pool",
			"provider", r.Cloud.Name(),
			"pool", poolName,
			"nodes", cfg.NodeCount,
		)
	} else {
		logger.Info("phase: Provisioning — polling node pool creation",
			"provider", r.Cloud.Name(),
			"pool", poolName,
			"operation", job.Status.GKEOperationID,
		)
	}

	if job.Status.ProvisioningStartTime == nil {
		patch := client.MergeFrom(job.DeepCopy())
		now := metav1.Now()
		job.Status.ProvisioningStartTime = &now
		if err := r.Status().Patch(ctx, job, patch); err != nil {
			return ctrl.Result{}, fmt.Errorf("setting ProvisioningStartTime: %w", err)
		}
	}

	// If no operation is in flight, fire CreateNodePool and store the operation ID.
	if job.Status.GKEOperationID == "" {
		opID, err := r.Cloud.CreateNodePool(ctx, poolName, cfg)
		if err != nil {
			return r.setFailed(ctx, job, "node pool creation failed", err)
		}
		logger.Info("node pool creation started", "pool", poolName, "operation", opID)
		patch := client.MergeFrom(job.DeepCopy())
		job.Status.GKEOperationID = opID
		return ctrl.Result{RequeueAfter: requeueAfter}, r.Status().Patch(ctx, job, patch)
	}

	// Operation already in flight — poll for completion.
	done, err := r.Cloud.IsOperationDone(ctx, job.Status.GKEOperationID)
	if err != nil {
		// Creation failed — delete the (partially-created) pool; reconcileFailed
		// retries the delete until the cloud accepts it.
		return r.failAndTearDown(ctx, job, poolName,
			fmt.Sprintf("node pool creation operation failed: %v", err))
	}
	if !done {
		logger.Info("waiting for node pool creation", "operation", job.Status.GKEOperationID)
		return ctrl.Result{RequeueAfter: requeueAfter}, nil
	}

	// Operation complete — count ready nodes. Keep GKEOperationID set until all
	// nodes are Ready so that intermediate requeueues poll IsOperationDone (which
	// returns true immediately) rather than attempting a second CreateNodePool.
	desired := cfg.NodeCount
	// GPU jobs are ready only when the GPU is allocatable, not when the
	// kubelet reports Ready: the NVIDIA device plugin advertises nvidia.com/gpu
	// ~2 min after a fresh node joins, and without this gate that wait landed
	// in training_seconds (pod Pending on "Insufficient nvidia.com/gpu").
	requireGPU := inferHardwareType(job.Spec.PytorchSpec, job.Spec.Hardware) == trainingv1.HardwareGPU
	ready, err := r.countReadyNodesInPool(ctx, poolName, requireGPU)
	if err != nil {
		return ctrl.Result{}, fmt.Errorf("counting ready nodes: %w", err)
	}

	if ready < int(desired) {
		// A node that is Ready but never advertises a GPU will not get one by
		// waiting (seen on Hyperstack spot capacity: the VM comes up without its
		// device). Fail now instead of billing the whole pool until the timeout.
		if requireGPU {
			if missing, err := r.gpuMissingNodesInPool(ctx, poolName, time.Now()); err != nil {
				logger.Error(err, "Could not check pool nodes for a missing GPU", "pool", poolName)
			} else if len(missing) > 0 {
				r.Recorder.Event(job, corev1.EventTypeWarning, "GPUMissing", describeGPUMissing(missing, r.gpuMissingGrace()))
				return r.failProvisioningAndTearDown(ctx, job, poolName,
					fmt.Sprintf("node pool %s: %s; the VM most likely came up without its GPU — re-apply the CR to get new nodes",
						poolName, describeGPUMissing(missing, r.gpuMissingGrace())))
			}
		}
		if job.Status.ProvisioningStartTime != nil && time.Since(job.Status.ProvisioningStartTime.Time) > provisioningTimeout {
			return r.failProvisioningAndTearDown(ctx, job, poolName,
				fmt.Sprintf("node pool %s: only %d/%d nodes became ready%s within %s",
					poolName, ready, desired, map[bool]string{true: " with an allocatable GPU", false: ""}[requireGPU], provisioningTimeout))
		}
		logger.Info("waiting for nodes to become Ready", "ready", ready, "desired", desired, "requireGPU", requireGPU)
		patch := client.MergeFrom(job.DeepCopy())
		job.Status.NodePoolSize = int32(ready)
		_ = r.Status().Patch(ctx, job, patch)
		return ctrl.Result{RequeueAfter: requeueAfter}, nil
	}

	provDuration := time.Since(job.Status.ProvisioningStartTime.Time).Round(time.Second).String()
	logger.Info("node pool ready", "nodes", ready, "provisioningTime", provDuration)

	// All nodes ready — clear the operation ID and record results atomically.
	patch := client.MergeFrom(job.DeepCopy())
	job.Status.GKEOperationID = ""
	job.Status.NodePoolSize = int32(ready)
	if job.Status.Results == nil {
		job.Status.Results = &trainingv1.JobResults{}
	}
	job.Status.Results.ProvisioningTime = provDuration
	if err := r.Status().Patch(ctx, job, patch); err != nil {
		return ctrl.Result{}, err
	}

	return r.setPhase(ctx, job, trainingv1.PhaseReady,
		fmt.Sprintf("node pool %s has %d ready nodes", poolName, ready))
}

// deleteNodesInPool removes the Kubernetes Node objects of a node pool whose
// cloud resources are confirmed gone.
//
// GKE's cloud controller manager does this by itself when a VM disappears.
// Hyperstack does not: its node group vanishes from the API while the Node
// objects stay behind as NotReady + SchedulingDisabled (the platform cordons
// them). That is more than clutter — the next node group that reuses the pool
// name produces a VM with the same node name, its kubelet re-registers onto the
// cordoned object, and the training pods never schedule.
//
// Only nodes that are not Ready are deleted, so a live node that merely shares
// the label (e.g. a user-managed pool named like an ephemeral one) is never
// removed. Right after the cloud confirms the pool gone the kubelets are often
// STILL heartbeating (the VM dies a little later and Ready flips to Unknown
// only after the node-monitor grace period, ~40 s), so the number of Ready
// nodes skipped is returned and the callers retry via finishNodeCleanup.
// Errors are logged, not returned: cleanup must never block teardown.
func (r *DistributedTrainingReconciler) deleteNodesInPool(ctx context.Context, poolName string) (remainingReady int) {
	logger := log.FromContext(ctx)
	nodeList := &corev1.NodeList{}
	if err := r.List(ctx, nodeList, client.MatchingLabels{r.Cloud.NodePoolLabelKey(): poolName}); err != nil {
		logger.Error(err, "listing nodes for stale-node cleanup", "pool", poolName)
		return 0
	}
	for i := range nodeList.Items {
		node := &nodeList.Items[i]
		if nodeIsReady(node) {
			logger.Info("stale-node cleanup: node still Ready (kubelet heartbeat not yet expired), will retry", "node", node.Name, "pool", poolName)
			remainingReady++
			continue
		}
		if err := r.Delete(ctx, node); err != nil && !apierrors.IsNotFound(err) {
			logger.Error(err, "deleting stale node object", "node", node.Name, "pool", poolName)
			continue
		}
		logger.Info("deleted stale node object left behind by the cloud", "node", node.Name, "pool", poolName)
	}
	return remainingReady
}

// finishNodeCleanup removes the pool's leftover Node objects, returning true
// when none that still report Ready remain, or when nodeCleanupTimeout has
// passed since the first attempt (then the survivors are presumed to be live
// nodes that merely share the label, and are left alone). Returns false when
// the caller should requeue after nodeCleanupRequeue and try again.
func (r *DistributedTrainingReconciler) finishNodeCleanup(ctx context.Context, job *trainingv1.DistributedTraining, poolName string) bool {
	logger := log.FromContext(ctx)
	if r.deleteNodesInPool(ctx, poolName) == 0 {
		return true
	}
	if job.Status.NodeCleanupStartedAt == nil {
		now := metav1.Now()
		patch := client.MergeFrom(job.DeepCopy())
		job.Status.NodeCleanupStartedAt = &now
		if err := r.Status().Patch(ctx, job, patch); err != nil {
			logger.Error(err, "recording node cleanup start")
		}
		return false
	}
	if time.Since(job.Status.NodeCleanupStartedAt.Time) > nodeCleanupTimeout {
		logger.Info("stale-node cleanup: nodes still Ready after timeout — leaving them (not ours?)",
			"pool", poolName, "timeout", nodeCleanupTimeout)
		return true
	}
	return false
}

func nodeIsReady(node *corev1.Node) bool {
	for _, c := range node.Status.Conditions {
		if c.Type == corev1.NodeReady {
			return c.Status == corev1.ConditionTrue
		}
	}
	return false
}

// nodeReadyForJob reports whether an (unstructured) Node can run the job:
// kubelet Ready, and — for GPU jobs — at least one allocatable nvidia.com/gpu.
// Pure function, unit-tested in phases_test.go.
func nodeReadyForJob(node map[string]any, requireGPU bool) bool {
	ready := false
	conditions, _, _ := unstructured.NestedSlice(node, "status", "conditions")
	for _, c := range conditions {
		cmap, ok := c.(map[string]any)
		if ok && cmap["type"] == "Ready" && cmap["status"] == "True" {
			ready = true
			break
		}
	}
	if !ready || !requireGPU {
		return ready
	}
	gpuStr, found, _ := unstructured.NestedString(node, "status", "allocatable", "nvidia.com/gpu")
	if !found {
		return false
	}
	q, err := resource.ParseQuantity(gpuStr)
	return err == nil && q.Value() >= 1
}

// defaultJobStartTimeout is how long a submitted backend job may stay without
// its Running condition before the run fails; --job-start-timeout overrides it
// (negative disables the check).
const defaultJobStartTimeout = 30 * time.Minute

func (r *DistributedTrainingReconciler) jobStartTimeout() time.Duration {
	if r.JobStartTimeout == 0 {
		return defaultJobStartTimeout
	}
	return r.JobStartTimeout
}

// defaultGPUMissingGrace is how long a node may stay kubelet-Ready without an
// allocatable GPU before the run fails. The NVIDIA device plugin normally needs
// ~2 min after a node joins; --gpu-missing-grace overrides it.
const defaultGPUMissingGrace = 10 * time.Minute

func (r *DistributedTrainingReconciler) gpuMissingGrace() time.Duration {
	if r.GPUMissingGrace > 0 {
		return r.GPUMissingGrace
	}
	return defaultGPUMissingGrace
}

// nfdNvidiaLabel is set by Node Feature Discovery when it finds an NVIDIA PCI
// device (vendor 10de). Its absence on a GPU node means the VM has no visible GPU,
// rather than a device plugin that is late.
const nfdNvidiaLabel = "feature.node.kubernetes.io/pci-10de.present"

// gpuMissingNode is a pool node that has been Ready for longer than the grace
// period without advertising nvidia.com/gpu.
type gpuMissingNode struct {
	name       string
	readyFor   time.Duration
	pciVisible bool // NFD saw an NVIDIA PCI device: the device plugin, not the VM, is the problem
}

// gpuMissingNodes returns the nodes that have been kubelet-Ready for longer than
// grace at now and still have no allocatable nvidia.com/gpu. Pure function,
// unit-tested in phases_test.go.
func gpuMissingNodes(nodes []map[string]any, now time.Time, grace time.Duration) []gpuMissingNode {
	var out []gpuMissingNode
	for _, node := range nodes {
		if nodeReadyForJob(node, true) {
			continue // has its GPU
		}
		conditions, _, _ := unstructured.NestedSlice(node, "status", "conditions")
		for _, c := range conditions {
			cmap, ok := c.(map[string]any)
			if !ok || cmap["type"] != "Ready" || cmap["status"] != "True" {
				continue
			}
			ts, _ := cmap["lastTransitionTime"].(string)
			since, err := time.Parse(time.RFC3339, ts)
			if err != nil || now.Sub(since) < grace {
				break
			}
			name, _, _ := unstructured.NestedString(node, "metadata", "name")
			labels, _, _ := unstructured.NestedStringMap(node, "metadata", "labels")
			out = append(out, gpuMissingNode{
				name:       name,
				readyFor:   now.Sub(since).Round(time.Second),
				pciVisible: labels[nfdNvidiaLabel] == "true",
			})
			break
		}
	}
	return out
}

// describeGPUMissing renders the nodes for an event and the failure message.
func describeGPUMissing(missing []gpuMissingNode, grace time.Duration) string {
	parts := make([]string, 0, len(missing))
	for _, m := range missing {
		cause := "no NVIDIA PCI device visible (no NFD pci-10de label)"
		if m.pciVisible {
			cause = "NVIDIA PCI device visible, but the device plugin advertises no GPU"
		}
		parts = append(parts, fmt.Sprintf("node %s Ready for %s (grace %s) without an allocatable nvidia.com/gpu: %s",
			m.name, m.readyFor, grace, cause))
	}
	return strings.Join(parts, "; ")
}

// gpuMissingNodesInPool applies gpuMissingNodes to the pool's nodes.
func (r *DistributedTrainingReconciler) gpuMissingNodesInPool(ctx context.Context, poolName string, now time.Time) ([]gpuMissingNode, error) {
	nodeList := &unstructured.UnstructuredList{}
	nodeList.SetGroupVersionKind(schema.GroupVersionKind{Version: "v1", Kind: "NodeList"})
	if err := r.List(ctx, nodeList, client.MatchingLabels{r.Cloud.NodePoolLabelKey(): poolName}); err != nil {
		return nil, err
	}
	nodes := make([]map[string]any, 0, len(nodeList.Items))
	for _, n := range nodeList.Items {
		nodes = append(nodes, n.Object)
	}
	return gpuMissingNodes(nodes, now, r.gpuMissingGrace()), nil
}

// failAndTearDown fails a job whose node pool exists and starts the pool
// deletion in the same status write. A Failed job is otherwise terminal, so
// without this the nodes kept billing until the CR itself was deleted. If the
// cloud refuses the delete call now, status.poolTeardown stays Pending and
// reconcileFailed retries it; once accepted, the operation is recorded as
// TeardownOperationID and reconcileFailed waits for the cloud to confirm it and
// removes the leftover Node objects. Use it only for failures after the pool
// was created by this job (Provisioning with a create operation, Ready,
// Running): deleting by name before that could remove someone else's pool.
func (r *DistributedTrainingReconciler) failAndTearDown(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
	poolName, reason string,
) (ctrl.Result, error) {
	logger := log.FromContext(ctx)
	base := job.DeepCopy()
	opID, err := r.Cloud.DeleteNodePool(ctx, poolName)
	switch {
	case err == nil:
		logger.Info("Started node pool deletion after the failure", "pool", poolName, "operation", opID)
		job.Status.TeardownOperationID = opID
		job.Status.PoolTeardown = trainingv1.PoolTeardownDeleting
		reason += "; node pool deletion started"
	case status.Code(err) == codes.NotFound:
		// Pool already gone; only the Node objects may be left.
		job.Status.PoolTeardown = trainingv1.PoolTeardownDeleting
	default:
		logger.Error(err, "Could not delete node pool after the failure, will retry", "pool", poolName)
		job.Status.PoolTeardown = trainingv1.PoolTeardownPending
		reason += "; node pool deletion refused, retrying"
	}
	r.Recorder.Event(job, corev1.EventTypeWarning, "Failed", reason)
	now := metav1.Now()
	job.Status.Phase = trainingv1.PhaseFailed
	job.Status.Message = reason
	job.Status.FinishTime = &now
	job.Status.GKEOperationID = ""
	if perr := r.Status().Patch(ctx, job, client.MergeFrom(base)); perr != nil {
		return ctrl.Result{}, fmt.Errorf("patching Failed status: %w", perr)
	}
	// Status writes do not trigger a reconcile (GenerationChangedPredicate).
	return ctrl.Result{RequeueAfter: requeueAfter}, nil
}

// failProvisioningAndTearDown is failAndTearDown for the Provisioning phase.
func (r *DistributedTrainingReconciler) failProvisioningAndTearDown(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
	poolName, reason string,
) (ctrl.Result, error) {
	return r.failAndTearDown(ctx, job, poolName, reason)
}

// poolTeardownRetry is the retry interval while the cloud refuses the delete
// call (e.g. Hyperstack "cluster is reconciling").
const poolTeardownRetry = 30 * time.Second

// continuePoolTeardown drives status.poolTeardown from Pending or Deleting to
// Done. It is called on every reconcile of a Failed job, and of a Succeeded job
// whose Collecting-phase delete call was refused.
func (r *DistributedTrainingReconciler) continuePoolTeardown(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	logger := log.FromContext(ctx)
	poolName := r.nodePoolName(job)

	if job.Status.PoolTeardown == trainingv1.PoolTeardownPending {
		opID, err := r.Cloud.DeleteNodePool(ctx, poolName)
		if err != nil && status.Code(err) != codes.NotFound {
			logger.Error(err, "Could not delete node pool, will retry", "pool", poolName)
			return ctrl.Result{RequeueAfter: poolTeardownRetry}, nil
		}
		patch := client.MergeFrom(job.DeepCopy())
		job.Status.TeardownOperationID = opID // "" when the pool was already gone
		job.Status.PoolTeardown = trainingv1.PoolTeardownDeleting
		if perr := r.Status().Patch(ctx, job, patch); perr != nil {
			return ctrl.Result{}, fmt.Errorf("recording node pool delete operation: %w", perr)
		}
		logger.Info("Started node pool deletion", "pool", poolName, "operation", opID)
		return ctrl.Result{RequeueAfter: requeueAfter}, nil
	}

	if op := job.Status.TeardownOperationID; op != "" {
		done, err := r.Cloud.IsOperationDone(ctx, op)
		if err != nil {
			logger.Error(err, "Could not poll node pool deletion operation", "operation", op)
		}
		if err != nil || !done {
			return ctrl.Result{RequeueAfter: requeueAfter}, nil
		}
	}
	// The cloud no longer has the pool; drop the Node objects it may have left.
	if !r.finishNodeCleanup(ctx, job, poolName) {
		return ctrl.Result{RequeueAfter: nodeCleanupRequeue}, nil
	}
	patch := client.MergeFrom(job.DeepCopy())
	job.Status.PoolTeardown = trainingv1.PoolTeardownDone
	job.Status.NodePoolSize = 0
	if perr := r.Status().Patch(ctx, job, patch); perr != nil {
		return ctrl.Result{}, fmt.Errorf("recording node pool teardown: %w", perr)
	}
	logger.Info("Deleted node pool", "pool", poolName, "phase", job.Status.Phase)
	r.Recorder.Event(job, corev1.EventTypeNormal, "NodePoolDeleted",
		fmt.Sprintf("node pool %s deleted after the job ended in %s", poolName, job.Status.Phase))
	return ctrl.Result{}, nil
}

// reconcileFailed finishes the node pool removal of a failed job. A job that
// failed before it created a pool (status.poolTeardown empty) is terminal.
func (r *DistributedTrainingReconciler) reconcileFailed(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	switch job.Status.PoolTeardown {
	case trainingv1.PoolTeardownPending, trainingv1.PoolTeardownDeleting:
		return r.continuePoolTeardown(ctx, job)
	default:
		log.FromContext(ctx).Info("job is in terminal state", "phase", job.Status.Phase)
		return ctrl.Result{}, nil
	}
}

// countReadyNodesInPool lists nodes by the provider's label key and counts
// those in Ready condition.
func (r *DistributedTrainingReconciler) countReadyNodesInPool(
	ctx context.Context,
	poolName string,
	requireGPU bool,
) (int, error) {
	nodeList := &unstructured.UnstructuredList{}
	nodeList.SetGroupVersionKind(schema.GroupVersionKind{Version: "v1", Kind: "NodeList"})

	if err := r.List(ctx, nodeList,
		client.MatchingLabels{r.Cloud.NodePoolLabelKey(): poolName},
	); err != nil {
		return 0, err
	}

	ready := 0
	for _, node := range nodeList.Items {
		if nodeReadyForJob(node.Object, requireGPU) {
			ready++
		}
	}
	return ready, nil
}

// ---------------------------------------------------------------------------
// Phase: Ready
// ---------------------------------------------------------------------------

// reconcileReady delegates manifest generation to the JobBackend (Strategy
// pattern) and applies the resulting object via server-side apply.
func (r *DistributedTrainingReconciler) reconcileReady(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	logger := log.FromContext(ctx)
	logger.Info("phase: Ready — generating job manifest", "backend", job.Spec.Backend)

	b, err := r.getBackend(job)
	if err != nil {
		return r.failAndTearDown(ctx, job, r.nodePoolName(job), fmt.Sprintf("unsupported backend: %v", err))
	}

	// Guarantee the generated manifest targets the ephemeral pool that was
	// created for this job. If hardware.nodePoolName is empty, fill it in so
	// both pytorch and spark backends use the correct node selector.
	if job.Spec.Hardware.NodePoolName == "" {
		job.Spec.Hardware.NodePoolName = r.nodePoolName(job)
	}

	obj, err := b.GenerateManifest(job)
	if err != nil {
		return r.failAndTearDown(ctx, job, r.nodePoolName(job), fmt.Sprintf("failed to build job manifest: %v", err))
	}

	if err := r.applyJob(ctx, job, obj); err != nil {
		if apierrors.IsInvalid(err) {
			return r.failAndTearDown(ctx, job, r.nodePoolName(job), fmt.Sprintf("invalid job manifest: %v", err))
		}
		return ctrl.Result{}, fmt.Errorf("failed to apply job manifest: %w", err)
	}

	patch := client.MergeFrom(job.DeepCopy())
	job.Status.JobName = obj.GetName()
	submitted := metav1.Now()
	job.Status.JobSubmittedAt = &submitted
	// Note: TrainingStartTime is NOT set here. It's set in reconcileRunning
	// from the backend's own start-time (e.g. PyTorchJob.status.startTime),
	// so `training_seconds` reflects pod runtime only and excludes image pull
	// and pod scheduling. See backend.JobBackend.GetStartTime.
	if err := r.Status().Patch(ctx, job, patch); err != nil {
		return ctrl.Result{}, err
	}

	return r.setPhase(ctx, job, trainingv1.PhaseRunning,
		fmt.Sprintf("%s job %s created", job.Spec.Backend, obj.GetName()))
}

// applyJob sets owner references on the generated object and applies it via
// server-side apply. This logic is backend-agnostic.
func (r *DistributedTrainingReconciler) applyJob(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
	obj *unstructured.Unstructured,
) error {
	obj.SetOwnerReferences([]metav1.OwnerReference{{
		APIVersion:         "training.distributedtraining.io/v1",
		Kind:               "DistributedTraining",
		Name:               job.GetName(),
		UID:                job.GetUID(),
		Controller:         boolPtr(true),
		BlockOwnerDeletion: boolPtr(true),
	}})

	data, err := obj.MarshalJSON()
	if err != nil {
		return fmt.Errorf("marshalling job manifest: %w", err)
	}

	force := true
	return r.Patch(ctx, obj, client.RawPatch(types.ApplyPatchType, data),
		&client.PatchOptions{FieldManager: "distributed-training-operator", Force: &force})
}

// ---------------------------------------------------------------------------
// Phase: Running
// ---------------------------------------------------------------------------

// reconcileRunning delegates status polling to the JobBackend.
func (r *DistributedTrainingReconciler) reconcileRunning(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	logger := log.FromContext(ctx)
	logger.V(1).Info("phase: Running — checking job", "backend", job.Spec.Backend, "name", job.Status.JobName)

	b, err := r.getBackend(job)
	if err != nil {
		return r.failAndTearDown(ctx, job, r.nodePoolName(job), fmt.Sprintf("unsupported backend: %v", err))
	}

	phase, message, err := b.GetPhase(ctx, r.Client, job.Namespace, job.Status.JobName)
	if err != nil {
		if !apierrors.IsNotFound(err) {
			return ctrl.Result{}, fmt.Errorf("getting job phase: %w", err)
		}
		// Backend job was deleted externally.
		if job.Spec.RestartPolicy == "OnFailure" {
			logger.Info("backend job missing — recreating (restartPolicy=OnFailure)", "job", job.Status.JobName)
			r.Recorder.Event(job, corev1.EventTypeWarning, "JobMissing",
				fmt.Sprintf("backend job %q not found — recreating per restartPolicy=OnFailure", job.Status.JobName))
			// Reset TrainingStartTime so the new run's duration is measured correctly.
			resetPatch := client.MergeFrom(job.DeepCopy())
			job.Status.TrainingStartTime = nil
			if err := r.Status().Patch(ctx, job, resetPatch); err != nil {
				return ctrl.Result{}, fmt.Errorf("resetting TrainingStartTime for restart: %w", err)
			}
			return r.reconcileReady(ctx, job)
		}
		return r.failAndTearDown(ctx, job, r.nodePoolName(job),
			fmt.Sprintf("backend job %q was deleted externally (set restartPolicy=OnFailure to auto-recreate)", job.Status.JobName))
	}

	// Set TrainingStartTime from the backend's own start time the first time
	// we can read it. For PyTorch that is the moment the PyTorchJob's Running
	// condition became true, which Kubeflow v1.7.0 sets when the MASTER pod is
	// running. The master's scheduling and image pull are excluded from
	// `training_seconds`; on multi-node jobs the workers' start-up is included
	// (see GetStartTime in the PyTorch backend). (status.startTime would NOT do:
	// Kubeflow sets it when the job object is created.)
	if job.Status.TrainingStartTime == nil {
		pjStart, startErr := b.GetStartTime(ctx, r.Client, job.Namespace, job.Status.JobName)
		if startErr != nil {
			logger.V(1).Info("could not fetch backend start time, will retry", "err", startErr)
		} else if !pjStart.IsZero() {
			t := metav1.NewTime(pjStart)
			patch := client.MergeFrom(job.DeepCopy())
			job.Status.TrainingStartTime = &t
			if patchErr := r.Status().Patch(ctx, job, patch); patchErr != nil {
				logger.Error(patchErr, "patching TrainingStartTime from backend start time")
			}
		}
	}

	switch phase {
	case "Succeeded":
		return r.setPhase(ctx, job, trainingv1.PhaseCollecting, "job completed — collecting results")
	case "Failed":
		return r.failAndTearDown(ctx, job, r.nodePoolName(job), "job failed: "+message)
	default:
		// The backend job exists but never started running: pods that cannot
		// schedule (wrong pool label, no GPU left) or an image that never pulls
		// would otherwise keep the pool billing with no end.
		if timeout := r.jobStartTimeout(); timeout > 0 && job.Status.TrainingStartTime == nil &&
			job.Status.JobSubmittedAt != nil && time.Since(job.Status.JobSubmittedAt.Time) > timeout {
			return r.failAndTearDown(ctx, job, r.nodePoolName(job),
				fmt.Sprintf("backend job %q did not start running within %s of being submitted (%s)",
					job.Status.JobName, timeout, message))
		}
		logger.V(1).Info("job still running")
		return ctrl.Result{RequeueAfter: requeueAfter}, nil
	}
}

// ---------------------------------------------------------------------------
// Phase: Collecting
// ---------------------------------------------------------------------------

// reconcileCollecting delegates result collection to the JobBackend, then
// scales down the node pool and writes the final status.
func (r *DistributedTrainingReconciler) reconcileCollecting(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	logger := log.FromContext(ctx)
	logger.Info("phase: Collecting — reading metrics and tearing down")

	b, err := r.getBackend(job)
	if err != nil {
		logger.Error(err, "could not determine backend for result collection")
		b = nil
	}

	// Compute training duration from the backend's own start/end timestamps
	// so the metric exactly matches baseline_train.sh's
	// PJ.status.startTime → completionTime window. Falls back to time.Now()
	// if the backend doesn't expose an end time (e.g. Spark), and falls back
	// to the operator's own elapsed time if TrainingStartTime wasn't recorded.
	var trainingTimeStr string
	if job.Status.TrainingStartTime != nil {
		endTime := time.Now()
		if b != nil {
			if et, etErr := b.GetEndTime(ctx, r.Client, job.Namespace, job.Status.JobName); etErr == nil && !et.IsZero() {
				endTime = et
			} else if etErr != nil {
				logger.V(1).Info("could not fetch backend end time, falling back to time.Now()", "err", etErr)
			}
		}
		duration := max(endTime.Sub(job.Status.TrainingStartTime.Time), 0)
		trainingTimeStr = duration.Round(time.Second).String()
	}

	// Trigger node-pool deletion in parallel with result collection. The PVC
	// reader pod runs against the NFS server, which lives on a separate node
	// pool — deleting the worker pool does not affect data availability. This
	// removes the collection cycle from billable worker-node time.
	if err := r.startPoolDeletion(ctx, job); err != nil {
		return ctrl.Result{}, err
	}

	collectionStart := time.Now()

	var results *trainingv1.JobResults
	if b != nil {
		results, err = b.CollectResults(ctx, r.Client, job)
		if err != nil {
			logger.Error(err, "result collection failed")
		}
	}
	if results == nil {
		results = &trainingv1.JobResults{}
	}

	// Preserve ProvisioningTime recorded in the Provisioning phase.
	if job.Status.Results != nil && results.ProvisioningTime == "" {
		results.ProvisioningTime = job.Status.Results.ProvisioningTime
	}
	results.TrainingTime = trainingTimeStr
	results.CollectionTime = time.Since(collectionStart).Round(time.Second).String()

	// --- Cost tracking ---
	// Collection runs in parallel with node-pool deletion (kicked off above),
	// so collection time is hidden inside the delete window and not billed
	// as training. Cost = (provisioning + training) × nodes × rate / 3600.
	nodeCount := job.Status.NodePoolSize // read before we zero it below
	machineType := r.effectiveMachineType(job)
	if ch, chKnown, costErr := r.getMachineCost(ctx, machineType); costErr != nil {
		logger.Error(costErr, "reading machine cost ConfigMap")
	} else if !chKnown {
		r.Recorder.Event(job, corev1.EventTypeWarning, "CostSkipped",
			fmt.Sprintf("machine type %q not in cost ConfigMap — estimatedCostUSD not recorded", machineType))
	} else {
		var trainSec, provSec float64
		if results.TrainingTime != "" {
			if d, parseErr := time.ParseDuration(results.TrainingTime); parseErr == nil {
				trainSec = d.Seconds()
			}
		}
		if results.ProvisioningTime != "" {
			if d, parseErr := time.ParseDuration(results.ProvisioningTime); parseErr == nil {
				provSec = d.Seconds()
			}
		}
		cost := float64(nodeCount) * ch * (provSec + trainSec) / 3600.0
		results.EstimatedCostUSD = strconv.FormatFloat(cost, 'f', 4, 64)
	}

	// --- Prometheus metrics ---
	ns, name := job.Namespace, job.Name
	if d, err := time.ParseDuration(results.TrainingTime); err == nil {
		trainingSecondsGauge.WithLabelValues(ns, name).Set(d.Seconds())
	}
	if d, err := time.ParseDuration(results.ProvisioningTime); err == nil {
		provisioningSecondsGauge.WithLabelValues(ns, name).Set(d.Seconds())
	}
	if d, err := time.ParseDuration(results.CollectionTime); err == nil {
		collectionSecondsGauge.WithLabelValues(ns, name).Set(d.Seconds())
	}
	if results.EstimatedCostUSD != "" {
		if cost, err := strconv.ParseFloat(results.EstimatedCostUSD, 64); err == nil {
			costUSDActualGauge.WithLabelValues(ns, name).Set(cost)
		}
	}
	nodesProvisionedGauge.WithLabelValues(ns, name).Set(float64(nodeCount))
	for k, v := range results.Metrics {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			trainingMetricGauge.WithLabelValues(ns, name, k).Set(f)
		}
	}

	// Dedicated data-transfer gauges (instrumented runs only; absent keys skipped).
	for key, g := range map[string]*prometheus.GaugeVec{
		"allreduceFraction":     allreduceFractionGauge,
		"dataloadFraction":      dataloadFractionGauge,
		"computeFraction":       computeFractionGauge,
		"allreduceBandwidthMBs": allreduceBandwidthGauge,
		"nfsReadBandwidthMBs":   nfsReadBandwidthGauge,
	} {
		if f, ok := parseFloatMetric(results.Metrics, key); ok {
			g.WithLabelValues(ns, name).Set(f)
		}
	}

	// --- Classify the dominant transfer bottleneck (instrumented runs only) ---
	r.recordBottleneck(job, results)

	// --- Write history (all Succeeded runs, pytorch/spark only) ---
	r.writeHistoryEntry(ctx, job, results)

	now := metav1.Now()
	patch := client.MergeFrom(job.DeepCopy())
	job.Status.Results = results
	job.Status.FinishTime = &now
	job.Status.NodePoolSize = 0
	if err := r.Status().Patch(ctx, job, patch); err != nil {
		return ctrl.Result{}, err
	}

	return r.setPhase(ctx, job, trainingv1.PhaseSucceeded,
		fmt.Sprintf("job complete — %d metrics collected", len(results.Metrics)))
}

// startPoolDeletion fires the node pool deletion at the start of Collecting and
// records its operation ID. A refused call is recorded as poolTeardown=Pending
// so reconcileSucceeded retries it; nothing has been collected at this point,
// so returning an error (a failed status patch) only repeats this step.
func (r *DistributedTrainingReconciler) startPoolDeletion(ctx context.Context, job *trainingv1.DistributedTraining) error {
	logger := log.FromContext(ctx)
	poolName := r.nodePoolName(job)
	opID, err := r.Cloud.DeleteNodePool(ctx, poolName)
	if err == nil {
		logger.Info("node pool deletion started", "pool", poolName, "operation", opID)
		deletePatch := client.MergeFrom(job.DeepCopy())
		job.Status.GKEOperationID = opID
		_ = r.Status().Patch(ctx, job, deletePatch)
		return nil
	}
	if status.Code(err) == codes.NotFound || job.Status.PoolTeardown != "" {
		return nil
	}
	logger.Error(err, "Could not delete node pool, will retry after collection", "pool", poolName)
	pendingPatch := client.MergeFrom(job.DeepCopy())
	job.Status.PoolTeardown = trainingv1.PoolTeardownPending
	if perr := r.Status().Patch(ctx, job, pendingPatch); perr != nil {
		return fmt.Errorf("recording pending node pool deletion: %w", perr)
	}
	return nil
}

// computeBoundThreshold is the compute-fraction above which a run is classified
// compute-bound regardless of the comm/data split.
const computeBoundThreshold = 0.6

// recordBottleneck sets the bottleneck class and its margin on the results and
// reports both as an event. Uninstrumented runs (no fractions) are left alone.
func (r *DistributedTrainingReconciler) recordBottleneck(job *trainingv1.DistributedTraining, results *trainingv1.JobResults) {
	class, ok := classifyBottleneck(results.Metrics)
	if !ok {
		return
	}
	results.Bottleneck = class
	margin, _ := bottleneckMargin(results.Metrics)
	results.BottleneckMargin = fmt.Sprintf("%.3f", margin)
	note := ""
	if margin < borderlineMargin {
		note = fmt.Sprintf(", borderline: within %.2f of a class boundary", borderlineMargin)
	}
	r.Recorder.Event(job, corev1.EventTypeNormal, "Bottleneck",
		fmt.Sprintf("Run is %s (allreduce=%s dataload=%s compute=%s; margin %.3f%s)",
			class, results.Metrics["allreduceFraction"],
			results.Metrics["dataloadFraction"], results.Metrics["computeFraction"], margin, note))
}

// borderlineMargin is the margin below which a bottleneck class is reported as
// borderline: run-to-run differences of a few hundredths in the fractions are
// normal, so such a class can flip on a repeat.
const borderlineMargin = 0.05

// bottleneckMargin is the distance of the run from the boundary that decided its
// class (see JobResults.BottleneckMargin). Same inputs as classifyBottleneck.
func bottleneckMargin(metrics map[string]string) (float64, bool) {
	ar, ok1 := parseFloatMetric(metrics, "allreduceFraction")
	dl, ok2 := parseFloatMetric(metrics, "dataloadFraction")
	cp, ok3 := parseFloatMetric(metrics, "computeFraction")
	if !ok1 || !ok2 || !ok3 {
		return 0, false
	}
	if cp >= computeBoundThreshold {
		return cp - computeBoundThreshold, true
	}
	return math.Min(computeBoundThreshold-cp, math.Abs(ar-dl)), true
}

// classifyBottleneck derives the dominant overhead class from the instrumented
// transfer fractions. Returns ok=false when the run is not instrumented (the
// transfer fractions are absent), so uninstrumented runs get no classification.
//
//	compute-bound       : compute_fraction >= computeBoundThreshold
//	communication-bound : otherwise, allreduce_fraction >= dataload_fraction
//	data-bound          : otherwise
func classifyBottleneck(metrics map[string]string) (string, bool) {
	ar, ok1 := parseFloatMetric(metrics, "allreduceFraction")
	dl, ok2 := parseFloatMetric(metrics, "dataloadFraction")
	cp, ok3 := parseFloatMetric(metrics, "computeFraction")
	if !ok1 || !ok2 || !ok3 {
		return "", false
	}
	switch {
	case cp >= computeBoundThreshold:
		return "compute-bound", true
	case ar >= dl:
		return "communication-bound", true
	default:
		return "data-bound", true
	}
}

// parseFloatMetric parses metrics[key] as a float64, reporting ok=false when the
// key is absent or unparseable.
func parseFloatMetric(metrics map[string]string, key string) (float64, bool) {
	s, ok := metrics[key]
	if !ok {
		return 0, false
	}
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	return f, true
}

// reconcileSucceeded polls the node pool delete operation until it completes,
// then logs confirmation and goes fully terminal.
func (r *DistributedTrainingReconciler) reconcileSucceeded(
	ctx context.Context,
	job *trainingv1.DistributedTraining,
) (ctrl.Result, error) {
	logger := log.FromContext(ctx)

	if job.Status.GKEOperationID == "" {
		// The Collecting-phase delete call was refused: retry it here.
		if job.Status.PoolTeardown == trainingv1.PoolTeardownPending ||
			job.Status.PoolTeardown == trainingv1.PoolTeardownDeleting {
			return r.continuePoolTeardown(ctx, job)
		}
		logger.Info("job is in terminal state", "phase", job.Status.Phase)
		return ctrl.Result{}, nil
	}

	done, err := r.Cloud.IsOperationDone(ctx, job.Status.GKEOperationID)
	if err != nil || !done {
		if err != nil {
			logger.Error(err, "polling node pool deletion operation", "operation", job.Status.GKEOperationID)
		}
		return ctrl.Result{RequeueAfter: requeueAfter}, nil
	}

	logger.Info("node pool deletion confirmed", "pool", r.nodePoolName(job))

	// The cloud no longer has the pool; drop the Node objects it may have left.
	// Their kubelets may still heartbeat for a while — retry until they are
	// NotReady (GKEOperationID stays set so we come back here).
	if !r.finishNodeCleanup(ctx, job, r.nodePoolName(job)) {
		return ctrl.Result{RequeueAfter: nodeCleanupRequeue}, nil
	}

	patch := client.MergeFrom(job.DeepCopy())
	job.Status.GKEOperationID = ""
	if err := r.Status().Patch(ctx, job, patch); err != nil {
		return ctrl.Result{}, fmt.Errorf("clearing GKEOperationID: %w", err)
	}
	return ctrl.Result{}, nil
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func boolPtr(b bool) *bool { return &b }
