package controller

import (
	"context"
	"strings"
	"testing"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
)

// poolNode builds an unstructured Node: Ready since readySince, optional GPU, optional NFD label.
func poolNode(name, ready string, readySince time.Time, gpu *string, nfd bool) map[string]any {
	n := nodeObj(ready, gpu)
	conds := n["status"].(map[string]any)["conditions"].([]any)
	conds[1].(map[string]any)["lastTransitionTime"] = readySince.UTC().Format(time.RFC3339)
	labels := map[string]any{}
	if nfd {
		labels[nfdNvidiaLabel] = "true"
	}
	n["metadata"] = map[string]any{"name": name, "labels": labels}
	return n
}

// TestGPUMissingNodes locks the fail-fast rule: only a node Ready for longer than the
// grace period and still without an allocatable GPU counts as missing its GPU.
func TestGPUMissingNodes(t *testing.T) {
	now := time.Date(2026, 11, 27, 4, 30, 0, 0, time.UTC)
	grace := 10 * time.Minute
	nodes := []map[string]any{
		poolNode("ok-gpu", "True", now.Add(-20*time.Minute), strp("1"), true),      // has its GPU
		poolNode("young", "True", now.Add(-3*time.Minute), nil, false),             // device plugin may still be starting
		poolNode("no-gpu", "True", now.Add(-12*time.Minute), nil, false),           // the spot case: no PCI device
		poolNode("plugin-late", "True", now.Add(-15*time.Minute), strp("0"), true), // device seen, plugin not advertising
		poolNode("not-ready", "False", now.Add(-40*time.Minute), nil, false),       // not Ready: the timeout handles it
		poolNode("bad-time", "True", time.Time{}, nil, false),                      // epoch: treated as old
		{"metadata": map[string]any{"name": "no-status"}},                          // no status at all
	}
	got := gpuMissingNodes(nodes, now, grace)
	names := map[string]gpuMissingNode{}
	for _, m := range got {
		names[m.name] = m
	}
	for _, want := range []string{"no-gpu", "plugin-late", "bad-time"} {
		if _, ok := names[want]; !ok {
			t.Errorf("%s not reported (got %v)", want, got)
		}
	}
	for _, not := range []string{"ok-gpu", "young", "not-ready", "no-status"} {
		if _, ok := names[not]; ok {
			t.Errorf("%s reported as missing its GPU", not)
		}
	}
	if names["no-gpu"].pciVisible || !names["plugin-late"].pciVisible {
		t.Errorf("pciVisible wrong: %+v", got)
	}
	if names["no-gpu"].readyFor != 12*time.Minute {
		t.Errorf("readyFor = %s, want 12m0s", names["no-gpu"].readyFor)
	}
	msg := describeGPUMissing([]gpuMissingNode{names["no-gpu"]}, grace)
	if !strings.Contains(msg, "no-gpu") || !strings.Contains(msg, "no NVIDIA PCI device visible") {
		t.Errorf("message lacks the node or the cause: %q", msg)
	}
}

// A provisioning failure must delete the pool in the same status write that fails
// the job, so a Failed run stops billing; deleting the CR later waits for that delete.
var _ = Describe("failProvisioningAndTearDown", func() {
	ctx := context.Background()

	It("marks the job Failed and records the pool deletion as the teardown operation", func() {
		name := types.NamespacedName{Name: "dj-gpu-missing-test", Namespace: "default"}
		job := &trainingv1.DistributedTraining{
			ObjectMeta: metav1.ObjectMeta{Name: name.Name, Namespace: name.Namespace, Finalizers: []string{finalizerName}},
			Spec: trainingv1.DistributedTrainingSpec{
				Backend:     trainingv1.BackendPyTorch,
				Hardware:    trainingv1.HardwareSpec{Type: trainingv1.HardwareGPU, NodePoolName: "dj-gpu-miss"},
				Topology:    trainingv1.TopologySpec{Nodes: 2, ProcessesPerNode: 1},
				PytorchSpec: &trainingv1.PytorchSpec{Image: "img"},
				Training:    &trainingv1.TrainingSpec{BatchSize: 4, LearningRate: "2e-5", Epochs: 1},
			},
		}
		Expect(k8sClient.Create(ctx, job)).To(Succeed())
		now := metav1.Now()
		job.Status.Phase = trainingv1.PhaseProvisioning
		job.Status.GKEOperationID = "create:1:2"
		job.Status.ProvisioningStartTime = &now
		Expect(k8sClient.Status().Update(ctx, job)).To(Succeed())

		cloudStub := &recordingCloud{done: map[string]bool{"create:1:2": true}}
		r := &DistributedTrainingReconciler{Client: k8sClient, Scheme: k8sClient.Scheme(), Cloud: cloudStub,
			Recorder: record.NewFakeRecorder(10)}

		_, err := r.failProvisioningAndTearDown(ctx, job, "dj-gpu-miss", "node X has no GPU")
		Expect(err).NotTo(HaveOccurred())
		Expect(cloudStub.deleteCalls).To(Equal([]string{"dj-gpu-miss"}))

		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		Expect(job.Status.Phase).To(Equal(trainingv1.PhaseFailed))
		Expect(job.Status.TeardownOperationID).To(Equal("delete:dj-gpu-miss"))
		Expect(job.Status.Message).To(ContainSubstring("node pool deletion started"))

		// Deleting the CR now waits for that delete instead of issuing another.
		Expect(k8sClient.Delete(ctx, job)).To(Succeed())
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		cloudStub.done["delete:dj-gpu-miss"] = false
		res, err := r.reconcileDelete(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(res.RequeueAfter).To(BeNumerically(">", 0))
		Expect(cloudStub.deleteCalls).To(HaveLen(1))
	})
})
