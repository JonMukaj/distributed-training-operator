package controller

import (
	"context"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
)

// The CRD makes spec immutable (x-kubernetes-validations self == oldSelf): the
// controller fixes the topology in Pending and never re-reads most of the spec,
// so an edit would otherwise be accepted and silently ignored.
var _ = Describe("spec immutability", func() {
	ctx := context.Background()

	It("rejects a spec change but accepts metadata and status changes", func() {
		name := types.NamespacedName{Name: "dj-immutable-test", Namespace: "default"}
		job := &trainingv1.DistributedTraining{
			ObjectMeta: metav1.ObjectMeta{Name: name.Name, Namespace: name.Namespace},
			Spec: trainingv1.DistributedTrainingSpec{
				Backend:     trainingv1.BackendPyTorch,
				Hardware:    trainingv1.HardwareSpec{Type: trainingv1.HardwareGPU, NodePoolName: "dj-imm-x"},
				Topology:    trainingv1.TopologySpec{Nodes: 2, ProcessesPerNode: 1},
				PytorchSpec: &trainingv1.PytorchSpec{Image: "img"},
				Training:    &trainingv1.TrainingSpec{BatchSize: 4, LearningRate: "2e-5", Epochs: 1},
			},
		}
		Expect(k8sClient.Create(ctx, job)).To(Succeed())
		DeferCleanup(func() { _ = k8sClient.Delete(ctx, job) })

		// Spec edit: rejected by the API server.
		edited := job.DeepCopy()
		edited.Spec.Topology.Nodes = 5
		err := k8sClient.Patch(ctx, edited, client.MergeFrom(job))
		Expect(apierrors.IsInvalid(err)).To(BeTrue(), "expected Invalid, got %v", err)
		Expect(err.Error()).To(ContainSubstring("spec is immutable"))

		// Metadata edit (what the controller does for its finalizer): accepted.
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		labelled := job.DeepCopy()
		labelled.Labels = map[string]string{"example": "yes"}
		labelled.Finalizers = []string{finalizerName}
		Expect(k8sClient.Patch(ctx, labelled, client.MergeFrom(job))).To(Succeed())

		// Status edit: accepted (status subresource, spec untouched).
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		withStatus := job.DeepCopy()
		withStatus.Status.Phase = trainingv1.PhasePending
		Expect(k8sClient.Status().Patch(ctx, withStatus, client.MergeFrom(job))).To(Succeed())

		// Remove the finalizer so the deferred delete can complete.
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		cleared := job.DeepCopy()
		cleared.Finalizers = nil
		Expect(k8sClient.Patch(ctx, cleared, client.MergeFrom(job))).To(Succeed())
	})
})
