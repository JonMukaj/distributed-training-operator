package controller

import (
	"context"
	"errors"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
	"github.com/JonMukaj/distributed-training-operator/internal/backend"
)

// phaseBackend is a JobBackend that only answers the status calls
// reconcileRunning makes; anything else would panic on the nil interface.
type phaseBackend struct {
	backend.JobBackend
	phase, message string
}

func (b *phaseBackend) GetPhase(context.Context, client.Client, string, string) (string, string, error) {
	return b.phase, b.message, nil
}

func (b *phaseBackend) GetStartTime(context.Context, client.Client, string, string) (time.Time, error) {
	return time.Time{}, nil
}

func newRunningJob(ctx context.Context, name, pool string, mutate func(*trainingv1.DistributedTrainingStatus)) *trainingv1.DistributedTraining {
	job := &trainingv1.DistributedTraining{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "default", Finalizers: []string{finalizerName}},
		Spec: trainingv1.DistributedTrainingSpec{
			Backend:     trainingv1.BackendPyTorch,
			Hardware:    trainingv1.HardwareSpec{Type: trainingv1.HardwareGPU, NodePoolName: pool},
			Topology:    trainingv1.TopologySpec{Nodes: 2, ProcessesPerNode: 1},
			PytorchSpec: &trainingv1.PytorchSpec{Image: "img"},
			Training:    &trainingv1.TrainingSpec{BatchSize: 4, LearningRate: "2e-5", Epochs: 1},
		},
	}
	Expect(k8sClient.Create(ctx, job)).To(Succeed())
	job.Status.Phase = trainingv1.PhaseRunning
	job.Status.JobName = name
	job.Status.NodePoolSize = 2
	if mutate != nil {
		mutate(&job.Status)
	}
	Expect(k8sClient.Status().Update(ctx, job)).To(Succeed())
	return job
}

// A job that fails after its pool exists must not leave the nodes billing until
// someone deletes the CR: the pool is deleted on the way to Failed, the delete
// is retried while the cloud refuses it, and deleting the CR afterwards does not
// delete by name a second time.
var _ = Describe("node pool teardown of a failed job", func() {
	ctx := context.Background()

	newReconciler := func(cloudStub *recordingCloud, b backend.JobBackend) *DistributedTrainingReconciler {
		return &DistributedTrainingReconciler{
			Client: k8sClient, Scheme: k8sClient.Scheme(), Cloud: cloudStub,
			Recorder: record.NewFakeRecorder(20),
			Backends: map[trainingv1.BackendType]backend.JobBackend{trainingv1.BackendPyTorch: b},
		}
	}

	It("deletes the pool when the backend job fails, waits for the cloud, then goes terminal", func() {
		name := types.NamespacedName{Name: "dj-fail-running", Namespace: "default"}
		job := newRunningJob(ctx, name.Name, "dj-fail-a", nil)
		cloudStub := &recordingCloud{done: map[string]bool{"delete:dj-fail-a": false}}
		r := newReconciler(cloudStub, &phaseBackend{phase: "Failed", message: "OOMKilled"})

		res, err := r.reconcileRunning(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(res.RequeueAfter).To(BeNumerically(">", 0), "a status write alone does not trigger the next reconcile")
		Expect(cloudStub.deleteCalls).To(Equal([]string{"dj-fail-a"}))
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		Expect(job.Status.Phase).To(Equal(trainingv1.PhaseFailed))
		Expect(job.Status.Message).To(ContainSubstring("OOMKilled"))
		Expect(job.Status.PoolTeardown).To(Equal(trainingv1.PoolTeardownDeleting))
		Expect(job.Status.TeardownOperationID).To(Equal("delete:dj-fail-a"))

		// Cloud still deleting → keep polling, no second delete call.
		res, err = r.reconcileFailed(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(res.RequeueAfter).To(BeNumerically(">", 0))
		Expect(cloudStub.deleteCalls).To(HaveLen(1))

		// Cloud confirms → Done, terminal.
		cloudStub.done["delete:dj-fail-a"] = true
		res, err = r.reconcileFailed(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(res.RequeueAfter).To(BeZero())
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		Expect(job.Status.PoolTeardown).To(Equal(trainingv1.PoolTeardownDone))
		Expect(job.Status.NodePoolSize).To(BeZero())

		// Deleting the CR now must not delete by name again (the name may be reused).
		Expect(k8sClient.Delete(ctx, job)).To(Succeed())
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		_, err = r.reconcileDelete(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(cloudStub.deleteCalls).To(HaveLen(1))
		Expect(k8sClient.Get(ctx, name, job)).NotTo(Succeed(), "finalizer removed, object gone")
	})

	It("retries a refused delete call until the cloud accepts it", func() {
		name := types.NamespacedName{Name: "dj-fail-refused", Namespace: "default"}
		job := newRunningJob(ctx, name.Name, "dj-fail-b", nil)
		cloudStub := &recordingCloud{done: map[string]bool{"delete:dj-fail-b": true},
			deleteErr: errors.New("400: Cluster 1 is reconciling")}
		r := newReconciler(cloudStub, &phaseBackend{phase: "Failed", message: "boom"})

		_, err := r.reconcileRunning(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		Expect(job.Status.Phase).To(Equal(trainingv1.PhaseFailed))
		Expect(job.Status.PoolTeardown).To(Equal(trainingv1.PoolTeardownPending))

		res, err := r.reconcileFailed(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(res.RequeueAfter).To(BeNumerically(">", 0))
		Expect(cloudStub.deleteCalls).To(HaveLen(2))
		Expect(job.Status.PoolTeardown).To(Equal(trainingv1.PoolTeardownPending))

		cloudStub.deleteErr = nil
		_, err = r.reconcileFailed(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(job.Status.PoolTeardown).To(Equal(trainingv1.PoolTeardownDeleting))
		_, err = r.reconcileFailed(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		Expect(job.Status.PoolTeardown).To(Equal(trainingv1.PoolTeardownDone))
		Expect(cloudStub.deleteCalls).To(HaveLen(3))

		Expect(k8sClient.Delete(ctx, job)).To(Succeed())
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		_, err = r.reconcileDelete(ctx, job)
		Expect(err).NotTo(HaveOccurred())
	})

	It("fails a job whose backend job never starts running, and leaves a started one alone", func() {
		long := metav1.NewTime(time.Now().Add(-2 * time.Hour))
		stuck := types.NamespacedName{Name: "dj-never-started", Namespace: "default"}
		job := newRunningJob(ctx, stuck.Name, "dj-fail-c", func(s *trainingv1.DistributedTrainingStatus) {
			s.JobSubmittedAt = &long
		})
		cloudStub := &recordingCloud{done: map[string]bool{"delete:dj-fail-c": true, "delete:dj-fail-d": true}}
		r := newReconciler(cloudStub, &phaseBackend{phase: "Running", message: "pods pending"})

		_, err := r.reconcileRunning(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(k8sClient.Get(ctx, stuck, job)).To(Succeed())
		Expect(job.Status.Phase).To(Equal(trainingv1.PhaseFailed))
		Expect(job.Status.Message).To(ContainSubstring("did not start running"))
		Expect(cloudStub.deleteCalls).To(Equal([]string{"dj-fail-c"}))

		// Same age, but training has started: a long run is not a stuck run.
		started := types.NamespacedName{Name: "dj-long-run", Namespace: "default"}
		running := newRunningJob(ctx, started.Name, "dj-fail-d", func(s *trainingv1.DistributedTrainingStatus) {
			s.JobSubmittedAt = &long
			s.TrainingStartTime = &long
		})
		_, err = r.reconcileRunning(ctx, running)
		Expect(err).NotTo(HaveOccurred())
		Expect(k8sClient.Get(ctx, started, running)).To(Succeed())
		Expect(running.Status.Phase).To(Equal(trainingv1.PhaseRunning))
		Expect(cloudStub.deleteCalls).To(HaveLen(1))

		for _, j := range []*trainingv1.DistributedTraining{job, running} {
			patch := client.MergeFrom(j.DeepCopy())
			controllerutil.RemoveFinalizer(j, finalizerName)
			Expect(k8sClient.Patch(ctx, j, patch)).To(Succeed())
			Expect(k8sClient.Delete(ctx, j)).To(Succeed())
		}
	})

	It("retries in Succeeded a delete call that Collecting recorded as refused", func() {
		name := types.NamespacedName{Name: "dj-succeeded-pending", Namespace: "default"}
		job := newRunningJob(ctx, name.Name, "dj-fail-e", func(s *trainingv1.DistributedTrainingStatus) {
			s.Phase = trainingv1.PhaseSucceeded
			s.PoolTeardown = trainingv1.PoolTeardownPending
		})
		cloudStub := &recordingCloud{done: map[string]bool{"delete:dj-fail-e": true}}
		r := newReconciler(cloudStub, &phaseBackend{})

		res, err := r.reconcileSucceeded(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(res.RequeueAfter).To(BeNumerically(">", 0))
		Expect(cloudStub.deleteCalls).To(Equal([]string{"dj-fail-e"}))
		_, err = r.reconcileSucceeded(ctx, job)
		Expect(err).NotTo(HaveOccurred())
		Expect(k8sClient.Get(ctx, name, job)).To(Succeed())
		Expect(job.Status.PoolTeardown).To(Equal(trainingv1.PoolTeardownDone))

		patch := client.MergeFrom(job.DeepCopy())
		controllerutil.RemoveFinalizer(job, finalizerName)
		Expect(k8sClient.Patch(ctx, job, patch)).To(Succeed())
		Expect(k8sClient.Delete(ctx, job)).To(Succeed())
	})
})
