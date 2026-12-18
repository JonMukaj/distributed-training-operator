package controller

import (
	"context"
	"testing"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/record"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
)

// TestHistoryEntryRecordsRunCost locks the source of ActualCostUSD: the cost
// comes from the results of the run being recorded. reconcileCollecting writes
// the history entry before it assigns those results to job.Status.Results, so
// the status still holds the empty placeholder (or an earlier run's value).
func TestHistoryEntryRecordsRunCost(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := trainingv1.AddToScheme(scheme); err != nil {
		t.Fatalf("AddToScheme: %v", err)
	}

	cases := []struct {
		name   string
		status *trainingv1.JobResults
	}{
		{"status results not set", nil},
		{"status results empty placeholder", &trainingv1.JobResults{}},
		{"status results from an earlier run", &trainingv1.JobResults{EstimatedCostUSD: "9.99"}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			c := fake.NewClientBuilder().WithScheme(scheme).Build()
			r := &DistributedTrainingReconciler{
				Client:   c,
				Scheme:   scheme,
				Recorder: record.NewFakeRecorder(10),
			}

			job := &trainingv1.DistributedTraining{
				ObjectMeta: metav1.ObjectMeta{Name: "cost-job", Namespace: "default"},
				Spec: trainingv1.DistributedTrainingSpec{
					Backend:     trainingv1.BackendPyTorch,
					Hardware:    trainingv1.HardwareSpec{MachineType: "n3-A100x1-spot"},
					Topology:    trainingv1.TopologySpec{Nodes: 2, ProcessesPerNode: 1},
					PytorchSpec: &trainingv1.PytorchSpec{Image: "img"},
				},
			}
			job.Status.Results = tc.status

			results := &trainingv1.JobResults{
				TrainingTime:     "100s",
				ProvisioningTime: "30s",
				EstimatedCostUSD: "1.23",
				Metrics:          map[string]string{"totalSamples": "5000"},
			}

			r.writeHistoryEntry(ctx, job, results)

			list := &trainingv1.DistributedTrainingHistoryList{}
			if err := c.List(ctx, list, client.InNamespace("default")); err != nil {
				t.Fatalf("listing history: %v", err)
			}
			if len(list.Items) != 1 {
				t.Fatalf("got %d history entries, want 1", len(list.Items))
			}
			spec := list.Items[0].Spec
			if spec.ActualCostUSD != "1.23" {
				t.Errorf("ActualCostUSD = %q, want %q", spec.ActualCostUSD, "1.23")
			}
			if spec.Nodes != 2 {
				t.Errorf("Nodes = %d, want 2", spec.Nodes)
			}
			if got := spec.Throughput.AsApproximateFloat64(); got != 50 {
				t.Errorf("Throughput = %v, want 50", got)
			}
		})
	}
}
