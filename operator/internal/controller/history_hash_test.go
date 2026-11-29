package controller

import (
	"testing"

	trainingv1 "github.com/JonMukaj/distributed-training-operator/api/v1"
)

// e1Job mirrors the spec of the archived e1-n2-b16 CR (defaults applied), whose
// history entries carry the hash below.
func e1Job(command []string) *trainingv1.DistributedTraining {
	return &trainingv1.DistributedTraining{
		Spec: trainingv1.DistributedTrainingSpec{
			Backend:  trainingv1.BackendPyTorch,
			Hardware: trainingv1.HardwareSpec{MachineType: "n3-A100x1-spot"},
			Model:    &trainingv1.ModelSpec{Name: "EleutherAI/pythia-410m"},
			Dataset:  &trainingv1.DatasetSpec{Name: "synthetic", Split: "train"},
			Training: &trainingv1.TrainingSpec{
				BatchSize:             16,
				GradAccumulationSteps: 16,
				Epochs:                1,
				ValidationSplit:       "0.2",
			},
			PytorchSpec: &trainingv1.PytorchSpec{Command: command},
		},
	}
}

// recordedE1Hash is the config hash of the E1 batch-16 history entries written
// before the gradient dtype was part of the hash.
const recordedE1Hash = "e43e19e7e52416433bed594069e37be55f352cb786e97ceea755a9d19f01674"

// TestConfigHashFP32Unchanged locks backward compatibility: fp32 jobs, with or
// without an explicit flag, keep the hash already stored in history.
func TestConfigHashFP32Unchanged(t *testing.T) {
	for name, cmd := range map[string][]string{
		"no command":         nil,
		"no flag":            {"torchrun", "finetune.py", "--bf16=True"},
		"explicit fp32 (=)":  {"torchrun", "finetune.py", "--grad_comm_dtype=fp32"},
		"explicit fp32 (sp)": {"torchrun", "finetune.py", "--grad_comm_dtype", "fp32"},
	} {
		if got := computeConfigHash(e1Job(cmd)); got != recordedE1Hash {
			t.Errorf("%s: hash %s, want the recorded %s", name, got, recordedE1Hash)
		}
	}
}

// TestConfigHashSeparatesBF16 checks that a bf16 gradient exchange gets its own
// history series, whichever way the flag is written.
func TestConfigHashSeparatesBF16(t *testing.T) {
	eq := computeConfigHash(e1Job([]string{"torchrun", "finetune.py", "--grad_comm_dtype=bf16"}))
	sp := computeConfigHash(e1Job([]string{"torchrun", "finetune.py", "--grad_comm_dtype", "bf16"}))
	if eq == recordedE1Hash {
		t.Fatalf("bf16 job shares the fp32 hash %s", eq)
	}
	if eq != sp {
		t.Errorf("flag spellings disagree: %s vs %s", eq, sp)
	}
	// Same value script/solver_whatif.py config_hash() computes for the archived
	// e3-n2 CR, so the offline re-keying and the operator agree.
	const e3Hash = "6b0d32e0fe8873858b684aefe737930876b10cbd4ea7b84fb3463246c9a8271"
	if eq != e3Hash {
		t.Errorf("bf16 hash %s, want %s (the offline scripts' value)", eq, e3Hash)
	}
}

func TestGradCommDtype(t *testing.T) {
	cases := []struct {
		ps   *trainingv1.PytorchSpec
		want string
	}{
		{nil, "fp32"},
		{&trainingv1.PytorchSpec{}, "fp32"},
		{&trainingv1.PytorchSpec{Command: []string{"--grad_comm_dtype=BF16"}}, "bf16"},
		{&trainingv1.PytorchSpec{Command: []string{"--grad_comm_dtype", "bf16"}}, "bf16"},
		{&trainingv1.PytorchSpec{Command: []string{"--grad_comm_dtype"}}, "fp32"}, // dangling flag
	}
	for _, c := range cases {
		if got := gradCommDtype(c.ps); got != c.want {
			t.Errorf("gradCommDtype(%+v) = %q, want %q", c.ps, got, c.want)
		}
	}
}
