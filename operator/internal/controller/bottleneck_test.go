package controller

import (
	"math"
	"testing"
)

func TestClassifyBottleneck(t *testing.T) {
	cases := []struct {
		name    string
		metrics map[string]string
		want    string
		wantOK  bool
	}{
		{
			name:    "not instrumented → no classification",
			metrics: map[string]string{"samplesPerSecond": "10"},
			want:    "", wantOK: false,
		},
		{
			name:    "compute dominates → compute-bound",
			metrics: map[string]string{"allreduceFraction": "0.15", "dataloadFraction": "0.10", "computeFraction": "0.75"},
			want:    "compute-bound", wantOK: true,
		},
		{
			name:    "allreduce over dataload below compute threshold → communication-bound",
			metrics: map[string]string{"allreduceFraction": "0.40", "dataloadFraction": "0.20", "computeFraction": "0.40"},
			want:    "communication-bound", wantOK: true,
		},
		{
			name:    "dataload dominates → data-bound",
			metrics: map[string]string{"allreduceFraction": "0.20", "dataloadFraction": "0.45", "computeFraction": "0.35"},
			want:    "data-bound", wantOK: true,
		},
		{
			name:    "compute exactly at threshold → compute-bound",
			metrics: map[string]string{"allreduceFraction": "0.30", "dataloadFraction": "0.10", "computeFraction": "0.60"},
			want:    "compute-bound", wantOK: true,
		},
		{
			name:    "unparseable fraction → no classification",
			metrics: map[string]string{"allreduceFraction": "x", "dataloadFraction": "0.1", "computeFraction": "0.5"},
			want:    "", wantOK: false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := classifyBottleneck(tc.metrics)
			if got != tc.want || ok != tc.wantOK {
				t.Errorf("classifyBottleneck() = (%q, %v), want (%q, %v)", got, ok, tc.want, tc.wantOK)
			}
		})
	}
}

// TestBottleneckMargin: the distance from the boundary that decided the class. The
// first two cases are the archived e3-n2 and e1-n2 profiles.
func TestBottleneckMargin(t *testing.T) {
	cases := []struct {
		name    string
		metrics map[string]string
		want    float64
	}{
		{"e3-n2: compute-bound, just over the threshold",
			map[string]string{"allreduceFraction": "0.379", "dataloadFraction": "0.015", "computeFraction": "0.606"}, 0.006},
		{"e1-n2: communication-bound, limited by the compute threshold",
			map[string]string{"allreduceFraction": "0.516", "dataloadFraction": "0.008", "computeFraction": "0.476"}, 0.124},
		{"communication vs data load decides",
			map[string]string{"allreduceFraction": "0.30", "dataloadFraction": "0.28", "computeFraction": "0.42"}, 0.02},
		{"exactly at the threshold",
			map[string]string{"allreduceFraction": "0.30", "dataloadFraction": "0.10", "computeFraction": "0.60"}, 0},
	}
	for _, tc := range cases {
		got, ok := bottleneckMargin(tc.metrics)
		if !ok || math.Abs(got-tc.want) > 1e-9 {
			t.Errorf("%s: margin %v (ok=%v), want %v", tc.name, got, ok, tc.want)
		}
	}
	if _, ok := bottleneckMargin(map[string]string{"computeFraction": "0.5"}); ok {
		t.Error("missing fractions must give no margin")
	}
}
