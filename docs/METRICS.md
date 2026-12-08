# Metrics, dashboard and figures

What every panel of the **DistributedTraining Operator** Grafana dashboard shows, how the number is produced
(training script → operator → Prometheus → PromQL), and which thesis figure each analysis output is. Dashboard
JSON: `operator/config/grafana/distributedtraining-dashboard.json` (reload with `kubectl apply -k config/grafana`).
Measured values below are from the E1 series (Pythia-410M full fine-tuning, `n3-A100x1-spot`, 1-10 nodes) unless
stated otherwise.

## 0. How to read any panel

**One value per run.** Every operator metric is a gauge labelled `namespace` and `dj_name` (the CR name), set once
when the run reaches `Collecting`/`Succeeded`. Panels show the **latest value per CR name**, not a time series.
Re-creating a CR with the same name overwrites its values.

**Variables.** `namespace` and `dj_name` (regex, e.g. `e1-n.*` for one series) come from
`distributedtraining_phase_transitions_total`, so a run appears once it has entered its first phase.

**Two clocks.**
- *wall clock / operator time*: PyTorchJob `Running` → `completionTime`. Includes model load, held-out eval and
  the final save; excludes provisioning, scheduling and image pull. This is what the solver fits.
- *inner loop*: HuggingFace `train_runtime`, the training loop only.

The gap is the serial work inside the job, roughly constant in seconds.

**Where the raw numbers come from.** `script/gpu/finetune.py` writes `all_results.json` and
`transfer_profile.json` to the output PVC. The collector reads both into `status.results.metrics` (camelCase),
writes the history CR, classifies the bottleneck and sets the gauges (`phases.go`, `metrics.go`). Offline,
`script/replay_metrics.py` reproduces the same gauges from the archives.

**Vocabulary.** P(n) = p · n · η(n), η(n) = 1 / (1 + α (n − 1)). α = 0 is linear scaling; α = 1 means n nodes are
no faster than one.

## 1. Training Overview

| Panel | Metric | Set from |
|---|---|---|
| Nodes Provisioned | `distributedtraining_nodes_provisioned` | pool size when Ready (objective runs: the solver's choice) |
| Actual Cost (USD) | `distributedtraining_cost_usd_actual` | nodes × price/h × (provisioning + training)/3600 |
| Training Duration | `distributedtraining_training_seconds` | PyTorchJob `Running` → `completionTime`; `Running` = master pod running, so multi-node runs include ~45-60 s of worker start-up (PROJECT.md §5) |
| Collection Duration | `distributedtraining_collection_seconds` | reading results from the PVC; should stay in seconds |
| Provisioning Duration | `distributedtraining_provisioning_seconds` | pool request → all nodes Ready **and** `nvidia.com/gpu` allocatable (VM ~5 min + GPU plugin ~2 min) |

Cost grows with n unless scaling is near-linear, because provisioning minutes are paid per node.

## 2. Solver Accuracy (objective CRs only)

- **Training Time: Predicted vs Actual**: `distributedtraining_solver_estimated_time_seconds` vs
  `distributedtraining_training_seconds`. Training time only; provisioning is outside the target but inside the
  cost.
- **Cost: Predicted vs Actual**: `distributedtraining_solver_estimated_cost_usd` (nodes × price × (predicted
  training + average provisioning)) vs actual. Inherits the time error plus the provisioning average.
- **Objective: Target Time / Max Budget**: `distributedtraining_objective_target_time_seconds`,
  `_objective_max_cost_usd`, from `spec.objective`. A target no node count meets gives the *"targetTime unreachable
  at maxNodes"* event and a fallback to `maxNodes`.

## 3. Solver Learning

- **Scaling overhead α**: `distributedtraining_solver_alpha`, fitted from the history the objective run saw.
  Values above 1 are reported, not clipped (since v3.5.0). Fitted to wall-clock throughput, so the serial
  remainder inflates it (LoRA: 0.32 wall clock vs 0.21 inner loop). On E1 the inner-loop α falls with n (1.01 at 2,
  0.34 at 10): the single-α model has the wrong shape (`docs/PROJECT.md` 6.2). With `scalingModel: communication`
  the `ScalingModel` event carries compute, data load, L, B and serial time instead.
- **Solver-Selected Nodes**: `distributedtraining_solver_nodes_selected`, the smallest n meeting the target
  within budget. Compared with the naive maximum, this is the chapter 5 cost argument.
- **Time Prediction Error %**: (actual − predicted) / predicted × 100. A consistent positive bias means a missing
  fixed cost.
- **α convergence across runs** (time series): only meaningful live or from a Prometheus snapshot.

## 4. Training Metrics

- **Throughput per run**: `training_metric{metric="samplesPerSecond"}` = `train_samples_per_second`, the
  inner-loop rate. E1 1 node, micro-batch 16: about 81 samples/s.
- **Loss per run**: `training_metric{metric="loss"}`, `eval_loss` when present. Expect small drift with n; a large
  jump means a bug. Synthetic eval loss 10.8-10.9; WikiText about 3.28.

## 5. Workflow Comparison

**Pod Runtime — Baseline vs Operator at same N**: `distributedtraining_training_seconds` side by side. Built for
the GKE campaign (manual runs pushed through the Pushgateway); on Hyperstack it lists the selected runs.

## 6. Transfer Analysis

**Transfer fractions per run**: `distributedtraining_compute_fraction`, `_dataload_fraction`,
`_allreduce_fraction`, measured after `--profile_warmup_steps`:

- *compute* = `on_step_begin` → `on_step_end` (GPU-synchronised) **minus the AllReduce time**, ÷ window. Images
  before v2.6.0 report the whole window; `analyze.py` corrects them.
- *data load* = time in `get_batch_samples` (`dataloader_timed: true`), ÷ window. NFS reads land here.
- *AllReduce* = time with at least one AllReduce in flight (CUDA events, union of intervals), ÷ window. An upper
  bound, since DDP overlaps communication with backward. Images before v2.5.0 measured kernel enqueue; discard
  their fractions.

The three sum to about 1. E1: AllReduce 0 → 0.52 → 0.75 from 1 to 2 to 10 nodes; data load 1-2 % also on NFS (E2).
LoRA: compute ≈ 0.94, AllReduce near zero (369 kB per step): the control.

**AllReduce bandwidth**: `distributedtraining_allreduce_bandwidth_mbs` = ring estimate 2(n−1)/n × bytes handed
to NCCL ÷ AllReduce time (**derived**). E1 2 nodes: about 510-600 MB/s, below the 6-8 Gbit/s link. A value in GB/s
means the timer is wrong.

**NFS read bandwidth**: `distributedtraining_nfs_read_bandwidth_mbs` = `nfs_read_bytes` ÷ data-load time. Zero
for synthetic data and page-cache hits; a cache-state signal more than a volume measure (`docs/PROJECT.md`
finding 9). From image v2.8.0 prefer `nfs_server_read_bytes` in the profile.

**Bottleneck class**: the operator's rule rebuilt in PromQL: compute ≥ 0.6 → compute-bound (1); else AllReduce ≥
data load → communication-bound (2); else data-bound (3). Authoritative: `status.results.bottleneck` and the
`Bottleneck` event (with `bottleneckMargin`). 0.6 is a chosen constant; say so for borderline runs.

## 7. Scaling Summary

- **Throughput: wall clock (W ÷ training s) vs inner loop**: the gap is the serial remainder. LoRA: 83 vs 151 at 1
  node (remainder ~45 % of the window).
- **Per-node wall-clock throughput**: ratio to the 1-node bar is η(n); α = (1 − η)/(η (n − 1)).
- **Per-run scaling summary** (table): nodes, provisioning, training, W/T, α, fractions, cost; every query wrapped
  in `max by (namespace, dj_name)`. The thesis results table in one panel (Inspect → Data → CSV).

## 8. Quality & Lifecycle

- **Perplexity**: `training_metric{metric="perplexity"}` = exp(eval_loss). LoRA 4.6-4.7; WikiText 13.97-15.41
  (archived E2 runs, rising with n; an earlier "about 21" did not match them); the synthetic value (~50,000) is
  meaningless and shown for completeness.
- **Runs reaching Succeeded / Failed**: count of CRs that entered each phase. Every Failed gets a line in
  `results/<RUN>/notes.txt`.

## 9. Not on the dashboard

| Quantity | Where |
|---|---|
| `hook_coverage` | `transfer_profile.json` only |
| grad / AllReduce / NFS / checkpoint bytes | `transfer_profile.json`; `training_metric{metric="gradSizeBytes"\|"totalAllreduceBytes"\|"nfsReadBytes"\|…}`; grad and AllReduce bytes also in history |
| `total_reduced_bytes`, `train_runtime` | `transfer_profile.json` / `all_results.json` |
| per-step loss curve | `trainer_state.json` |
| the solver's reasoning | `Solver` and `ScalingModel` events on the objective CR |
| image and command of a run | `cr.yaml` in the archive |
| series grouping | history `spec.configHash` |

## 10. Thesis figures (`make analyze`)

`make analyze` (from `operator/`; `NETPROBE_GBIT=<Gbit/s>` adds the link-rate line) reads `results/` and writes
`analysis_out/figures/<name>.png|pdf`, `analysis_out/tables.md` and one CSV per table. It skips `*-warmup` runs,
runs whose AllReduce timer was rejected (from AllReduce-based figures), and any figure whose data does not exist
yet.

| Figure | Shows | Section | Table |
|---|---|---|---|
| `fig_time_breakdown` | one bar per run: compute, AllReduce, data-load shares | 6.4, 6.5 | `runs`, `bottleneck` |
| `fig_scaling` | speedup vs n per series with the ideal line; left wall clock, right inner loop | 6.3 | `scaling` |
| `fig_scaling_models` | efficiency and AllReduce time per step, measured vs Amdahl vs communication-aware | 6.6 | `model_loo`, `model_transfer` |
| `fig_alpha_vs_allreduce` | α (wall clock and inner loop) vs AllReduce share, with Spearman ρ and Pearson r. On E1 the slope is negative | 6.6 | `alpha_correlation` |
| `fig_allreduce_bandwidth` | achieved AllReduce bandwidth per multi-node run vs the iperf3 rate | 6.4 | `instrumentation` |
| `fig_solver_accuracy` | predicted vs actual per objective run; leave-one-node-count-out | 5.2 | `solver_live`, `solver_loo` |
| `fig_cost_<series>` | cost per run: naive maximum (orange), solver-chosen (blue), other fixed runs (grey) | 5.4 | `cost_vs_naive` |
| `fig_provisioning` | provisioning minutes per node count, with the median | 5.5 | `provisioning` |
| `fig_gpu_timeline` | DCGM GPU metrics over a run; needs `results/<RUN>/gpu_metrics.json` (`make gpu-metrics RUN=<run>`) | 5.5 | `gpu_metrics` |

Notes: series keep one colour in every figure (`e1` blue, `e2` orange, `lora` aqua); captions name model and data.
Efficiency η is in the `scaling` table, not drawn. Check label collisions and axis ranges by eye before using a
figure in a chapter.
