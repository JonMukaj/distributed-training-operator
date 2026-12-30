# Project state — read this first

Last updated 2026-12-30 (section 2, campaign 2). The single entry point: what the project is, what the thesis
claims, the results so far, what is done, and what to do next.

| File | Use |
|---|---|
| `README.md` | setup and every command: cluster, dependencies, operator, runs, teardown, remediation |
| `EXPERIMENTS.md` | runbook for experiment days: pre-flight, run matrix and order, per-run checks, failure playbook |
| `docs/PROJECT.md` | this file: claim, scope, results, findings, chapter plan, next steps |
| `docs/METRICS.md` | Grafana panels and thesis figures: what each shows and how it is computed |
| `docs/NEXT_STEPS.md` | **the ordered checklist** for the remaining cluster runs (campaign 2 only since 2026-12-26; the thesis checklist is in its git history); tick items there, keep its Status line current |
| `docs/SCALING_MODELS.md` | the three solver models (Amdahl, communication, bytes) explained for others: equations, inputs, the evidence for and against each, objections and answers. Rewritten 2026-12-08 |
| `docs/THESIS_STANDARD.md` | the reference thesis (`main.pdf`): its standard, our gap list and fixes, candidate references, format checklist |
| `script/LOCAL_TESTING.md` | run the training script on the local GPU |
| `docs/references.md` | Chapter 2 reading list by section, core papers marked, tick when verified |
| `results/RUNLOG.md`, `analysis_out/tables.md` | generated (`make runlog`, `make analyze`); never edit by hand |
| `example/experiments.md` | the earlier GKE CPU campaign; historical, cite only |
| `operator/AGENTS.md`, `plan.md`, `feature.md`, `future-extension.md` | operator design notes; background for chapter 3 |

## 1. What this is

A master's thesis project. The artifact is a **Kubernetes operator** (Go, Kubebuilder, controller-runtime) in
`operator/` that runs distributed ML training jobs on ephemeral cloud node pools. A user submits one
`DistributedTraining` custom resource (CR). The operator provisions GPU nodes, runs a Kubeflow PyTorchJob (or a
Spark job), collects the results, writes a `DistributedTrainingHistory` entry, and tears the nodes down.

Two ideas make it a research project rather than a deployment script:

1. **History-driven topology solver.** Given an `objective` (target time and/or max cost) instead of a node count,
   the operator picks the node count from past runs of the same configuration. Two scaling models: Amdahl,
   `P(n) = p·n·η(n)` with `η = 1/(1 + α(n−1))`, and a communication-aware model built from the measured step
   costs (section 6.2).
2. **Data-transfer-aware scaling analysis.** The training script measures how much of each step goes to gradient
   AllReduce, data loading and compute, plus bytes and bandwidth. The operator stores the profile in history,
   classifies the run as compute-, communication- or data-bound, and exports Prometheus metrics.

Working title: *A History-Driven Kubernetes Operator for Distributed ML Training with Data-Transfer-Aware Scaling
Analysis.* Target about 80 pages.

## 2. Research questions and central claim

- **RQ1 (solver).** Can a scaling model fitted from the operator's own run history choose node counts that meet a
  time target, and how accurate is it for node counts it has not measured?
- **RQ2 (transfer analysis).** How is each step divided between computation, gradient exchange and data loading
  as nodes are added, and do these measurements predict the scaling efficiency?
- **RQ3 (intervention).** Does exchanging gradients in bf16 instead of fp32 recover the efficiency lost to
  communication, and can the model predict this effect in advance?

**Central claim (2026-12-08; the author's working claim, no advisor sign-off step).**

> An operator that records, in every run, how the training step divides into computation, gradient exchange and
> data loading can size the next run from its own history: the decomposition predicts across the step from one
> node to several, and predicts the effect of changing the exchanged gradient volume, where models fitted to
> throughput alone cannot. In the measured setting the cost of scaling out is a step at the second node; a
> per-hop latency model of the exchange was tested and rejected.

Evidence, all from `make analyze` and `script/solver_whatif.py --compare` (2026-12-08):

| Statement | Number |
|---|---|
| Two nodes are no faster than one | inner loop 440 s vs 440 s (E1), 444 s vs 459 s (E2); AllReduce 52 % of the step |
| Throughput models anchored at one node fail | operator Amdahl 15-25 %, a + b/n 16-31 % on multi-node counts; over 75 % for a held-out 1-node run |
| From two nodes on, one parameter is enough | Amdahl fitted on multi-node runs only: E1 1.7 % wall, 3.0 % inner (alpha about 0.13); weaker on E2 inner (15 %) and E3 (8-12 %), three points each |
| The decomposition predicts across the step | 1-node inner loop from multi-node runs: 3.4 % (E1), 2.0 % (E2) |
| It predicts a dtype change | bandwidth-only term fitted on E1 fp32 (B = 409 MB/s): bf16 inner loop within 2.1 %, 0.4 %, 2.1 % at 2, 5, 7 nodes. Post hoc: chosen after E3 was seen |
| Per-hop term rejected | pre-registered 1.2x at every n; measured 1.27x, 1.41x, 1.50x; no better than bandwidth only on E2 and E3 |
| bf16 gain grows with n | 1.27x, 1.41x, 1.50x (E3 vs E1); 1.32x at 2 nodes on WikiText with unchanged eval loss |

Not supported, do not write: "the single-parameter model has the wrong shape", "latency per hop", "8 % against
36 %" (that comparison was against Amdahl anchored at one node and dominated by the held-out 1-node point).
Weak spots to state: one run per node count above two; 11 measured steps at ten nodes; the bandwidth-only fit is
16-25 % off for fp32 at 2 and 10 nodes on E1 even though it predicts bf16 well; the growth term of the `bytes` model rests on
single runs at 7 and 10 nodes (see below). Closest prior work, read 2026-12-08 (review/28, review/29): Cynthia (ICPP 2019)
and Srifty (MLSys 2022); Srifty independently finds that AllReduce cost does not stay constant per byte with scale.

**Superseded claim (2026-11-27), kept for the record:** per-run measurements yield a model that predicts
considerably better than the single-parameter model, which fails because gradient-exchange cost does not grow
linearly with the node count.

**Solver model (decided 2026-12-08).** A third model, `scalingModel: bytes`, was added to the operator and the
offline tools: AllReduce(n) = S f (a + b (n - 2)) for n >= 2, zero at one node (`solver_comm.go`, `fitBytes`;
Python `CommModel(form="bytes")`). Zero at one node and proportionality to the bytes are derived; the linear
growth per byte is fitted, not derived, and departs from the ring cost model. With the network fitted across all 13
multi-node runs and every run at the predicted node count hidden (table `model_pooled`, `solver_whatif.py
--pooled nodes`): inner-loop error 3.7 % mean, 10.2 % worst, against 5.9 % (19.7 %) for the ring model and 6.4 %
(23.3 %) for bandwidth only. **Most of that gap is the single 10-node run**: without it the means are 3.6, 4.5
and 4.8 %. It predicts the 10-node run within 4.5 % where the other two miss by about 20 %. Within one series it is best on E1 only
(4.8 % wall) and no better than the others on E2 and E3. Chosen after the data were seen: its test is the
outstanding 10-node runs and the node-scaling probe, predictions in `EXPERIMENTS.md` §1. `auto` still means
`communication`; the three E2 objective samples set `bytes`. A finding to report whatever the outcome: the
blocking probe inside each run (256 MiB as bucket-sized chunks issued together, no training running) follows the ring bandwidth term (about 440 MB/s wire rate from 2 to 10
nodes), while the exchange during training rises from 0.86x to 1.41x of it.

**After campaign 2 (2026-12-30).** The 16 runs of campaign 2 are archived (34 runs in all). With every parameter
frozen on campaign 1, the three exchange forms predict the inner loop of the 13 valid multi-node runs with mean
errors of 5.6 % (ring), 6.1 % (bandwidth only) and 7.9 % (`bytes`); `bytes` is outside its 6 % limit and no form
leads by the 3 points fixed in advance. The numbers in the evidence table and the paragraph above are those of
campaign 1 only: the pooled fit over all 26 multi-node runs now gives 5.2 % (ring), 6.0 % (bandwidth only) and
6.8 % (`bytes`). What holds: constant compute, the step at the second node, throughput models off by 15 to 30 %,
exchange time proportional to bytes (bf16 gain predicted within 0.12 in advance), and a spread of up to 30 % in
exchange time between node pools. Outcome by rule: `EXPERIMENTS.md` §1d. Thesis: Sections 5.2 to 5.4, 6.6.3.

Open points, the author's to decide: spending the remaining cluster days on repeats at 5, 7 and 10 nodes;
fixed-samples speedups stated with the quality caveat; related work (Cynthia, Srifty, node autoscaling).

**Review against the reference thesis (2026-11-29, `docs/THESIS_STANDARD.md`).** Engineering, measurement validation
and the finding itself exceed the reference; the gaps are repetition (one run per node count), related-work breadth
(four systems), and chapters 5 and 6 having no data yet. The review's framing suggestion stands with the
points above: one question, *can the operator's own run history yield a scaling model that right-sizes training
jobs, and why does the single-α model fail*; the operator is the vehicle, the transfer analysis the evidence.

## 3. Scope decisions (settled; do not reopen without the author)

- **All measurements on Hyperstack**, CANADA-1, flavor `n3-A100x1-spot` at $1.08/node-hour. `n3-L40x1` ($1.00)
  was used only for the LoRA pilot; on-demand `n3-A100x1` is $1.35.
- **GKE** is an implemented provider, exercised in the earlier CPU campaign (`example/experiments.md`). It is
  cited, not re-measured. No cross-cloud performance claim.
- **One model:** Pythia-410M full fine-tuning for every evaluation run. The 101M LoRA model (`smol_llama`) is a
  pilot and a compute-bound control.
- **RQ3:** full E3 series (bf16 gradients on the E1 workload). E4 (bf16 on WikiText) dropped 2026-11-27; the
  archived `e4-n2` stays as one confirmation.
- **The run matrix is closed** except for the four cheap additions of 2026-11-29 (`EXPERIMENTS.md` §1c: `obj-e1-smoke`,
  `e1-n1-rep`, `e1-n10-rep`, `man-e2-n2`, about $4 of GPU time). Nothing else is needed before writing.
- **No image after v2.8.0 for the campaign** (decided 2026-11-29): within-run step-time spread is not recorded; variance is
  reported from repeats.
- **Future Work:** node-locality/zone scheduling, α decomposition, Pythia-1B, `/dev/shm` series, GKE-vs-Hyperstack
  performance, transport tuning for the NCCL gap (finding 11).
- **Changed by the author on 2026-12-26 (campaign 2).** Eight or more GPUs are not obtainable on Hyperstack, so no
  further 10-node run. Three points above no longer hold as written: a second model (Pythia-1B) is part of the
  evaluation, not future work; the run matrix is reopened with `EXPERIMENTS.md` §1d (a longer Pythia-410M job on
  WikiText in fp32 and bf16, and Pythia-1B, all at 7 nodes or fewer, predictions recorded before the runs); the
  bf16 runs on WikiText return through that long job. The 18 archived runs are campaign 1, on which the models
  were built. Planned, not run (2026-12-26).

## 4. Repo map

```
operator/                       Go operator (module root; run make from here)
  api/v1/                       CRD types: DistributedTraining, DistributedTrainingHistory
  internal/controller/          reconciler: phases.go (provisioning gate, teardown, stale-node
                                cleanup), solver.go, solver_comm.go, history.go, classifier, metrics
  internal/backend/             pytorch/ (PyTorchJob, start time, collection), spark/, collect/pvc.go
  internal/cloud/               provider.go interface; gke/ and hyperstack/ implementations
  config/                       CRDs, RBAC, overlays/{gke,hyperstack}, samples/, monitoring/,
                                grafana/ (dashboard JSON), prometheus-http/
  Makefile                      hs-*, gke-*, run-experiment, netprobe, archive-results,
                                monitoring-*, replay-*, analyze, runlog  (make help)
script/
  gpu/finetune.py               instrumented HF Trainer script (the one in the training image)
  gpu/Dockerfile, requirements  training image (torch 2.4.1, transformers<5, datasets<5)
  script.py                     minimal reference loop
  replay_metrics.py             push archived runs into a local Prometheus/Pushgateway
  solver_whatif.py              offline solver: predictions, leave-one-out, target to node count
  restore_history.py            recreate history CRs on a new cluster from results/*/history.yaml
  analysis/analyze.py           thesis tables (CSV + markdown) and figures (PNG + PDF) from results/
  prometheus_snapshot.sh        TSDB snapshot from the cluster
  venv/                         local Python env (use script/venv/bin/python)
example/
  infra/hyperstack/             Terraform: the cluster only (outputs kubeconfig)
  infra/demo/nfs-hyperstack.yaml  NFS server and its StorageClass
  netprobe/iperf3.yaml          pod-to-pod bandwidth probe (make netprobe)
  local-grafana/                docker-compose stack for viewing results offline
results/<RUN>/                  archived raw output per run (make hs-archive-results)
```

## 5. How it works (the parts you need to reason about)

- **Phases:** Pending, Provisioning, Ready, Running, Collecting, Succeeded (or Failed). Finalizers guarantee the
  node group is deleted; deletion in any phase waits for the cloud to confirm (`status.teardownOperationID`,
  `status.nodeCleanupStartedAt`). A provisioning failure, including the 30-minute timeout and a GPU-less node,
  deletes the pool at once. Since 2026-12-08 (uncommitted, not yet built or deployed) a failure after the pool
  exists does too: Ready and Running failures, a failed PyTorchJob included, go through `failAndTearDown`;
  `reconcileFailed` retries a refused delete call and waits for the cloud (`status.poolTeardown`
  Pending/Deleting/Done); a backend job not Running 30 min after submission fails the run
  (`--job-start-timeout`); a delete refused in Collecting is retried in Succeeded. In every archived run a
  Failed job kept its pool until the CR was deleted. Still unbounded: a job that runs but never finishes.
- **Time attribution** (matters for every number): `provisioning` = pool request until nodes are Ready **and**
  advertise `nvidia.com/gpu`. `training` = PyTorchJob `Running` condition until completion. Kubeflow v1.7.0 sets
  `Running` when the **master** pod runs (workers not checked, gang scheduling off), so the master's scheduling and
  image pull are in neither, but on multi-node jobs the **workers' start-up is inside `training`**: torchrun on the
  master waits in rendezvous until all workers have joined. Measured from the archives (DCGM `FB_USED` per pod,
  15 s resolution, checked 2026-12-08): GPU memory first appears 30-60 s after `Running` on 1-node runs and
  90-120 s on multi-node runs (e2-n2 225 s, cache build), so roughly 45-60 s of worker start-up per multi-node run
  is counted as training, about flat in n. Inner-loop quantities (inner-loop α, C, D, AllReduce, the communication
  model's fit) are unaffected; wall-clock throughput, wall-clock α and the `serial(n)` term include it. Pod start
  times were not archived, so this cannot be recomputed exactly. Decision (user, 2026-12-08): keep the clock, state
  the limitation.
- **History key:** config hash of model, dataset, split, batch size, gradient accumulation, epochs, validation
  split, machine type and (operator ≥ v3.6.0) `--grad_comm_dtype` when it is not fp32. Not the rest of the
  command, env or node count. Objective CRs only see history with the same hash, so they repeat those fields
  exactly.
- **Solver:** α by closed form for two node counts, golden-section search for three or more (data-driven bracket,
  not capped at 1). `spec.objective.scalingModel` = `auto` (default) | `amdahl` | `communication`; `auto` uses the
  communication-aware model once history carries per-step fields. The network (L, B) is fitted on every
  multi-node entry of the same machine type, across config hashes. Node-count searches are linear scans over
  2..maxNodes; the solver never picks 1. `targetTime` is compared with predicted **training** time.
- **Instrumentation:** a DDP comm hook times AllReduce with CUDA events as the union of in-flight intervals (an
  upper bound), checked against a blocking probe at train start (`allreduce_timing_check`). Ring wire bytes are
  derived as `2(n−1)/n × reduced`; `hook_coverage` must be 1.0. Data-load time wraps `trainer.get_batch_samples`.
  NFS bytes: `/proc/<pid>/io` (page-cache dependent) and, from image v2.8.0, `/proc/self/mountstats`
  (`nfs_server_read_bytes`, the bytes that crossed the network). Output: `transfer_profile.json`.
- **Workload:** full fine-tuning, because LoRA moves only 369 kB of gradients per step against 1.6 GB. Micro-batch
  16 × accumulation 16 (256 samples per node per optimizer step), 35,840 samples per run at every node count;
  reasons in `EXPERIMENTS.md` §1b.
- **Bottleneck classifier:** compute-bound if compute fraction ≥ 0.6, else communication- or data-bound by the
  larger of the two other fractions. `bottleneckMargin` < 0.05 is flagged borderline.

## 6. Results so far (E1 complete; figures from `make analyze`)

### 6.1 Where the time goes (E1, synthetic data, fp32)

| Nodes | Training loop | Speedup | Efficiency | AllReduce share |
|---|---|---|---|---|
| 1 | 7 min 15 s | 1.00 | 1.00 | 0 % |
| 2 | 7 min 17 s | 0.99 | 0.50 | 52 % |
| 5 | 4 min 05 s | 1.77 | 0.35 | 64 % |
| 7 | 3 min 18 s | 2.20 | 0.31 | 68 % |
| 10 | 2 min 55 s | 2.49 | 0.25 | 75 % |

Ten nodes are 2.5× faster than one at about 11× the cost. Data loading stays at 1-2 % of a step, also from NFS
(E2). Figures: `fig_time_breakdown`, `fig_scaling`.

### 6.2 The single-α model has the wrong shape

Inner-loop α is not constant (1.01, 0.46, 0.37, 0.34 at 2, 5, 7, 10 nodes) while the AllReduce share rises. A ring
AllReduce costs a fixed latency per hop plus a gradient-volume term almost independent of n, so efficiency drops
sharply at the first added node and then flattens. The communication-aware model:

> step time = compute + data load + 2(n−1)·L + 2(n−1)/n · S / B

Fitted on E1: L ≈ 250-290 ms per ring hop and step, B ≈ 700-800 MB/s (about 6.4 Gbit/s, inside the iperf3 range).
A bandwidth-only fit has the wrong shape (`fig_scaling_models`). Measured efficiency equals
compute ÷ (compute + AllReduce) within 0.02 at every n; that shows consistency, not prediction.

Leave-one-node-count-out on E1, wall clock (`solver_whatif.py --loo`):

| Left out | 1 | 2 | 5 | 7 | 10 | **Mean** |
|---|---|---|---|---|---|---|
| Amdahl error | 123 % | 28 % | 8 % | 6 % | 17 % | **36.2 %** |
| Communication-aware error | 13.0 % | 10.0 % | 1.5 % | 1.4 % | 15.4 % | **8.3 %** |

Worst points: n=10 (the bandwidth drop there is not predictable from 2-7 nodes) and n=1 (no 1-node serial time in
that fit). `e2-n2` predicted from `e2-n1` plus the E1 network fit: inner loop 11.9 % off, AllReduce 22 % low.

### 6.3 bf16 gradient exchange (RQ3, first point)

`e3-n2`: 1.26× faster inner loop than `e1-n2`, AllReduce share 0.52 → 0.38, eval loss unchanged. Predicted from the
fp32 runs with the gradient size halved and no refit: wall clock within 2.8 % (Amdahl: 14.6 %). `e4-n2`: 1.32×
over `e2-n2`. The prediction for E3 at 5, 7, 10 nodes is recorded in `EXPERIMENTS.md` §1 (gain stays near 1.2×).

### 6.4 Measurement validation

| Check | Result |
|---|---|
| hook sees every gradient byte | `hook_coverage` 1.0 on all multi-node runs |
| hook vs blocking probe inside each run | ratio 0.86-1.41 (accepted 0.5-2) |
| hook vs step-time difference between node counts | within about 4 % |
| data-load timer vs injected delay (local) | recovered within 2.5 %; run then labelled data-bound |

## 7. State of the work (2026-11-29)

**Committed (HEAD `116cac2`):** operator with solver, history, classifier, 18 Prometheus metrics, both cloud
providers, Hyperstack lifecycle fixes; instrumented training script; Makefile targets; dashboard JSON; offline
replay; the E1 archives.

**Uncommitted (local only):**
- Operator v3.6.0 (`make test` passes; `make lint` shows only the 6 pre-existing findings): `--grad_comm_dtype` in
  the config hash (fp32 hashes unchanged, locked by a test); communication-aware solver (`solver_comm.go`, locked
  against the Python prototype on the E1 archives); GPU-missing fail-fast (`--gpu-missing-grace`, default 10m,
  `GPUMissing` event); provisioning failure deletes the pool; `bottleneckMargin`.
- Training script for image v2.8.0: `--dataload_delay_ms`, `--tokenize_on_the_fly`, `measured_samples` (was
  `total_samples`), NFS mountstats counters.
- `restore_history.py` backfills per-step fields; `solver_whatif.py` (`--loo`, `--predict RUN`) and `analyze.py`
  carry the communication-aware model and re-key the pre-v3.6.0 E3/E4 archives.
- Samples: E2 on image v2.8.0, E3 at 5, 7, 10 nodes, `dbc-n1`, `obj-e1-smoke` (2026-11-29). Archives `e2-n1`, `e2-n1-warmup`, `e2-n2`, `e3-n2`,
  `e4-n2`.
- Untriaged: `old-results/`, `distributedtraining-llm-gpu-*/`, `script/nccl-probe/`, `script/nccl_*`,
  `warmup-info.log`. `test.py` must not be committed.

**Images:** operator `v3.7.0` was built from the uncommitted tree on HEAD `dab6e89` and pushed on 2026-12-08 (digest `sha256:a7a4c546e1198235de9705b65199868e774e9813c26864c9ca21bc70ef42335e`): teardown on failure, `--job-start-timeout`, `scalingModel: bytes`, spec immutability, PET rank variables. Not deployed yet; the CRD must be re-applied with it. `v3.6.0` is untouched (the archived runs up to 2026-12-02 used it). `v3.7.1` (pushed 2026-12-18, digest `sha256:3410980a7be5d16a39553e998ee6750f54d3adfbc62c053a9703d075f6ec974e`) is `v3.7.0` plus the history fix: `ActualCostUSD` is read from the results of the run, not from `job.Status.Results`. `config/manager/kustomization.yaml` now pins operator `v3.7.1` and the E2/E3/`dbc-n1` CRs use training
image `v2.8.0`. Confirm both tags exist on Docker Hub before the next run (the author builds and pushes).

**Cluster:** destroyed 2026-11-27; the overlay now carries cluster ID 2102. A new cluster needs a warm-up per
dataset, because a rebuild deletes the NFS cache (finding 9).

**Data collected** (`results/`, `n3-A100x1-spot`, micro-batch 16 × 16, 35,840 samples):

| Series | Runs | Status |
|---|---|---|
| E1 synthetic, fp32 | 1, 2, 5, 7, 10 | complete; every timer check `ok`, `hook_coverage` 1.0 |
| E2 WikiText (NFS), fp32 | 1, 2 (+ warm-up) | `e2-n2` ran on a cold cache: inner loop and profile valid, wall clock +135 s |
| E3 synthetic, bf16 | 2 | see 6.3 |
| E4 WikiText, bf16 | 2 | series dropped; kept as one confirmation |

The LoRA runs (L40) remain valid for throughput, wall-clock α and cost.

**Not done:** E2 at 5, 7, 10; the three objective runs; `e2-n2-rep`; `dbc-n1`; E3 at 5, 7, 10; the §1c additions
(`obj-e1-smoke`, `e1-n1-rep`, `e1-n10-rep`, `man-e2-n2`). Nothing of operator v3.6.0 has run on a cluster yet. No thesis text beyond this plan.

## 8. Findings to write up (thesis material)

1. **Where the clock starts** (§3.6, §5.5). The same two LoRA runs gave α = 0.98 with training counted from job
   creation (399 s, 395 s) and about 0.27 from the Running condition (inner loops 173 s, 109 s).
2. **Naive configuration is degenerate** (§6.4). With accumulation 1, one 1.6 GB AllReduce per 4-sample micro-batch
   made 4 nodes 45× slower per step than 1 (5.9 s vs 0.13 s, η ≈ 0.02, α ≈ 14). It also exposed the solver's α cap
   at 1 (removed in v3.5.0).
3. **Timer validation** (§4, §7.2). Before v2.5.0 the comm hook timestamped its future's callback with the wall
   clock; on NCCL that fires at kernel enqueue, so the first 2-node run reported 0.33 s of AllReduce and 370 GB/s on
   a 0.4 GB/s link. Fixed with CUDA events plus the blocking probe. Before v2.6.0 the compute fraction contained
   the AllReduce (fractions summed to 1.42, run classified compute-bound). `analyze.py` rejects or corrects such
   profiles and `make runlog` marks them. Lesson: check every timer against an independent physical bound.
4. **Hyperstack lifecycle quirks** (§3.4, §5.6): Node objects of deleted groups stay as NotReady and a reused pool
   name re-registers onto them; the last node of a group cannot be deleted; no NFS client on nodes
   (`csi-driver-nfs`); the GPU device plugin lags node Ready by ~2 min; containerd cancels pulls stalled on a huge
   layer; result collection raced node-group deletion; deleting a CR during Provisioning leaked the group; host
   `node_exporter` holds port 9100.
5. **Sanity values:** synthetic eval loss 10.8-10.9 (perplexity ~50,000); WikiText eval loss 2.64-2.74 (perplexity
   13.97-15.41, rising with n; archived E2 runs, test split, 562 blocks); warm-cache E2 NFS reads ~19 MB.
6. **Micro-batch sets the comm share.** Moving from micro-batch 4 to 16 speeds compute per step while the 1.6 GB
   exchange is unchanged, so the AllReduce share rises (2-node speedup 1.03-1.14× at batch 4, 0.99× at batch 16).
   The 1-node baseline has no repeat; quote with care.
7. **The single-α model has the wrong shape; the communication-aware model predicts** (section 6.2).
8. **Spot nodes without a GPU.** Three times (`dj-e2-n2` node 0, `dj-e2-n5` nodes 5 and 11) an `n3-A100x1-spot`
   node came up Ready with no NVIDIA device (no NFD `pci-10de` label). Root cause unknown; Hyperstack support not
   yet asked. The operator now fails fast (v3.6.0).
9. **A rebuild empties the data cache; the NFS counter shows it.** `e2-n2` built the WikiText cache inside its
   own window (GPUs busy 225-255 s after Running, other 2-node runs 90-120 s). Cache-building runs read ~0.8 MB
   from NFS (data still in page cache), warm runs ~19 MB: `read_bytes` signals cache state, not data volume.
10. **Data loading was not a bottleneck, and why** (local, 2026-11-27). An injected per-micro-batch delay is
    recovered within 2.5 % and flips the class to data-bound once it exceeds compute; with two DataLoader workers
    the same delay vanishes (the profile measures *exposed* load time). On-the-fly tokenising costs 1-2 % of a step.
    A delay on **one** rank (2026-12-08, `--dataload_delay_rank`) also shows in rank 0's profile as data-load
    time, not AllReduce: transformers 4.57's `get_batch_samples` (the timed call) gathers the token count across
    ranks after fetching the step's batches, so rank 0 waits there for the slowest loader (LOCAL_TESTING.md 2f).
11. **Network and NCCL** (2-node runs, 2026-11-21; §5.1, §7.2). NCCL 2.20.5 uses `NET/Socket` on `eth0` (no
    InfiniBand), two channels. DDP buckets: nothing sets `bucket_cap_mb` (torch 2.4.1 default cap 25 MiB), but a
    bucket closes only after it passes the cap. Measured locally on 2026-12-08: Pythia-410M has 38 buckets,
    36 of 32.0-32.05 MiB (two 16 MiB MLP weights each) and two of ~196.5 MiB (input and output embeddings), sum
    1546.23 MiB = the gradient. Method: one-rank DDP with the Trainer's settings (`find_unused_parameters=False`),
    torch 2.4.1, final layout after the rebuild. It was cross-checked on Pythia-160M against a two-rank
    `finetune.py` run (same 14 buckets). Inferred, not measured on the cluster: the layout depends on parameter
    sizes and gradient order, not on the GPU, so the A100 runs used the same buckets. `finetune.py` now writes
    them as `allreduce_bucket_bytes` (needs an image rebuild).
    - iperf3 link: 6-8 Gbit/s on CPU workers, 5.6-6.3 Gbit/s on the GPU group, varies by run; two TCP streams
      carry as much as four.
    - NCCL at 32 MiB (= the real bucket size): 495-570 MB/s (about 4.4 Gbit/s, 55-60 % of the link); 620-646 MB/s at 1.5 GB; training
      `e1-n2` 599 MB/s.
    - Tuner choice at bucket size: Ring, Simple (fp32 and bf16 buckets); tiny messages Ring, LL. Kernel names say
      `RING_LL` regardless, so read the protocol from the TUNING log
      (`<bytes> Bytes -> Algo <0 Tree|1 Ring> proto <0 LL|1 LL128|2 Simple>`; enum order read from output, not
      checked against the headers).
    - Ruled out as the cause of the gap: per-stream limits, protocol. Open; the hypothesis from section 6.2 is
      per-hop latency, not bandwidth. Not measured: the algorithm choice at 5-10 nodes. Probe repeats vary ~10 %.
12. **bf16 exchange rounding is small and grows slowly with n** (local, 2026-12-08,
    `script/analysis/bf16_allreduce_error.py`). Real Pythia-410M gradients (WikiText-103 test, 16 blocks per
    simulated rank), AllReduce replayed with bf16 rounding after every addition as NCCL 2.20.5 does. Relative L2
    error of the averaged gradient: 2.3e-3 at n=2 to 3.4e-3 at n=10 in ring order (2.8e-3 in pairwise order),
    against 1.7e-3 for rounding the exact result to bf16 once; fp32 < 1e-7. The thesis hook (divide, then cast)
    and torch's `bf16_compress_hook` (cast, then divide) differ by < 0.2e-3. One rank's gradient differs from the
    mean by 64-95 %, so the rounding is two orders of magnitude below sampling noise. Not measured: the effect on
    training (only E4 at n=2 has a meaningful eval loss), and NCCL's real summation order at n > 2.
13. **Overlap is small, and the profile already separates it** (E1 profiles). Compute is the step window minus
    the time AllReduce is in flight, so overlapped time counts as AllReduce. Exclusive compute per step is 3.054 s
    at n=1 and 2.93-3.00 s at n >= 2: overlap hides 0.05-0.12 s per step, about one micro-batch's backward, against
    3.2-9.3 s of AllReduce. With accumulation 16, DDP overlaps only the last micro-batch, so the additive model
    (C + D + AllReduce) loses at most ~4 % of AllReduce time at n=2 and ~1 % at n=10 by ignoring it.
    - Superseded: the earlier ~3 Gbit/s link estimate inferred from step times.

## 9. Thesis chapter plan (~80 pages)

Section numbers are the ones `EXPERIMENTS.md` refers to.

1. **Introduction** (~8). Motivation, problem (right-sizing; opaque scaling penalty), contributions: the
   operator, the `cloud.Provider` abstraction (GKE + Hyperstack, evaluated on Hyperstack), the history-driven
   solver, per-run transfer measurement with bottleneck classification, the communication-aware model.
2. **Background and related work** (~15-18; 35-50 references, candidates in `docs/THESIS_STANDARD.md` §4). Kubernetes operators; DDP, ring AllReduce and its alpha-beta cost model;
   Amdahl vs Gustafson; data movement (network, NFS); related work: Kubeflow, Volcano, Optimus, Pollux. Gap: no
   operator combines history-driven provisioning with in-lifecycle transfer measurement and attribution.
3. **The operator** (~20). 3.2 CRDs, config hash, retention; 3.3 state machine; 3.4 provider abstraction and
   Hyperstack (finding 4); 3.5 solver (both models); 3.6 history and time attribution (finding 1); 3.7 PVC and
   result collection; 3.8 backends; 3.9 implementation (Go 1.25.3, controller-runtime 0.23.1, k8s 0.35.0).
4. **Transfer instrumentation** (~12). Comm hook, byte convention, step timing, data-load timing, NFS counters,
   `transfer_profile.json`; collector, history fields, metrics, classifier; validation (finding 3, 6.4, finding 10).
5. **Operator evaluation** (~10). 5.1 setup and metric definitions (finding 11; every reported quantity defined once); 5.2 solver accuracy: live objective runs and
   leave-one-out, two-point vs five-point fit; 5.3 topology selection; 5.4 cost vs naive (`e2-n10`); 5.5 lifecycle
   overhead, against the manual Hyperstack workflow (`man-e2-n2`); 5.6 provider and Hyperstack findings (4, 8); 5.7 threats to validity.
6. **Transfer analysis** (~10). 6.3 scaling (E1, E2); 6.4 AllReduce overhead and bytes (finding 2); 6.5 data
   loading (E2 vs E1, finding 9, 10); 6.6 α vs AllReduce share and the three-model comparison, Amdahl vs bandwidth-only vs latency + bandwidth, with
   parameter counts stated (6.2); 6.7 bottleneck
   table; 6.8 bf16 intervention (E3, RQ3).
7. **Conclusion and future work** (~5). Limitations: five node counts, one run per configuration plus the repeats of `EXPERIMENTS.md` §1c;
   one provider, region and GPU; no InfiniBand; bandwidth drop at 10 nodes; small data-load share; AllReduce time is
   an upper bound.

Front and back matter (faculty format, `docs/THESIS_STANDARD.md` §5): English abstract and German Kurzfassung; lists of
tables, figures and listings; acronyms. Appendices: A source-code link to a tagged commit; B example CRs,
`transfer_profile.json` schema, raw results of every run; C documentation of AI tool usage (mandatory in the reference).

## 10. Working agreements

- **Do not touch a live cluster** unless the author says so; when investigating, only read.
- **The author builds and pushes images.** Do not push to Docker Hub or any remote.
- **Do not commit** unless asked. The author chooses commit names.
- **A question is a question.** Answer "why"/"how" without editing files.
- GPU runs cost money. `make hs-reset-cr`, `hs-rebuild` and `hs-apply-config` start the paid sample CR; use
  `make hs-deploy` or `make hs-build-deploy` to redeploy only the controller.
- Use absolute paths in commands. Use `script/venv/bin/python`; transformers and datasets stay below 5 for torch
  2.4.1; multi-rank local tests use gloo on the single GPU.

## 11. Next steps, in order

The live checklist is `docs/NEXT_STEPS.md`; this section is the summary.

**2026-12-26:** the next cluster work is campaign 2 (`docs/NEXT_STEPS.md`, `EXPERIMENTS.md` §1d). `docs/NEXT_STEPS.md`
now holds only those runs; its earlier analysis and writing checklists are in git history. Items 2 to 4 below
describe the plan before that change.

1. Central claim: settled as in section 2 (2026-12-08); decide the open points there.
2. Choose the objective runs' model. Recommendation: `scalingModel: auto` (the live test of 6.2), with Amdahl
   reported from the offline leave-one-out; set `amdahl` on `obj-e2-2pt` only if the two-point Amdahl prediction
   must be shown live.
3. Prepare the §1c additions: the `obj-e1-smoke` CR is in the sample file (`targetTime: 10m`, checked offline: both
   models pick 2 nodes). Confirmed 2026-11-29 on simulated archives: `analyze.py` averages the 1-node runs as the
   baseline and fills the variance table for any series and n with two runs; `make runlog` marks `*-rep` runs as
   `repeat`; `restore_history.py` accepts the `e1-n*-b16` names and backfills the per-step fields (dry run).
4. Confirm operator v3.6.0 and training v2.8.0 are pushed; new cluster; then `EXPERIMENTS.md` §1 "Resuming on a
   new cluster", which now starts with `obj-e1-smoke` before any E2 run. Ask Hyperstack support about spot VMs
   without a GPU.
5. Writing: chapters 3 and 4 can start now; chapter 2 needs the reference list of `docs/THESIS_STANDARD.md` §4
   verified first; chapters 5 and 6 after the remaining runs. Within-run step-time spread is **not** in the archives:
   `trainer_state.json` logs loss only and `transfer_profile.json` holds averages. `finetune.py` keeps the per-step list
   (`compute_times`) but writes only its sum. **Decided 2026-11-29: no image change.** Spread and error bars come from
   the repeats only (`e1-n1-rep`, `e1-n10-rep`, `e2-n2-rep`, the 2-node runs of `obj-e1-smoke` and `man-e2-n2`).

## 12. Environment

Go 1.25.3, controller-runtime 0.23.1, k8s 0.35.0. Local GPU: one NVIDIA card, `script/venv` (torch 2.4.1+cu121).
Hyperstack node labels: `hyperstack.cloud/node-group-name` (pool), `hyperstack.cloud/cluster-id`,
`hyperstack.cloud/node-group-id`; node-group names ≤ 20 characters. API key only in the environment
(`HYPERSTACK_API_KEY`), never in files. Kubeconfig: `example/infra/hyperstack/kubeconfig.yaml` (gitignored).
