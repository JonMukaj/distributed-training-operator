# The two scaling models: Amdahl vs communication-aware

Written 2026-11-29 for explaining the solver to others (advisor, examiners, readers of chapter 3.5 and 6.6).
Both models answer the same question: *given the runs the operator has already recorded for this job, how long
will training take at a node count it has never run?* They differ in what they assume causes the slowdown when
nodes are added. The data that decides between them is in `docs/PROJECT.md` 6.2; this file explains the models.

## 1. One-paragraph version

Amdahl fits a single penalty α to past throughput and assumes efficiency decays at a constant rate per added
node. The communication-aware model instead rebuilds the step from its measured parts, compute and data loading,
plus the textbook cost of a ring AllReduce: a latency paid once per ring hop and the gradient bytes divided by the
bandwidth. The latency term grows linearly with the node count while the bandwidth term is almost flat, so
efficiency drops sharply at the first added node and then flattens. A single α cannot express that shape. On the
E1 series the held-out prediction error falls from 36 % to 8 % when the communication-aware model is used.

## 2. Amdahl: one fitted penalty

```
η(n)  = 1 / (1 + α (n − 1))             parallel efficiency, η(1) = 1
P(n)  = p · n · η(n)                     throughput at n nodes; p = per-node throughput at the smallest measured n
T(n)  = W / P(n)                         predicted training (wall-clock) time for the fixed work W
```

- **Inputs:** per history entry only `nodes`, `throughput`, `totalWork`, `trainingSeconds`. Any run, any image.
- **Fit:** α = 0 with one node count; closed form with two; golden-section search minimising squared throughput
  residuals with three or more (`estimateAlpha`, `goldenSectionSearch` in `solver.go`). α is not capped (v3.5.0).
- **Meaning of α:** the Karp-Flatt experimentally determined serial fraction. α = 0 is linear scaling, α = 1 means
  n nodes are no faster than one.
- **Assumption:** the overhead per added node is the same for every added node. It has no notion of *why* a run
  is slow, so a 2-node penalty and a 10-node penalty must be explained by one number.

**What goes wrong on E1.** The inner-loop α recomputed per node count is 1.01, 0.46, 0.37, 0.34 at 2, 5, 7 and 10
nodes. It is not a constant. A single α either overshoots the small counts or undershoots the large ones. In the
leave-one-node-count-out test the fitted α ranges from 0.18 to 0.68 depending on which point is hidden, and the
prediction for a hidden n = 1 is 123 % off.

## 3. Communication-aware: measured parts plus a ring AllReduce cost

```
step(n)  = C + D + 2(n − 1) · L + 2(n − 1)/n · S · f / B
T(n)     = steps(n) · step(n) + serial(n)
```

| Symbol | Meaning | Where it comes from |
|---|---|---|
| C | compute time per optimizer step | mean of `stepComputeSeconds` over the series |
| D | exposed data-load time per step | mean of `stepDataloadSeconds` over the series |
| L | latency per ring hop (per step) | fitted |
| B | effective AllReduce bandwidth | fitted |
| S | gradient bytes handed to AllReduce per step (Pythia-410M: 1.62 GB) | `gradSizeBytes` |
| f | wire factor: 1 for fp32 gradients, 0.5 for bf16 | `gradCommDtype` of the job being solved (`wireFactor`) |
| steps(n) | optimizer steps = W / (samples per node per step × n) | `samplesPerNodeStep`, `totalWork` |
| serial(n) | model load, eval, save: training wall clock minus inner loop | history, averaged separately for 1-node and multi-node runs |

- **The two AllReduce terms** are the standard α-β cost model of a ring AllReduce over n ranks: each of the
  2(n − 1) hops costs a fixed latency, and each rank moves 2(n − 1)/n of the buffer in total.
- **Fit:** L and B by least squares on `AllReduce per step = 2(n−1)·L + 2(n−1)/n·S·f/B` over every multi-node
  history entry **of the same machine type, across config hashes** (`fitNetwork`, `estimateCommModel` in
  `solver_comm.go`). The interconnect is a property of the cluster, not of the workload, so a WikiText run and
  a synthetic run both inform the network fit. With one distinct node count only, or a non-physical solution
  (L < 0 or B ≤ 0), the fit is bandwidth-only through the origin.
- **Inputs:** every history entry of the series needs the per-step fields (`innerSeconds`, `stepComputeSeconds`,
  `stepDataloadSeconds`, `stepAllReduceSeconds`, `samplesPerNodeStep`, `gradCommDtype`; operator ≥ v3.6.0 writes
  them, `restore_history.py` backfills them from the archives). Without them the solver falls back to Amdahl and
  says why in the `ScalingModel` event (`selectScalingModel` in `solver.go`).
- **Fitted on E1:** L ≈ 250-290 ms per hop and step, B ≈ 700-800 MB/s, about 6.4 Gbit/s. Both are physically
  plausible: iperf3 measured 5.6-8 Gbit/s between nodes, and NCCL reached 500-650 MB/s in isolated probes.

## 4. The shape, in numbers

Illustrative, with the E1 fit recorded in `EXPERIMENTS.md` §1 (L = 0.29 s, B = 802 MB/s), S = 1.62 GB, fp32, and
compute C ≈ 3.1 s per step from the 1-node run. Values rounded; the measured column is AllReduce share × step time.

| n | hops 2(n−1) | latency term 2(n−1)·L | bandwidth term 2(n−1)/n·S/B | AllReduce per step, model | measured |
|---|---|---|---|---|---|
| 2 | 2 | 0.6 s | 2.0 s | 2.6 s | ≈ 3.2 s |
| 5 | 8 | 2.3 s | 3.2 s | 5.5 s | ≈ 5.6 s |
| 7 | 12 | 3.5 s | 3.5 s | 7.0 s | ≈ 6.7 s |
| 10 | 18 | 5.2 s | 3.6 s | 8.9 s | ≈ 9.4 s |

The bandwidth term rises from 2.0 s to 3.6 s between 2 and 10 nodes and is saturating, because 2(n − 1)/n tends
to 2. The latency term rises from 0.6 s to 5.2 s and keeps growing. So at 2 nodes the exchange is dominated by
moving bytes, and at 10 nodes by waiting on hops. Amdahl sees only the total and has to describe this with one
decay rate.

This is also why **bf16 gradients** are a sharp test: halving S halves only the bandwidth term, so the model
predicts a speedup of about 1.2× at every node count instead of a gain that grows with n. The measured `e3-n2`
gave 1.26× against a predicted 1.22×; the E3 runs at 5, 7, 10 nodes decide the rest. Amdahl has no byte count
anywhere in it and cannot predict the effect of bf16 at all without new runs.

## 5. Side by side

| | Amdahl | Communication-aware |
|---|---|---|
| Free parameters fitted | 1 (α) | 2 (L, B); C, D, S and serial time are measured, not fitted |
| Inputs per history entry | nodes, throughput, work, training seconds | the same plus per-step compute, data load, AllReduce time, gradient bytes, dtype |
| Assumed cause of slowdown | a constant fraction of unparallelisable work | per-hop latency and gradient volume over a finite link |
| Shape of efficiency vs n | smooth, one decay rate | steep first drop, then flattening |
| Can predict a dtype change | no | yes, through f |
| Can predict a different model size | no | yes, through S, if compute is re-measured |
| Transfers across workloads | no (α is per config hash) | the network fit (L, B) does; compute does not |
| Held-out error on E1 (wall clock, mean of 5) | 36.2 % | 8.3 % |
| Failure modes | α poisoned by a cold-cache or mis-attributed run | per-step fields missing; bandwidth drop at 10 nodes not predictable from 2-7 |
| Where | `solver.go` (`estimateModel`, `estimateAlpha`, `predT`) | `solver_comm.go` (`estimateCommModel`, `fitNetwork`, `commParams.predict`); Python twin `CommModel` in `script/solver_whatif.py` |

## 6. Anticipated objections and the answer to each

- **"The second model has more parameters, of course it fits better."** It has one more fitted parameter. The
  gain is in the shape, not the count: a bandwidth-only fit, which has the same number of fitted parameters as
  Amdahl plus the measured compute, has the wrong shape too (`fig_scaling_models`). And the model is derived from
  the ring algorithm rather than chosen for fit. Always show the three models together.
- **"Measured efficiency equals compute ÷ (compute + AllReduce), so the model is circular."** That identity holds
  within 0.02 on every E1 run and shows the instrumentation is consistent, not that the model predicts. The
  evidence for prediction is the held-out test and the E3 series, whose prediction was written down before the
  runs.
- **"AllReduce time is an upper bound; DDP overlaps it with backward."** True: the hook measures time with at least
  one AllReduce in flight. The cross-check is that AllReduce per step agrees with the step-time difference between
  node counts within about 4 %, so little of it is hidden under compute on this workload.
- **"Why not just always use the communication model?"** It needs per-step measurements the training script
  must produce. `auto` exists so a job whose history predates the instrumentation still gets an answer.

## 7. Pointers

- Operator: `operator/internal/controller/solver.go` (Amdahl, model selection, node-count search),
  `operator/internal/controller/solver_comm.go` (communication model), tests `solver_alpha_test.go`,
  `solver_comm_test.go` (locked against the Python prototype on the E1 archives).
- Offline twin and figures: `script/solver_whatif.py` (`--loo`, `--predict RUN`), `script/analysis/analyze.py`
  (`fig_scaling_models`, tables `model_loo`, `model_transfer`).
- Results: `docs/PROJECT.md` 6.2 and 6.3; `analysis_out/tables.md`.
- Background to cite: Hockney 1994 (α-β model); Thakur, Rabenseifner & Gropp 2005; Patarasuk & Yuan 2009 (ring
  AllReduce); Karp & Flatt 1990 (α as the experimental serial fraction). Verify before citing.
