# The solver's scaling models

> **Status 2026-12-30.** The ten-node runs named below as the test of the `bytes` model could not be made. The
> test was campaign 2 instead (`EXPERIMENTS.md` §1d, "Outcome"): with parameters frozen on campaign 1, `bytes`
> was not confirmed (inner loop 7.5 % mean error against a 6 % limit, too short from three nodes on) and no form
> of the exchange term was preferred. Sections 4 to 6 below still describe the state of 2026-12-08.

Rewritten 2026-12-08. For anyone who needs to understand how the solver predicts training time: readers of
thesis sections 3.5 and 6.6, examiners, and later work on the project. It explains the three models the operator
implements, what the measurements say about each, and how to answer the objections they attract. All numbers
are from the archived runs as of 2026-12-08 (`analysis_out/tables.md`); the ten-node runs that test the newest
model are still pending, and section 6 says what they will decide.

## 1. In one paragraph

All three models answer the same question: *given the runs already recorded for this job, how long will
training take at a node count it has never run?* The **Amdahl** model fits one penalty to past throughput. The
**communication** model rebuilds the training step from its measured parts and adds the textbook cost of a ring
AllReduce, with a fixed cost per hop. The **bytes** model does the same but makes the exchange cost
proportional to the bytes sent, with a cost per byte that grows with the node count. The measurements show
three things. Scaling loss on this workload is a step at the second node, not a gradual decay, so any model
anchored at a one-node run fails. The fixed cost per hop is wrong: a prediction made with it in advance was
contradicted. And the bytes model fits best so far, but it was chosen after the data were seen and its
advantage rests on one ten-node run.

## 2. What every model predicts

Training time on the wall clock, from the PyTorchJob's `Running` condition to its completion, for a fixed
amount of work W (35,840 samples in the thesis runs). That is what `spec.objective.targetTime` is compared
with. The solver then takes the smallest node count in `2..maxNodes` whose predicted time meets the target.

## 3. Amdahl: one fitted penalty

```
η(n) = 1 / (1 + α (n − 1))          parallel efficiency
P(n) = p · n · η(n)                  throughput; p = per-node throughput at the smallest measured n
T(n) = W / P(n)
```

- **Inputs per history entry:** `nodes`, `throughput`, `totalWork`. Any job, no instrumentation.
- **Fit:** α = 0 with one node count; closed form with two; golden-section search on squared throughput
  residuals with three or more. α is the Karp-Flatt experimentally determined serial fraction.
- **Where:** `estimateModel`, `estimateAlpha` in `operator/internal/controller/solver.go`.

**What the data say.** Computed against the one-node run, α in the training loop is 1.0 at two nodes and
falls to 0.45, 0.36 and 0.33 at five, seven and ten (E1). It is not constant, so one α fitted through the
one-node run misses the multi-node runs by 15-25 %. But fitted on **multi-node runs only**, anchored at two
nodes, α is 0.12-0.14 and predicts each held-out E1 node count within 5 % (1.7 % mean on the wall clock). So
the model's form is not wrong beyond two nodes; what it cannot follow is the step from one node to two, where
the gradient exchange switches on and two nodes are no faster than one.

**Known defect of the implementation.** The operator takes the smallest measured node count as fully
efficient. With a one-node run in the history that is right. Without one it is biased: on data that follow the
model exactly with α = 0.5 at two and four nodes it returns α = 0.22. The "multi-node fit" used in the thesis
comparison corrects for this; the operator does not.

## 4. The two models built from the measured step

Both use the same frame and differ only in the exchange term:

```
step(n) = C + D + AR(n)
T(n)    = W / (m · n) · step(n) + serial(n)
```

| Symbol | Meaning | Source |
|---|---|---|
| C | compute time per optimizer step | mean of `stepComputeSeconds` over the job's history (about 3.0 s) |
| D | exposed data-load time per step | mean of `stepDataloadSeconds` (about 0.06 s) |
| m | samples one node contributes to a step | `samplesPerNodeStep` (256) |
| serial(n) | training time minus training loop: worker start-up, model load, eval, save | history, averaged separately for one-node and multi-node runs |
| S | gradient bytes per step | `gradSizeBytes` (1.62 GB for Pythia-410M) |
| f | wire factor: 1 for fp32, 0.5 for bf16 | `gradCommDtype` of the job being solved |

C, D and serial come from the job's own config hash. The exchange term is fitted on **every multi-node entry
of the same machine type, across config hashes**, so a new job inherits it from earlier jobs. Both models need
history written by an instrumented training script; without it the solver falls back to Amdahl and says why in
the `ScalingModel` event.

### 4.1 `communication`: ring AllReduce with a cost per hop

```
AR(n) = 2(n − 1) · L + 2(n − 1)/n · S·f / B        (n ≥ 2; 0 at n = 1)
```

Two fitted parameters: L, a cost per ring hop and step, and B, an effective bandwidth. Least squares in closed
form; if the solution is not physical or there is one multi-node count, L = 0 and only B is fitted.
Where: `fitNetwork` in `solver_comm.go`.

**What the data say.** Fitted on all 13 multi-node runs: L = 142 ms, B = 546 MB/s (on E1 alone: 260 ms,
712 MB/s). L was never a network latency; that is 0.5-1 ms in public clouds. Its defining property is that it
does not shrink when the bytes shrink, and that is what failed:

- Prediction recorded before the bf16 runs at five and seven nodes (commit `63f994a`): halving the bytes gives
  a gain of about 1.2 at every node count.
- Measured: 1.41 at five nodes and 1.50 at seven. The exchange time halved with the bytes (5.37 → 2.75 s,
  6.34 → 3.15 s).

The model stays in the operator, selectable, and is what `auto` uses. The thesis reports it as tested and
rejected.

### 4.2 `bytes`: cost per byte that grows with the node count

```
AR(n) = S·f · (a + b · (n − 2))                    (n ≥ 2; 0 at n = 1)
```

Two fitted parameters: a, seconds per GB at two nodes, and b, seconds per GB added by each further node. Same
least-squares procedure; with one multi-node count b = 0. Fitted on all 13 runs: a = 2.05 s/GB,
b = 0.44 s/GB per node. Where: `fitBytes` in `solver_comm.go`; selected with `scalingModel: bytes`.

**What is derived and what is not.**
- Derived: no exchange on one node; time proportional to the bytes (every cost model in the literature has
  this, and the bf16 series measured it).
- Empirical: the linear growth of the cost per byte. The ring model predicts a cost per byte that levels off
  at twice its two-node value; here it is 2.7 times higher at ten nodes and still rising. The shape
  a + b(n − 2) is the one Pollux fits for synchronisation time, which is precedent and not derivation.
- Chosen after the data: it is the best of seven forms tried on the 13 runs.

### 4.3 A reference point: bandwidth only

`AR(n) = 2(n − 1)/n · S·f / B`, one fitted parameter. Not a solver option, but it is the communication model
with L = 0 and appears in every comparison, because it shows what each extra term buys. Fitted on the E1 fp32
runs (B = 409 MB/s) it predicts the bf16 training loop within 2.1 % at two, five and seven nodes, which the
per-hop model does not; it misses the fp32 ten-node run by 23 %, which the bytes model does not.

## 5. The evidence in numbers

**Within one series** (leave one node count out, fit on the rest of that series; mean error on multi-node
counts, wall clock):

| Series | Amdahl (operator) | Amdahl, multi-node fit | a + b/n | Bandwidth only | Per-hop + bandwidth | Bytes |
|---|---|---|---|---|---|---|
| E1 | 14.8 % | 1.7 % | 16.1 % | 11.4 % | 7.0 % | 4.8 % |
| E2 | 24.6 % | 5.0 % | 30.5 % | 4.1 % | 8.7 % | 6.0 % |
| E3 | 20.8 % | 11.7 % | 11.7 % | 2.6 % | 3.8 % | 4.6 % |

Only the three models built from the measured step predict a one-node run from multi-node runs (training loop
within 2-3.4 %; the throughput models are off by more than 75 %).

**Across series, as the solver fits** (exchange cost fitted on all multi-node runs; every run at the predicted
node count hidden; error in the training loop, 11 predictions):

| | Bandwidth only | Per-hop + bandwidth | Bytes |
|---|---|---|---|
| Mean | 6.4 % | 5.9 % | 3.7 % |
| Worst | 23.3 % | 19.7 % | 10.2 % |
| Mean without the ten-node run | 4.8 % | 4.5 % | 3.6 % |

**What that supports.** A cost per hop independent of the bytes is contradicted twice: by the bf16 test and by
its 19.4 % miss on the bf16 seven-node run here. A bandwidth-only cost is contradicted by the ten-node run, if
that run is representative. The bytes model is the simplest form consistent with both. Its lead over the
others is about one percentage point once the ten-node run is set aside, which single runs cannot resolve.

**A finding that stands whichever model wins.** The blocking probe each run performs before training (256 MiB
sent as bucket-sized chunks, nothing else running) follows the ring model: about 440-500 MB/s wire rate at
every node count from two to ten. The exchange inside training goes from 0.86 times the probe at two nodes to
1.41 times at ten. An isolated AllReduce obeys the textbook; the exchange inside training does not. Also, the
same bytes cost 5-11 % more on WikiText (E2) than on synthetic data (E1) at the same node count, so the
exchange time is not a property of the network alone.

## 6. What is still open

Predictions of the bytes model for runs not yet made are recorded in `EXPERIMENTS.md` §1, with the rule for
reading the outcome:

| Run | Bytes model, training loop | Per-hop model |
|---|---|---|
| `e1-n10-rep` | 2m50s | 2m33s |
| `e3-n10` (bf16) | 1m46s | 1m56s |
| `e2-n10` | 2m51s | 2m34s |

- If the three land within 5 % of the left column, the bytes model has passed a test it had not seen.
- If `e1-n10-rep` comes out near 2m33s, the first ten-node run was an outlier and the growth term b is mostly
  an artefact of it; bandwidth only would then be the better description.
- The node-scaling probe (`script/nccl-probe/nccl-scale-n*.yaml`) reduces the full 38-bucket gradient outside
  training. It separates "the growth comes from the size and number of messages" from "it comes from the
  interaction with training". From the in-run probe the second is more likely.
- The NCCL algorithm above two nodes was never logged. The ring is assumed for the wire-byte convention; the
  exchange time per GB used in the model comparison does not depend on it.

## 7. Side by side

| | Amdahl | Communication | Bytes |
|---|---|---|---|
| `scalingModel` value | `amdahl` | `communication` (and `auto` when history allows) | `bytes` |
| Fitted parameters | α | L, B | a, b |
| Needs an instrumented script | no | yes | yes |
| Predicts one node from multi-node runs | no | yes | yes |
| Represents the exchange precision | no | yes, but wrongly (per-hop term does not scale) | yes |
| Exchange fit shared across jobs | no | yes | yes |
| Basis | Karp-Flatt serial fraction | ring AllReduce cost model (Thakur et al.) | proportional to bytes: derived; growth with n: fitted |
| Status in the thesis | baseline | tested and rejected | supported so far; test pending |

## 8. Objections and answers

- **"More parameters fit better."** The communication and bytes models have two fitted parameters against
  Amdahl's one, so the comparison always states the counts and includes two controls: a + b/n (two parameters,
  no instrumentation), which does no better than Amdahl, and Amdahl on multi-node runs (one parameter), which
  does better than the per-hop model on E1. The gain of the step-based models is not in the parameter count;
  it is that they know the exchange is absent on one node.
- **"You compared against a weak Amdahl."** The thesis reports both: the operator's Amdahl, anchored at the
  smallest node count, and the multi-node fit. The earlier headline of 36 % against 8 % used only the first
  and was dominated by the held-out one-node point; it is no longer quoted.
- **"The bytes model was fitted to the data it is judged on."** Yes, and the thesis says so. That is why its
  predictions for the ten-node runs were written down first, and why the per-hop model's failed prediction is
  reported as the one genuine test in advance so far.
- **"Efficiency equals compute / (compute + exchange), so this is circular."** That identity holds within 0.02
  and shows the instrumentation is consistent. Prediction is tested on held-out node counts and on the bf16
  series, not by the identity.
- **"The exchange time is an upper bound."** It is the union of the intervals in which a bucket is in flight
  and includes the overlapped part of the last backward pass: at most 0.12 s per step, against 3-9 s of
  exchange. The model adds compute and exchange for that reason.
- **"One run per node count."** True above two nodes. Repeats at one and two nodes agree within 2.3 % in the
  training loop. Differences of a few per cent between models are not claimed; the step at the second node, the
  halving in bf16 and the per-hop model's failure are far larger than that.
- **"Why keep a rejected model as the default?"** `auto` still means `communication` so that the behaviour of
  the archived objective run is reproducible. The E2 objective samples set `bytes` explicitly. Changing the
  default is a one-line decision once the ten-node runs are in.

## 9. Pointers

- Operator: `operator/internal/controller/solver.go` (Amdahl, model selection, node-count search),
  `solver_comm.go` (`estimateCommModelForm`, `fitNetwork`, `fitBytes`), tests `solver_alpha_test.go`,
  `solver_comm_test.go` (both step-based models are locked to the Python values on the E1 archives).
- Offline: `script/solver_whatif.py` (`--compare` within a series, `--pooled nodes` across series,
  `--model bytes` for predictions and target times).
- Tables and figures: `analysis_out/tables.md` ("six models", "fitted across all series", "Composition of the
  optimizer step"), `fig_exchange_models`, `fig_scaling_models`.
- Thesis: sections 3.5 (models), 6.5 (the step at the second node), 6.6 (comparison), 6.8 (bf16 test).
- Sources: Karp & Flatt 1990 (serial fraction); Thakur, Rabenseifner & Gropp 2005 and Patarasuk & Yuan 2009
  (ring AllReduce cost); Agarwal et al. 2022 (the same cost model with measured parameters); Qiao et al. 2021
  (Pollux, linear synchronisation cost); Luo et al. 2022 (Srifty, learned AllReduce cost with world size as a
  feature). Reports in `Semester5/review/`.
