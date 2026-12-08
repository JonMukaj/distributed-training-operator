# Experiment runbook — Hyperstack campaign

Checklist to open at the start of every experiment session. It covers the Chapter 5
(operator evaluation) and Chapter 6 (transfer analysis) runs on the Hyperstack cluster.
Setup itself is in `README.md` → *Development and Deployment on Hyperstack*. Every thesis
measurement is taken on Hyperstack (one provider, one region, one GPU flavor). The earlier
GKE campaign in `example/experiments.md` is cited as prior validation of the GKE provider
only; it is not part of the evaluation and is not re-run.

All commands run from `operator/` with `KUBECONFIG` pointing at the cluster. Project state, results and
scope decisions: [docs/PROJECT.md](docs/PROJECT.md). Dashboard panels and figures: [docs/METRICS.md](docs/METRICS.md).

---

## 0. Before the first run of the day (5 min)

```sh
export KUBECONFIG=../example/infra/hyperstack/kubeconfig.yaml
export HYPERSTACK_API_KEY=…                       # only needed for API checks

kubectl get nodes -L hyperstack.cloud/node-group-name   # expect: masters + default workers only
kubectl get dj -A                                        # expect: nothing running
kubectl get distributedtraininghistories -A              # know what the solver will see
```

| Check | Command | Expect |
|---|---|---|
| Operator image is the one you think | `kubectl -n distributed-training-system get deploy distributed-training-controller-manager -o jsonpath='{.spec.template.spec.containers[0].image}'` | ≥ `v3.6.0` (config hash includes `--grad_comm_dtype`, so bf16 runs get their own history series; plus v3.5.0's uncapped α search and v3.4.0's cleanup/teardown/GPU-gate fixes) |
| Training images in the sample file are pushed | `grep -oh 'gpu-fine-tuner-hf:v[0-9.]*' config/samples/training_v1_distributedtraining_hyperstack_gpu.yaml \| sort \| uniq -c` | v2.6.0 for E1 (complete) and `lora-cal`; v2.8.0 for every other CR: E2, the objective runs, the repeat, E3 and `dbc-n1` (adds NFS server counters, `measured_samples`, `--dataload_delay_ms`; same timers as v2.6.0, so the archived v2.6.0 `e2-n1` stays comparable). Each tag must exist on Docker Hub before its CRs run |
| Inter-node bandwidth known | `make netprobe` (base workers) or `make netprobe NODE_GROUP=dj-e1-n2` while a 2-node job's nodes exist | 6-8 Gbit/s on CPU workers, 5.6-6.3 Gbit/s on a GPU group so far (`docs/PROJECT.md` finding 11) |
| Storage | `kubectl get pv,pvc` | `distributed-training-output-pv` **Bound**, CSI driver `nfs.csi.k8s.io`; NFS server pod Running |
| Monitoring | `kubectl -n monitoring get pods` | prometheus, grafana, kube-state-metrics, pushgateway Running (no node-exporter — disabled on Hyperstack) |
| Prometheus sees the operator | `kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090 &` → http://localhost:9090/targets | `distributed-training-operator` target **UP** |
| Costs ConfigMap | `kubectl -n distributed-training-system get cm machine-costs -o jsonpath='{.data}'` | `n3-A100x1-spot: 1.08`, `n3-A100x1: 1.35`, `n3-L40x1: 1.00` |
| No leftovers in Hyperstack | console → cluster → **Node groups** | only `default` |

**History hygiene.** The solver fits α from every history entry with the same config
hash. Entries measured before the time-attribution fix (training time counted from job
creation) are poison. If any entry predates operator v3.2.0, delete all history before a
calibration series: `kubectl delete distributedtraininghistories --all`.

**Restoring history on a new cluster.** `make restore-history DRY=1` (from `operator/`) shows what
would be created from `results/*/history.yaml`; without `DRY=1` it creates the entries. Run it after
`make hs-deploy` (the CRDs must exist). It restores the newest entry of every archive, skips
`*-warmup` runs and duplicate archives, refuses a config-hash group whose runs did different work,
and can be repeated safely. Needed when objective runs follow E-series runs across a cluster rebuild;
not needed otherwise.

**Choosing runs for restore.** `ONLY` restores only the listed runs, and `EXCLUDE` skips the listed runs.
Both take exact `results/` folder names separated by spaces, with no patterns. Nothing on the cluster is deleted.

```sh
make restore-history DRY=1 ONLY="e1-n1 e1-n2"                              # preview: only the E1 pair
make restore-history DRY=1 EXCLUDE="e3-n2 e4-n2"                          # preview: everything except the bf16 runs
```

The bf16 runs (E3, E4) get their own config hash from operator v3.6.0 on: the hash includes `--grad_comm_dtype`
when it is not fp32 (fp32 hashes are unchanged). Their archives from before that version still carry the fp32
series' hash; `restore_history.py`, `solver_whatif.py` and `analyze.py` re-key them from `cr.yaml`, so a restore
creates them under the corrected hash. On a cluster still running an older operator, delete the `djh-e3-*` and
`djh-e4-*` entries before any objective run: there they sit in the E1 and E2 series.

---

## 1. The run matrix

| Label (`experiment=`) | Chapter | Workload | Nodes | Purpose | Expected loop |
|---|---|---|---|---|---|
| `lora-cal` | 5 | smol_llama-101M LoRA, medical flashcards | 1, then 2 (edit `nodes`, `metadata.name`, `nodePoolName`) | solver calibration points | ~3 min / ~2 min |
| objective block (commented in the file) | 5 | same | solver picks | pilot: solver on the small model | ~3 min |
| `e1-n1` `e1-n2` `e1-n5` `e1-n7` `e1-n10` | 6 | Pythia-410M **full** FT, synthetic 35,840 samples, micro-batch 16 × accum 16 | 1 / 2 / 5 / 7 / 10 | AllReduce overhead in isolation (**complete**, archived as `e1-n*-b16`) | measured inner loop 7.3 / 7.3 / 4.1 / 3.3 / 2.9 min |
| `e2-n1` `e2-n2` `e2-n5` `e2-n7` `e2-n10` | 6 | Pythia-410M full FT, WikiText-103 (NFS), 35,840 packed 512-token blocks (same token count as E1), micro-batch 16 × accum 16 | 1 / 2 / 5 / 7 / 10 | AllReduce + NFS data loading; `e2-n10` is the naive baseline | similar to E1; first run also tokenises |
| `obj-e2-2pt` | 5 | E2 workload, `objective.targetTime`, no topology | solver picks from 2..10 (no pick assumed) | solver accuracy from a **two-point** fit on n = 1 and 10; picks a node count it never measured | ~15 min |
| `obj-e2-tight` | 5 | same | solver picks (expect 10) | five-point fit, tight target: solver agrees with the naive maximum | ~9 min |
| `obj-e2-mid` | 5 | same | solver picks (an unmeasured count between measured ones) | five-point fit, intermediate target: topology selection and **cost saving vs naive** (`e2-n10`) | ~11 min |
| `e2-n2-rep` | 5/6 | identical to `e2-n2` | 2 | run-to-run variance (noise floor for every comparison); also replaces `e2-n2`'s cold-cache wall clock in the E2 history | ~15 min |
| `e3-n2` `e3-n5` `e3-n7` `e3-n10` | 6 (RQ3) | E1 workload, gradients exchanged in bf16 (`--grad_comm_dtype=bf16`, image v2.8.0) | 2 / 5 / 7 / 10 | intervention, and a held-out test of the communication-aware model (same run with the gradient volume halved). `e3-n2` done (on v2.7.0, same torch/NCCL) | ~6 min |
| `dbc-n1` | 4/6 | 1 node, synthetic, 400 ms injected per micro-batch, no DataLoader workers (image v2.8.0) | 1 | data-bound **control**: the profile must report ~6.4 s data load per step and the operator must classify the run `data-bound` (validated locally, `script/LOCAL_TESTING.md` §2e) | ~5 min |

The four rows above (three objective runs and the repeat) use the E2 workload on purpose: its config hash is the one the E2
history entries carry, so the objective CRs read real history instead of a synthetic
calibration. The objective CRs use `maxNodes: 10`, and the node set 1, 2, 5, 7, 10 is chosen so
the solver interpolates between measured counts instead of extrapolating past them.
**Naive baseline = `e2-n10`**: provisioning the maximum allowed nodes for the same fixed work.
No separate naive run is needed; the cost saving is the objective run's actual cost against
`e2-n10`'s. The solver never picks fewer than 2 nodes, so a 1-node answer is not part of the
selection space.
**Before the first 10-node run,** check the account's GPU stock in the Hyperstack console:
the docs describe stock as a shared regional pool and do not state an account quota.
**Why gradient accumulation.** With accumulation 1 every micro-batch triggers a 1.6 GB AllReduce and 4 nodes
were 45× slower per step than 1 (`docs/PROJECT.md` finding 2). Accumulation 16 at micro-batch 16 (§1b) gives 256
samples per node per optimizer step. The work size, 35,840 samples, is a multiple of 256 × n for n = 1, 2, 5, 7
and 10, so no step is partial (LR warm-up is `--warmup_ratio=0.1`). History entries recorded with accumulation 1,
micro-batch 4 or 40,000 samples are different series: never mix them into a fit.

Order (the position of the objective runs matters: it fixes what history each one sees):

1. `lora-cal` ×2 → the commented lora objective block (pilot). *Done.*
2. `e1-n1` (warm-up) → `e1-n1` → `e1-n2` → `e1-n5` → `e1-n7` → `e1-n10`. *Done.*
3. `e2-n1` (warm-up) → `e2-n1` → `e2-n10` (naive baseline, and the largest point of the history).
4. `obj-e2-2pt`: history holds n=1 and n=10 only, so it is a two-point, held-out prediction.
5. `e2-n2`. Now history has n = 1, 2, 10.
6. `e2-n5` → `e2-n7`. History now has all five node counts.
7. `obj-e2-tight` → `obj-e2-mid` (five-point fit).
8. `e2-n2-rep` last, so it cannot change the fit the solver runs used.

**Resuming on a new cluster (state 2026-11-27).** Archived: E1 complete (`e1-n*-b16`), `e2-n1`, `e2-n2`
(cold cache, see `results/e2-n2/notes.txt`), `e3-n2`, `e4-n2`. `e2-n5` never got past provisioning (spot nodes
without a GPU). To keep the objective runs' history exactly as planned:

1. Deploy operator ≥ v3.6.0; confirm training image v2.8.0 is pushed (every remaining CR uses it).
2. Warm-up: one `e2-n1` run archived as `e2-n1-warmup2` (downloads the model and builds the WikiText cache on
   the new NFS disk), then delete its history entry.
3. `make restore-history ONLY="e2-n1 e1-n1-b16 e1-n2-b16 e1-n5-b16 e1-n7-b16 e1-n10-b16"`: the E2 history then
   holds n=1 only, as in step 3 above; the E1 history (its own config hash) holds all five points.
   Then run `obj-e1-smoke` (§1c): the first live run of operator v3.6.0 and of the communication model, before
   any paid E2 run. Archive it; its history entry lands in the E1 series and is harmless there.
4. Continue at step 3 of the order: `e2-n10` → `obj-e2-2pt` → `e2-n2` (rerun; first rename the archived
   `results/e2-n2` to `e2-n2-cold` so the two are not averaged) → `e2-n5` → `e2-n7` → `obj-e2-tight` →
   `obj-e2-mid` → `e2-n2-rep`.
5. Then, in any order (separate config hashes from v3.6.0 on): `dbc-n1`, `e3-n5`, `e3-n7`, `e3-n10`, `e1-n1-rep`,
   `e1-n10-rep`. After `e2-n2-rep`, with nothing else running: `man-e2-n2` (§1c; manual, writes no history).

**E4 dropped (2026-11-27).** E2's data loading is 1-2 % of a step, so a bf16 E2 series would repeat E3. The
archived `e4-n2` stays in `results/` as a single confirmation on real data; no E4 CR remains in the sample file.

**Prediction recorded before the E3 runs (2026-11-27).** The communication-aware model fitted on the five E1
runs only (`script/solver_whatif.py`, CommModel; L = 290 ms per ring hop and step, B = 802 MB/s) predicts for
bf16 gradients, inner loop:

| n | fp32 (E1 fit) | bf16 predicted | predicted speedup | AllReduce share fp32 → bf16 |
|---|---|---|---|---|
| 2 | 6m35s | 5m24s | 1.22x | 0.46 → 0.34 (measured `e3-n2`: 1.26x, 0.52 → 0.38) |
| 5 | 4m01s | 3m16s | 1.23x | 0.65 → 0.56 (measured `e3-n5` 2026-12-01: 2m54s, 1.41x, 0.64 → 0.47) |
| 7 | 3m20s | 2m45s | 1.21x | 0.70 → 0.63 (measured `e3-n7` 2026-12-02: 2m12s, 1.50x, 0.68 → 0.51) |
| 10 | 2m47s | 2m21s | 1.18x | 0.74 → 0.70 |

The claim under test: halving the bytes shrinks only the bandwidth term, not the per-hop latency term, so the
bf16 gain stays near 1.2x instead of growing with n. A gain that grows clearly with n (say above 1.4x at 10
nodes) would contradict the latency term.

**Earlier predictions for `e3-n10` (2026-12-08, before the `bytes` model was added; kept for the record).** Three predictions of the bf16 inner loop at
10 nodes, all from the E1 fp32 runs only (`e1-n1-b16`, `e1-n1-rep`, `e1-n2-b16`, `obj-e1-smoke`, `e1-n5-b16`,
`e1-n7-b16`, `e1-n10-b16`; compute 3.00 s, data load 0.062 s per step, 14 steps):

| Model | Fit on E1 | bf16 inner loop at n=10 | gain over `e1-n10-b16` (2m55s) |
|---|---|---|---|
| per-hop + bandwidth (the operator's model, refitted with the repeats) | L = 260 ms/hop, B = 712 MB/s | 2m17s | 1.28x |
| bandwidth only | B = 409 MB/s | 1m33s | 1.88x |
| measured AllReduce of `e1-n10-b16` halved (9.29 s to 4.64 s per step) | none | 1m48s | 1.62x |

The bandwidth-only fit predicted `e3-n2`, `e3-n5` and `e3-n7` within 2.1 %, 0.4 % and 2.1 % (inner loop), but it
was chosen after those runs were seen, and it under-predicts the fp32 10-node run itself by 18 % (2m23s against
2m55s). So for `e3-n10` the rows differ for a reason: row 2 is right only if the fp32 10-node point was an
outlier, row 3 only if it was not. `e1-n10-rep` settles which. Save the NCCL log of both runs
(`docs/NEXT_STEPS.md` C6a).

**Predictions of the `bytes` model, recorded before the runs (2026-12-08).** Model: step = C + D + AllReduce,
AllReduce(n) = S f (a + b (n - 2)) for n >= 2, zero at one node. Fitted as the operator fits it: C, D and serial
time from the job's own series, a and b from all 13 archived multi-node runs (E1, E2, E3, E4, `obj-e1-smoke`;
no warm-up, no cold run): a = 2.048 s/GB, b = 0.443 s/GB per node beyond two. The model was chosen among seven
forms after these 13 runs were seen, so the runs below are its first independent test. Reproduce with
`script/venv/bin/python script/solver_whatif.py --hash <prefix> --model bytes`. The `communication` column is the
ring model (per-hop + bandwidth) fitted on the same runs: L = 142 ms/hop, B = 546 MB/s.

| Run | n | `bytes`: AllReduce/step | `bytes`: inner loop | `bytes`: training (wall) | `communication`: inner loop |
|---|---|---|---|---|---|
| `e3-n10` (bf16) | 10 | 4.53 s | 1m46s (106 s) | 3m18s | 1m56s (116 s) |
| `e1-n10-rep` | 10 | 9.06 s | 2m50s (170 s) | 4m25s | 2m33s (153 s) |
| `e2-n10` | 10 | 9.06 s | 2m51s (171 s) | 4m57s | 2m34s (154 s) |
| `e2-n2` redo | 2 | 3.32 s | 7m31s (451 s) | 9m37s | 7m26s (446 s) |
| `obj-e2-mid` (solver, target 6m) | pick 6 | 6.19 s | 3m37s (217 s) | 5m44s | 3m42s (222 s), also picks 6 |

How to read the outcome, fixed now:
- The three 10-node runs are the test. The two models differ by about 10 % there (170 s against 153 s for fp32).
  Run-to-run spread of the inner loop at two nodes is under 1 %, but E1 and E2 differ by 5-11 % in AllReduce
  at the same node count, so one run cannot decide: judge on all three together. `bytes` is supported if the
  three inner loops fall within 5 % of its predictions; rejected if they are closer to the `communication`
  column in at least two of the three.
- `e2-n2` and `obj-e2-mid` do not discriminate (both models within 2 %); they check the solver path only.
- The first `e1-n10-b16` measured 2m55s, 9.29 s AllReduce per step. If `e1-n10-rep` comes out near 2m33s
  instead, the first run was an outlier and the growth term b is mostly an artefact of it.

**Predictions for the node-scaling probe (`nccl-scale-n2`, `-n5`, `-n7`, `-n10`), recorded 2026-12-08.** The probe
(`script/nccl_scale_probe.py`) reduces the gradient's bytes outside training, as one buffer (`whole`), bucket by
bucket (`buckets`) and as an un-awaited burst of buckets (`burst`), in fp32 and bf16, and prints seconds per GB
of reduced bytes. Two candidate curves, both anchored at the 2-node training value of 2.05 s/GB:

| n | ring cost model, 2(n-1)/n scaling | `bytes` model, a + b(n-2) |
|---|---|---|
| 2 | 2.05 | 2.05 |
| 5 | 3.28 | 3.38 |
| 7 | 3.51 | 4.26 |
| 10 | 3.69 | 5.59 |

The curves separate only from seven nodes on. What the archived runs already say: the blocking probe inside each run reduces 256 MiB as about ten 25 MiB
chunks enqueued together and then awaited (`probe_allreduce` in `finetune.py`), with no training running, and it
followed the ring curve at about 440 MB/s wire rate at every n. That is already a burst of bucket-sized
messages, so the growth is more likely to come from the interaction with training than from the message size.
(Corrected 2026-12-08: an earlier version of this paragraph called the in-run probe "one 256 MiB buffer".) The
scale probe extends that check to the full gradient (38 buckets, 1.5 GB, including the two 196 MiB embedding
buckets) and to bf16. Expected, on that evidence: all three cases follow the left column. If `buckets` or
`burst` follow the right column instead, the growth comes from the size and number of the messages and the
model has a mechanism. If all three follow the left column, the growth arises only with a backward pass
running (cross-rank timing or contention with compute), and the model stays empirical. bf16 should cost
the same seconds per GB as fp32 in either case (in training the AllReduce time halved with the bytes).

**After `e3-n5` and `e3-n7` (2026-12-02).** The gain grows with n: 1.26x (n=2), 1.41x (n=5), 1.50x (n=7), so
the pre-registered threshold is crossed at 7 nodes already. AllReduce time per step fell 5.37 s → 2.75 s at n=5
and 6.34 s → 3.15 s at n=7, i.e. exactly with the bytes, where the model expected 5.55 → 3.94 s and 6.95 → 5.21 s
because its latency term (2.32 s, 3.48 s) stays. The latency term as fitted on E1 is contradicted; the
chapter-6.6 model comparison must test a bandwidth-only model with n-dependent effective bandwidth against E1 and
E3 together. Details in `results/e3-n5/notes.txt` and `results/e3-n7/notes.txt`; `e3-n10` completes the series.
Note for every bf16 run on the
pushed `v2.8.0`: that image was built before the fix that scales the probe expectation to bf16 bytes, so its
profile says `allreduce_timing_check: suspect` with a ratio near 0.5. The timers and bytes are right (coverage 1.0,
bytes exactly half of the fp32 run); `analyze.py` rescues these runs (`probe_ratio_corrected`). Do not rebuild the
image for this.

Before steps 4 and 7 set each `targetTime` from the measured history, not from the
provisional value in the file:

```sh
python3 ../script/solver_whatif.py                                   # list config hashes found in results/
python3 ../script/solver_whatif.py --hash <e2 hash> --subset 1,10 --target <T>   # before obj-e2-2pt
python3 ../script/solver_whatif.py --hash <e2 hash> --target 12m                # before tight / mid
```

The first prints predicted training time and cost per node count and which node count the
solver would pick for that target. It mirrors the operator's estimator, so what it prints is
what the operator will decide. The target that matters is the one you commit before the run:
write it, the predicted time and the predicted cost into your notes first, then apply the CR.

**A cluster rebuild empties the cache.** The HF cache and the tokenised dataset live on the NFS disk, which
`terraform destroy` deletes. On every new cluster, run the warm-up again for each series before its first
measured run. `e2-n2` (2026-11-26) skipped this: it built the WikiText cache inside its own training window,
which added ~135 s of start-up to its wall clock. The signature in `transfer_profile.json`: a cache-building
WikiText run reads ~0.8 MB from NFS (the data it just wrote is still in the page cache); a run on a warm cache
reads ~19 MB.

**Why a warm-up per series:** the first run of a new model/dataset downloads weights into
`/mnt/output/hf-cache` and (E2) tokenises WikiText-103 into the PVC cache; its training
time is not comparable. Archive it anyway, named `*-warmup`, then **delete its history
entry** (`kubectl get distributedtraininghistories`, delete the newest one): the operator
records every successful run, and a warm-up entry at n=1 would be averaged into the baseline
the solver fits. `solver_whatif.py` already skips `*-warmup` directories, so offline and
on-cluster fits stay identical.

**Fixed work.** Every run of a series processes the same 35,840 samples (the synthetic pool is
`--synthetic_samples=50000`; the cap is `--max_train_samples=35840`). Never change it mid-series.

---

## 1b. Why micro-batch 16 (decision of 2026-11-24)

**Setting:** micro-batch 16 with gradient accumulation 16, giving 256 samples per node per optimizer
step, the same effective batch and step counts as the earlier batch-4 setting (4 × 64). Every E1, E2,
E3, E4 and objective CR uses it. The earlier batch-4 archives are kept separately as a sensitivity
series, and they never share a config hash with the batch-16 runs.

**Measured on one node (A100 80 GB, single runs, no exchange):**

| Micro-batch × accumulation | Step time | Samples per second | Estimated utilization (MFU) | Peak memory |
|---|---|---|---|---|
| 4 × 64 | 4.29 s | 59.5 | about 24% | not recorded |
| 16 × 16 | 3.14 s | 81.4 | about 33% | not recorded |
| 64 × 4 | 2.75 s | 92.8 | about 37% | about 64 GB |

Eval loss was the same within noise at all three settings. MFU is estimated from throughput, not
measured. The tensor-core reading from batch 64 comes from a partial monitoring window (see below).

**Why 16 and not 64:**
- **Realistic setting:** a micro-batch of 16 is within the range common for a model of this size.
  Batch 64 pushes the GPU much harder than most training setups would, so it is less representative.
- **Diminishing returns:** most of the speed gain comes between 4 and 16 (about 27% less time per step).
  Going from 16 to 64 gains about 12% more, and the efficiency at two nodes would move little.
- **Memory headroom:** batch 64 peaked at about 64 GB of 80 GB, and a larger micro-batch ran out of
  memory. Batch 16 leaves a wide margin, so the runs are less likely to fail on another node or
  driver.
- **Same scaling question:** the study asks how the gradient exchange limits scaling. The effective batch
  of 256 is unchanged, so the step counts and the number of exchanges per sample do not change. Only
  the compute per step changes, and 16 is the more conservative and realistic setting for it.

**Caveats:**
- The batch-64 result is a single 1-node run, so it shows the trend, not a variance estimate.
- The batch-64 GPU utilization figures cover only part of that run's training window, because the
  monitor was not yet scraping the exporter for the whole run. Do not quote its averages.
- The out-of-memory failure at a larger micro-batch has not been traced to its configuration. Confirm
  which setting failed before stating a memory ceiling.
- Batch 64 can be rerun later as a sensitivity point if a reviewer asks about GPU utilization.

---

## 1c. Runs added 2026-11-29 after the thesis-standard review

Four cheap additions (`docs/THESIS_STANDARD.md` §3; about $4 of GPU time in total). They close the gaps an
examiner used to the reference thesis will raise first: single runs per node count, no live test of operator
v3.6.0 before the paid campaign, and no external point of comparison on Hyperstack.

| Label | Chapter | Workload | Nodes | Purpose | When |
|---|---|---|---|---|---|
| `obj-e1-smoke` | 5 | E1 workload (synthetic, fp32, image v2.6.0 or v2.8.0), `objective.targetTime`, `maxNodes: 10`, no topology | solver picks (target chosen so it picks 2) | first live run of operator v3.6.0 and of `scalingModel: auto` on history with per-step fields; a sixth live prediction (5.2); an `e1-n2` repeat | right after the E1 history is restored, **before** `e2-n10` |
| `e1-n1-rep` | 6 | identical to `e1-n1` | 1 | repeat of the baseline every E1 speedup divides by; min/max for every E1 number | any time after the E2 objective runs |
| `e1-n10-rep` | 6 | identical to `e1-n10` | 10 | repeat of the other end of the fit (the bandwidth drop at 10 nodes is a single observation) | same |
| `man-e2-n2` | 5 | E2 workload at 2 nodes **without the operator**: node group created in the console, a bare PyTorchJob applied by hand, results copied with `kubectl cp`, node group deleted by hand | 2 | external baseline for lifecycle overhead and human effort (5.5); a second `e2-n2` repeat for the variance table | after `e2-n2-rep`, nothing else running |

**`obj-e1-smoke`.** `targetTime: 10m`, checked offline 2026-11-29 (`solver_whatif.py --hash e43e19e7e524 --target 10m
--cost 1.08`): Amdahl picks n=2 for any target above ~6m14s (predicted 6m14s, $0.51); the communication-aware model's
held-out prediction for n=2 is 7m41s; measured `e1-n2` wall clock 8m32s. Re-run the script if the restored E1 history
differs from `results/`. Write the solver's own prediction into your notes before the run finishes. Verify as in §3 plus the two v3.6.0 rows (`ScalingModel`
event says `communication`; `bottleneckMargin` present). If the solver falls back to `amdahl`, the event gives the
reason: fix it before any E2 objective run. CR: `make run-experiment EXP=obj-e1-smoke`; archive as `obj-e1-smoke`.

**`e1-n1-rep`, `e1-n10-rep`.** Same CRs as `e1-n1`/`e1-n10` with `metadata.name` and `nodePoolName` changed.
Archive as `e1-n1-rep`, `e1-n10-rep`. Both add E1 history entries at an existing n; the solver averages them, which is
the intended behaviour. The analysis must then show both values, not the mean, in the E1 tables.

**`man-e2-n2`.** Save the PyTorchJob the operator generated during `e2-n2-rep` (`kubectl get pytorchjob <name> -o
yaml` while it runs) and re-apply it by hand with the operator-specific owner references and labels removed. Name
the node group without the `dj-` prefix and confirm in `phases.go` that the stale-node cleanup only touches groups
the operator created. Record the wall clock of every step with timestamps (console request → nodes Ready → GPU
allocatable → job Running → job complete → results copied → node group deleted → Node objects removed) and the
number of commands and console actions. Cost = 2 × 1.08 × (first request → node group deleted)/3600. There is no
CR, so nothing is written to history; put the numbers into `results/man-e2-n2/notes.txt` together with
`all_results.json` and `transfer_profile.json`, and tell `analyze.py` about the run only if it can take a run
without `cr.yaml`.

---

## 2. Per-run procedure

```sh
# 1. start exactly one CR (refuses if the label matches ≠ 1 documents)
make run-experiment EXP=e1-n2

# 2. watch the phases: Pending → Provisioning → Ready → Running → Collecting → Succeeded
make hs-watch
make hs-logs            # in a second terminal if something looks slow

# 3. when Succeeded: verify (section 3), then archive
make hs-archive-results CR=e1-n2-pythia410m RUN=e1-n2          # RUN=…-warmup for warm-ups

# 4. warm-ups only: delete the newest history entry (see §1, "Why a warm-up per series")
kubectl get distributedtraininghistories
kubectl delete distributedtraininghistory <newest djh-… name>

# 5. confirm teardown
kubectl get nodes | grep -v -e default- -e master-               # nothing
#   Hyperstack console → Node groups: only `default`

# 6. log the run: regenerate the run log; add anomalies (if any) first
#    echo "pod pending 4 min" >> ../results/e1-n2/notes.txt      # optional, one line per anomaly
make runlog                                                      # from operator/: writes results/RUNLOG.md

# 7. only then start the next run
```

The 10-node runs (`e2-n10`, `e3-n10`) take the longest to provision, and the Hyperstack console
is the only place to check stock for ten `n3-A100x1-spot` nodes before the first one. Check it before step 1.

Typical timings (measured on `n3-L40x1`): Provisioning 7–8 min (VM ~5 min, GPU plugin ~2 min),
image pull 1–3 min (between Ready and Running), teardown ~1 min, stale-node cleanup
≤ 2 min after that.

**Deleting a run early:** `kubectl delete dj <name>` is safe in any phase with operator
≥ v3.3.0; the CR disappears only when the node group is confirmed gone. If it is still
Provisioning, that can take until the create finishes (clouds refuse to delete a pool
mid-creation).

---

## 3. What to verify on every run (2 min)

```sh
NAME=e1-n2-pythia410m
kubectl get dj $NAME -o jsonpath='{.status.phase} prov={.status.results.provisioningTime} train={.status.results.trainingTime} cost={.status.results.estimatedCostUSD} bottleneck={.status.results.bottleneck}{"\n"}'
kubectl get events --field-selector involvedObject.name=$NAME -o custom-columns='T:.lastTimestamp,R:.reason,M:.message' | grep -E "Bottleneck|History|Collect"
kubectl get distributedtraininghistories -o custom-columns='NAME:.metadata.name,N:.spec.nodes,P:.spec.throughput,T:.spec.trainingSeconds,AR:.spec.allReduceFraction,DL:.spec.dataloadFraction,CP:.spec.computeFraction'
```

| Check | Where | Pass |
|---|---|---|
| metrics were collected | Succeeded event | *"N metrics collected"* with N > 0 — **not** *"0 metrics collected"* |
| history written | events | no `HistorySkipped`; a new `djh-<name>-…` entry exists |
| fractions sane | `transfer_profile.json` | `dataloader_timed: true`, `compute_excludes_allreduce: true`; `compute + allreduce + dataload` ≈ 0.95–1 (remainder = Trainer bookkeeping). A sum near 1.4 means an image older than v2.6.0 |
| **AllReduce timer verified** (multi-node) | `transfer_profile.json` | `allreduce_timing: cuda_events` and `allreduce_timing_check: ok` (hook time per step within 0.5 to 2 times the blocking probe, `allreduce_vs_probe_ratio` between about 0.7 and 1.4; the first real 2-node run gave 0.79, the probe being the slower of the two; **bf16 runs on the pushed `v2.8.0` show `suspect` with a ratio near 0.5 because that build compares against an fp32 expectation: double the ratio, see §1 after `e3-n5`**). `allreduce_bandwidth_MBs` must be below the link rate (~400 to 1000 MB/s here; `make netprobe`). **A bandwidth in GB/s means the timer measured kernel launch: discard the run's fractions.** Cross-check with the step times: AllReduce per step is about `avg_step_s(n) − avg_step_s(1)` |
| instrumentation covers every gradient byte | `transfer_profile.json` | `hook_installed: true` and `hook_coverage: 1.0` on multi-node runs; `false`/`null` at 1 node |
| gradient size is what the model implies | `grad_size_bytes` | full FT Pythia-410M ≈ 1.6 GB (405M × 4 B); LoRA smol_llama ≈ 369 kB |
| time attribution | `trainingTime` vs `train_runtime` | gap ≈ model load + eval + save (~1–2 min); a gap of 4–5 min means image pull / GPU lag leaked in (old operator) |
| teardown clean | `kubectl get nodes`, console | no `dj-*` nodes, no `dj-*` node group |
| solver model (objective runs, operator ≥ v3.6.0) | `kubectl get dj $NAME -o jsonpath='{.status.resolvedTopology}'`, `ScalingModel` event | `scalingModel: communication` once history has per-step fields; the event lists compute, data load, L, B and serial time. `amdahl` with a reason otherwise |
| bottleneck margin (operator ≥ v3.6.0) | `status.results.bottleneckMargin`, `Bottleneck` event | a margin below 0.05 is flagged borderline: quote the fractions, not only the class |
| NFS traffic (image ≥ v2.8.0, E2) | `transfer_profile.json` | `nfs_server_read_bytes` > 0 and `nfs_mounts` lists the output PVC mount; `nfs_read_bytes` (process counter) is page-cache dependent, do not quote it |
| no GPU-less node (GPU runs, operator ≥ v3.6.0) | events | no `GPUMissing`. If one appears, the run is already Failed and its pool is being deleted: note the node in `notes.txt` and re-apply the CR |

**Run log & key metrics:** do not type it by hand. `make runlog` (from `operator/`) writes
`results/RUNLOG.md` from the archives: one row per run with date, label, nodes, provisioning,
training, inner loop, throughput, α (analysis, wall clock), bottleneck, eval loss and cost.
The only manual input is `results/<RUN>/notes.txt` for anomalies. Re-run `make runlog` after each
archive. Do not edit `RUNLOG.md` by hand; it is overwritten.

---

## 4. Where each thesis number lives

| Quantity | Source of truth | Prometheus metric | Grafana panel |
|---|---|---|---|
| provisioning time | history `provisioningSeconds`; CR `results.provisioningTime` | `distributedtraining_provisioning_seconds` | Training Overview |
| training time (Running→completion) | history `trainingSeconds` | `distributedtraining_training_seconds` | Training Overview |
| inner-loop time | `all_results.json` `train_runtime` | — (not exported; `samplesPerSecond` is its reciprocal × samples) | Scaling Summary → inner-loop bar |
| throughput used by the solver (W / T) | history `throughput` | `training_metric{metric="totalSamples"} / training_seconds` | Scaling Summary → Throughput per run |
| inner-loop throughput | `all_results.json` `train_samples_per_second` | `training_metric{metric="samplesPerSecond"}` | Training Metrics |
| α, predicted time/cost, chosen nodes | solver event on the objective CR; CR status | `distributedtraining_solver_alpha`, `_solver_estimated_time_seconds`, `_solver_estimated_cost_usd`, `_solver_nodes_selected` | Solver Accuracy / Learning |
| actual cost | history `actualCostUSD`; CR status | `distributedtraining_cost_usd_actual` | Training Overview |
| AllReduce / dataload / compute fractions | `transfer_profile.json`; history | `distributedtraining_allreduce_fraction`, `_dataload_fraction`, `_compute_fraction` | Transfer Analysis → Transfer fractions per run |
| AllReduce & NFS bandwidth | `transfer_profile.json`; history | `distributedtraining_allreduce_bandwidth_mbs`, `_nfs_read_bandwidth_mbs` | Transfer Analysis → bandwidth panels |
| gradient / wire / NFS bytes, hook coverage | `transfer_profile.json`; history (bytes) | `training_metric{metric=…}` catch-all | — |
| bottleneck class | CR `status.results.bottleneck`; `Bottleneck` event | derived from the three fractions (same rule as the operator) | Transfer Analysis → Bottleneck class per run |
| eval loss / perplexity | `all_results.json`, `eval_results.json` | `training_metric{metric="loss"|"perplexity"}` | Training Metrics → Loss; Quality & Lifecycle → Perplexity |
| per-step loss curve | `trainer_state.json` | — | — |

Gauges hold the **latest value per CR name**; Prometheus retention is 90 days. The history
CRs and the archived JSON are the durable record; Grafana is the live view and the
screenshot source.

**Ad-hoc PromQL** (Grafana → Explore) — the same expressions back the new panels; useful for one-off variants:

```promql
# transfer fractions per run
distributedtraining_allreduce_fraction{namespace="default"}
distributedtraining_dataload_fraction{namespace="default"}
distributedtraining_compute_fraction{namespace="default"}

# bottleneck class as a number: 1 compute-bound, 2 communication-bound, 3 data-bound
  1 * (distributedtraining_compute_fraction >= bool 0.6)
+ 2 * ((distributedtraining_compute_fraction < bool 0.6) * (distributedtraining_allreduce_fraction >= bool distributedtraining_dataload_fraction))
+ 3 * ((distributedtraining_compute_fraction < bool 0.6) * (distributedtraining_allreduce_fraction <  bool distributedtraining_dataload_fraction))

# scaling efficiency η = per-node wall-clock throughput, normalised later by the 1-node value
(distributedtraining_training_metric{metric="totalSamples"} / distributedtraining_training_seconds) / on(namespace,dj_name) distributedtraining_nodes_provisioned

# α the solver fitted (objective runs only)
distributedtraining_solver_alpha
```

Grafana: `make monitoring-grafana` → http://localhost:3000 (admin / your password) →
dashboard **DistributedTraining Operator**; variables `namespace=default`, `dj_name` = regex
over the CR names of one series, e.g. `e1-n.*`. The *Per-run scaling summary* table is the
thesis table (§6.6/§6.7) in one panel. After editing the dashboard JSON in the repo, reload
it with `kubectl apply -k config/grafana` (the sidecar picks it up within a minute).

---

## 5. Reading the results

- **α two ways.** The solver's α comes from wall-clock training time; recompute it from
  `train_runtime` as well (η = T₁/(n·Tₙ), α = (1−η)/(η(n−1))). The difference is the
  serial remainder (model load, eval, save) — report both (§3.6/§5.5).
- **AllReduce fraction vs α (§6.6).** One point per run: x = `allreduce_fraction`, y = α
  fitted by the solver after that run, or the recomputed α. On E1 α falls while the share
  rises, so report it next to the model comparison (`solver_whatif.py --loo`, `fig_scaling_models`;
  `docs/PROJECT.md` 6.2).
- **Bytes check (§6.4).** `hook_coverage` = 1.0 is the instrumentation validation;
  `total_allreduce_bytes` = `total_reduced_bytes` × 2(n−1)/n is derived, say so.
- **Bottleneck table (§6.7).** One row per run: fractions + class. LoRA runs are the
  known-compute-bound control.
- **One command for all of it.** `make analyze` (from `operator/`; `NETPROBE_GBIT=<measured Gbit/s>` adds the
  iperf3 rate to the bandwidth figure) reads `results/` and writes `analysis_out/tables.md`, one
  CSV per table and the figures. It skips `*-warmup` runs, and skips any table or figure whose data
  does not exist yet, so it can be run after every archived run.
- **Cost (§5.4).** actual = nodes × price × (provisioning + training)/3600; the solver's
  estimate is in the objective CR's status.
- **Solver accuracy (§5.2).** Two sources, reported separately. (1) The four live
  predictions: for `obj-e2-2pt`, `obj-e2-tight`, `obj-e2-mid` (and the lora pilot) take the
  solver's predicted training time from the CR status and compare with the actual
  `trainingSeconds`; give the signed error per run, not only a mean. (2) Leave-one-out on
  the archived history, which costs no GPU time:
  `python3 ../script/solver_whatif.py --hash <e2 hash> --loo`. State plainly that the sample is
  small (five node counts, each held-out fit uses the other four) and that the held-out points are 1, 2, 5, 7 and 10 nodes.
- **Two-point vs five-point fit (§5.2).** `obj-e2-2pt` is the live two-point prediction.
  Reproduce it offline with `--subset 1,10`, and show the same prediction after `e2-n2`
  joined the history (`--subset 1,2,10`) and after `e2-n5`/`e2-n7` (`--subset 1,2,5,7,10`).
  The gap between these is the value of the extra points.
- **Topology selection (§5.3).** Table of objective run, target, predicted n, chosen n,
  whether the target was met. The solver's choice set is n in {2, ..., 10}.
- **Cost saving vs naive (§5.4).** For each objective run that met its target:
  saving = actual cost of `e2-n10` (naive maximum, same fixed work) minus the run's actual cost.
  For `obj-e2-tight` the saving is expected to be zero; that is the correct answer, say so.
- **Variance.** `e2-n2` vs `e2-n2-rep` (and any objective run that chose 2 nodes) gives
  the relative run-to-run difference in training time and in each fraction. Quote it next to
  every claim that compares two runs; differences smaller than it are not findings.
- **Lifecycle overhead (§5.5).** Provisioning and teardown times of all runs form the
  distribution (median, min, max); the collection overhead is `Collecting` → `Succeeded`.

---

## 6. When something goes wrong

| Symptom | Cause | Do |
|---|---|---|
| pod `Pending`, *Insufficient nvidia.com/gpu* | GPU plugin not up yet on the new node | operator ≥ v3.2.0 waits for it in Provisioning; with older images just wait ~2 min |
| *failed to extract layer … context canceled* | containerd cancels pulls that stall > ~1 min while unpacking a big layer | `v2.1.0`: wait for the kubelet's retries (2–3 attempts); fix = image `v2.2.0` (split layers) |
| *MountVolume.SetUp failed … mount.nfs helper* | PV is the in-tree NFS one; nodes have no NFS client | use `config/samples/pvc-nfs-csi.yaml` (README Step 5) |
| *CSINode … does not contain driver hyperstack.csi* | CSI node plugin not registered yet | transient; it retries |
| Succeeded with *0 metrics collected*, `HistorySkipped` | reader pod landed on the node being deleted | fixed ≥ v3.1.0 (anti-affinity); on older: files are on NFS, history is lost → rerun |
| CR gone but `dj-*` node group still in Hyperstack | deleted during Provisioning with operator < v3.3.0 | README → *Remediation — a node group the operator no longer tracks* |
| `NotReady` `dj-*` node lingers | kubelet heartbeat outlived the VM; operator < v3.4.0 skipped it once | `kubectl delete node <name>`; ≥ v3.4.0 retries by itself |
| *targetTime … unreachable at maxNodes* | with the current α no node count meets the target (training time only, provisioning excluded) | pick a reachable target from `predT(n) = W / (p·n·η(n))`; check the history isn't mixing old/new attribution |
| solver picked 2 nodes for an objective run | the floor (`minSolverNodes = 2`): 2 is the cheapest count that meets the target; correct behaviour | tighten `targetTime` if you want to see it scale |
| Grafana shows no new run | operator target down, or `honorLabels` lost the CR namespace | check Prometheus targets; `kubectl -n distributed-training-system get svc distributed-training-controller-manager-metrics-http` |

---

## 7. Viewing results without the cluster (offline Grafana)

The dashboard is per-run gauges, and every value is in `results/<RUN>/`. A local stack
renders the same dashboard from the archives — no GPU, no cluster:

```sh
make replay-up                         # Prometheus + Pushgateway + Grafana in Docker (from operator/)
make replay-results                    # push all archived runs; ONLY="e1-n1 e1-n2" to restrict
# Grafana: http://localhost:3000  (admin / admin) → DistributedTraining Operator
make replay-down                       # stop; data under example/local-grafana/data/ is kept
```

`replay-results` is a **sync** with `results/`: a run shows up when its directory (with
`cr.yaml`) exists and disappears from the dashboard when the directory is moved out and
the command is re-run (`--no-prune` on the script keeps stale runs; `ONLY=…` never prunes).
Runs are keyed by the CR name inside `cr.yaml`, so two archives of the same CR name
overwrite each other — give warm-up runs their own CR name if both must stay visible.

What replays: every operator gauge (durations, cost, nodes, the full `training_metric`
set, the five transfer gauges, objective and resolved-topology values) plus the phase
counters the dashboard variables are built from. **α** is not stored anywhere, so for
objective runs it is **re-fitted** with the operator's own estimator from the archived
history entries of the same config hash created before that run — the value the solver
actually saw; fixed-topology runs get no α, exactly as on the cluster. What does not
replay: time series shapes (everything is pushed "now").

For the real time series, **snapshot the cluster's Prometheus before teardown**:

```sh
make prometheus-snapshot               # → results/prometheus-snapshots/<name>/ (TSDB blocks)
# later, offline:
cp -r ../results/prometheus-snapshots/<name>/* ../example/local-grafana/data/prometheus/
make replay-up                         # Prometheus serves the blocks with original timestamps
```

Add `make prometheus-snapshot` to the end-of-campaign checklist below; it needs the
Prometheus pod and takes seconds. The dashboard JSON is mounted from the repo, so panel
edits are tested on the local stack first and then pushed with `kubectl apply -k config/grafana`.

## 8. End of session

```sh
kubectl get dj -A                       # nothing Running/Provisioning
kubectl get nodes | grep dj-            # nothing
# Hyperstack console: Node groups = default only; Volumes: nothing attached to dead VMs
```

Before a campaign-ending teardown: `make prometheus-snapshot`, and make sure every run has
a `results/<RUN>/` directory (section 7 replays from them).

The base cluster (2 masters + 1–2 CPU workers), the NFS disk and the Prometheus volume bill
while they exist. Full teardown is README → Hyperstack *Teardown* (`make monitoring-uninstall`
first, then the NFS workload, then `terraform destroy`). Results live in `results/<RUN>/`
and in the history CRs. Both survive an operator redeploy. The history CRs live in the cluster, so a
cluster rebuild deletes them; the archive (`results/<RUN>/history.yaml`) survives and
`make restore-history` recreates them. Archive before any teardown.
