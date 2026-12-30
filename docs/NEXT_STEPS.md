# Next experiments to run

Rewritten 2026-12-26. This file holds only the cluster runs that are still to do: campaign 2, seventeen runs at 7
nodes or fewer. Why these runs, the predictions and the rules for reading the outcome are in `EXPERIMENTS.md`
§1d. The earlier version of this file (analysis and writing checklists, the 10-node plan) is in git:
`git show HEAD:docs/NEXT_STEPS.md`.

**Status 2026-12-30:** 16 runs of campaign 2 are archived. **Still to run: `e7-n7` (#13) and `e5-n7-rep` (#9)**; `e5-n6` was not made.
After each: archive, `make runlog`, `make analyze`, `python3 tools/sync_results.py` in the thesis, then the list in
the note of thesis Section 5.1.3.
Outcome against the recorded predictions: `EXPERIMENTS.md` §1d, "Outcome". Thesis chapters 5 to 7, the abstract
and the analysis output are updated to the 34 runs. The checkboxes below were not ticked run by run.

Estimate for everything below: about 6.8 h of cluster time and $28, plus $2 for the optional last run.
Commands run from `operator/` with `KUBECONFIG` set, unless a line says "repo root".

---

## 1. Before the cluster

- [ ] Read the draft CRs (`operator/config/samples/training_v1_distributedtraining_hyperstack_c2.yaml`) and
  `EXPERIMENTS.md` §1d.
- [ ] Commit `EXPERIMENTS.md`, the CR file, `operator/Makefile` and `script/solver_whatif.py`. The commit date
  shows that the predictions are older than the runs.

## 2. Cluster, operator, history

- [ ] New cluster (`README.md`, *Development and Deployment on Hyperstack*).
- [ ] Deploy operator `v3.7.1` (digest `sha256:3410980a...`, pinned in `config/manager/kustomization.yaml`):
  1. `make install` (CRDs: `scalingModel` accepts `bytes`).
  2. `make hs-deploy` (no build, no CR).
  3. `kubectl -n distributed-training-system get deploy -o jsonpath='{..image}'` shows `v3.7.1`.
- [ ] `EXPERIMENTS.md` §0 checks: storage Bound, monitoring up, costs ConfigMap has `n3-A100x1-spot: 1.08`, only
  the `default` node group in the console.
- [ ] History: `make restore-history DRY=1`, read the list, then `make restore-history`. Expected: 17 entries,
  13 of them multi-node. Check with
  `kubectl get djh -o custom-columns='NAME:.metadata.name,N:.spec.nodes,T:.spec.trainingSeconds,INNER:.spec.innerSeconds,DTYPE:.spec.gradCommDtype,HASH:.metadata.labels.config-hash'`
  and keep the output.

## 3. Every run

```sh
make run-experiment EXP=<label>                         # applies exactly one CR
make hs-watch                                           # Pending → Provisioning → Ready → Running → Collecting → Succeeded
# verify: EXPERIMENTS.md §3
make hs-archive-results CR=<CR name> RUN=<label>        # before the next run starts
make gpu-metrics RUN=<label>                            # needs the Prometheus port-forward
make runlog
kubectl get nodes | grep dj-                            # nothing; console: only `default`, cluster Active
```

- Archive before the next run: the offline tool reads `results/`, and it must match the history on the cluster.
- Wait until the console shows the cluster **Active** after a node group is deleted. Otherwise Hyperstack answers
  "Cluster is reconciling" and the CR fails. Recovery: `kubectl delete dj <name>`, wait, apply again.
- The spec of a CR cannot be edited once applied: delete and apply again to change it.
- A `GPUMissing` event means the run failed fast on a node without a GPU: note the node, apply again.
- bf16 runs report `allreduce_timing_check: suspect` with a ratio near 0.5. False alarm on image `v2.8.0`.
- The pick of an objective run is the result. Do not repeat a run to get the expected node count.

## 4. Block 1: Pythia-410M, long job (estimate 4.8 h, $21)

107,520 blocks of WikiText-103. Run in this order.

| # | Done | Label | CR name | Nodes | Predicted training time | Before or after the run |
|---|---|---|---|---|---|---|
| 0 | [ ] | `e5-n1-warmup` | `e5-n1-pythia410m-warmup` | 1 | about 5 min | not a measurement; archive as `e5-n1-warmup` |
| 1 | [ ] | `e5-n1` | `e5-n1-pythia410m` | 1 | 22m15s | calibration run |
| 2 | [ ] | `obj-e5-cold` | `obj-e5-cold` | solver, expected 3 | 18m21s | set the target first (step 6) |
| 3 | [ ] | `e5-n7` | `e5-n7-pythia410m` | 7 | 11m41s | |
| 4 | [ ] | `e6-n7` | `e6-n7-pythia410m` | 7, bf16 | 8m13s | directly after #3 |
| 5 | [ ] | `e5-n2` | `e5-n2-pythia410m` | 2 | 24m12s | |
| 6 | [ ] | `obj-e5-warm` | `obj-e5-warm` | solver, expected 4 | 15m26s | set the target first (step 6) |
| 7 | [ ] | `e6-n4` | `e6-n4-pythia410m` | 4, bf16 | 11m16s | |
| 8 | [ ] | `e5-n4` | `e5-n4-pythia410m` | 4 | 15m26s | after #6, so it cannot change that run's history |
| 9 | [ ] | `e5-n7-rep` | `e5-n7-rep-pythia410m` | 7 | 11m41s | |
| 9a | [ ] | `e5-n5` | `e5-n5-pythia410m` | 5 | 13m41s | completes the curve from 1 to 7; first to drop if the day runs short |
| 9b | [ ] | `e5-n6` | `e5-n6-pythia410m` | 6 | 12m31s | same |

## 5. Block 2: Pythia-1B (estimate 2.0 h, $7; optional run $2 more)

71,680 blocks of WikiText-103. Can run on another cluster day: then repeat step 2 first.

| # | Done | Label | CR name | Nodes | Predicted training time | Before or after the run |
|---|---|---|---|---|---|---|
| 10 | [ ] | `e7-n1-warmup` | `e7-n1-pythia1b-warmup` | 1 | about 6 min | read peak GPU memory (estimate 35 to 40 GB) and compute per step (estimate 6 to 8 s). Out of memory: fallback in the CR header |
| 11 | [ ] | `e7-n1` | `e7-n1-pythia1b` | 1 | about 34 min | calibration run. Afterwards write the inner-loop predictions for the measured compute time into `results/e7-n1/notes.txt` (formula in §1d) |
| 12 | [ ] | `obj-e7-cold` | `obj-e7-cold` | solver, expected 4 | about 24 min | set the target first (step 6) |
| 13 | [ ] | `e7-n7` | `e7-n7-pythia1b` | 7 | about 18 min | |
| 14 | [ ] | `e8-n4` (optional) | `e8-n4-pythia1b` | 4, bf16 | about 17 min | set `nodes` to the count #12 picked, if it was not 4 |

## 6. Setting the target of an objective run

One rule: the target is the midpoint between the expected measured time at the intended count and the solver's
estimate at the next smaller count, rounded down to 30 s, and below the measured 1-node time. For the two cold
runs the expected measured time is the solver's estimate plus 75 s.

| Run | After | Command (repo root) | Provisional target |
|---|---|---|---|
| `obj-e5-cold` | `e5-n1` is archived | `script/venv/bin/python script/solver_whatif.py --hash 95db3bd39c46 --model bytes --max-nodes 7 --cost 1.08 --target 20m30s` | 20m30s |
| `obj-e5-warm` | `e5-n2` is archived | same, `--target 16m30s` | 16m30s |
| `obj-e7-cold` | `e7-n1` is archived | same with `--hash 8d4069ee37dd --target <T>` | 25m30s if compute is 7.2 s per step |

1. Run the command and read the estimates per node count.
2. Apply the rule. If the target changes, edit `targetTime` in the CR file.
3. Write target, pick and estimate into `results/<label>/notes.txt`, together with the live history list.
4. Apply the CR. In the first minute check that the `ScalingModel` event says `bytes` and that
   `status.resolvedTopology.nodes` is the pick from step 1.
5. After the run add the pick and the estimate from the `Solver` event to the notes.

## 7. After the last run of a day

- [ ] Every run has `results/<label>/` with `cr.yaml`, `history.yaml`, `transfer_profile.json`,
  `all_results.json` and `gpu_metrics.json`; `make runlog`.
- [ ] Compare the day's runs with the prediction tables of `EXPERIMENTS.md` §1d and write the outcome under them,
  with the rules fixed there, whichever way it falls.
- [ ] `make prometheus-snapshot`, then `make monitoring-uninstall` and `terraform destroy`.
- [ ] `kubectl get dj -A` and the console show nothing left before the destroy.
