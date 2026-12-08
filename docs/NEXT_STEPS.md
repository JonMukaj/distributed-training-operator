# Next steps: experiments and thesis

Written 2026-11-29, updated 2026-12-02 after cluster day 2. The ordered checklist for finishing the measurements
and writing the thesis. Tick items as they are done and keep the **Status** line current; a fresh session reads this
file after `docs/PROJECT.md`. Commands run from `operator/` with `KUBECONFIG` set. Details: `EXPERIMENTS.md`
(runbook), `README.md` (setup), `docs/THESIS_STANDARD.md` (what the thesis must meet), `docs/SCALING_MODELS.md`
(the two models).

**Status 2026-12-08:** no cluster work since 2026-12-02. Operator `v3.7.0` is pushed, not deployed. The order
for the next cluster day is "Confirming the `bytes` model" in Part C, starting with C0. The status paragraph
below is from 2026-12-02; check whether that cluster still exists before relying on it.

**Status (update me):** cluster `distributed-training-1366e9` is up, kubeconfig
`example/infra/hyperstack/kubeconfig.yaml`, no job running, no `dj-` node group. Done on the cluster: obj-e1-smoke,
e2-n2 (cold copy kept as e2-n2-cold), e2-n5, e2-n7, e2-n2-rep, e3-n5, e3-n7, e1-n1-rep, dbc-n1. The first
obj-e2-mid attempt was aborted (it resolved to 7 nodes because the cold e2-n2 history entry had been restored; entry
deleted since); the second attempt failed at node-pool creation with Hyperstack "Cluster is reconciling" (the
previous node group was still being deleted). HEAD `63f994a` plus uncommitted work: docs, `EXPERIMENTS.md`,
`script/analysis/analyze.py`, `script/solver_whatif.py`, `results/`, `analysis_out/`. Next action: C3 below.

Decisions that this plan rests on (do not reopen without the user): Hyperstack only; one model (Pythia-410M); the
run matrix of `EXPERIMENTS.md` §1 and §1c; no training image after v2.8.0, also not for the bf16 "suspect" false
alarm (`EXPERIMENTS.md` §1, after the E3 table); variance from repeats only; E3 entries (including e3-n2) stay in
the history, they feed the network fit by design.

---

## Lessons from day 2 (read before touching the cluster)

- **Restore with `ONLY=`, never bare.** A bare `make restore-history` brought back the warm-up entry
  (e2-n1-warmup2), the cold e2-n2 and e4-n2. Delete what the plan excludes.
- **List the live history before every objective run** and put the list into that run's `notes.txt`:
  `kubectl get djh -o custom-columns='NAME:.metadata.name,N:.spec.nodes,T:.spec.trainingSeconds,INNER:.spec.innerSeconds,DTYPE:.spec.gradCommDtype,HASH:.metadata.labels.config-hash'`
- **Reproduce the pick offline first**, with exactly that list:
  `script/venv/bin/python ../script/solver_whatif.py --hash <prefix> --cost 1.08 --target <T> --only <live runs>`.
  The `--target` output now shows the communication-aware pick (the model the operator uses) next to Amdahl; on
  day 2 it reproduced the operator to the second once the live list was right.
- **After any node-group deletion wait until the console shows the cluster Active** before applying the next CR.
  Hyperstack answers "Cluster <id> is reconciling" (HTTP 400) meanwhile and the operator marks the CR Failed
  (no retry, `phases.go` setFailed). Recovery: `kubectl delete dj <name>`, wait, re-apply with the same pool name.
- **bf16 runs on the pushed v2.8.0 report `allreduce_timing_check: suspect`** (ratio near 0.5): false alarm, the
  timers are right, `analyze.py` rescues them. Do not rebuild the image.

## Part A. Before the cluster (done)
- [x] A3. Pre-flight in the repo.

## Part B. Cluster day 1 (done except the stock-dependent runs, moved to Part C)
- [x] B1 cluster created. [x] B2 netprobe 6.78 Gbit/s (`results/netprobe-baseline.txt`). [x] B3 warm-up
  `e2-n1-warmup2`. [x] B4 restore. [x] B5 `obj-e1-smoke` (ScalingModel = communication, picked 2).
- B6-B9 (10-node stock, `e2-n10`, `obj-e2-2pt`) → C6 below.

## Part C. Remaining cluster runs (day 3)

Done: [x] C1 `e2-n2` (cold copy renamed `e2-n2-cold`). [x] C2 `e2-n5`, `e2-n7`. [x] C5 `e2-n2-rep`.
[x] C7 `dbc-n1` (data-bound, 6.49 s data load per step). [x] C8 `e3-n5`, `e3-n7` (notes written; gain 1.41x and
1.50x, pre-registered threshold crossed, see `EXPERIMENTS.md` §1). [x] C9 `e1-n1-rep`.

Order: C3 first (needs only 6 nodes), then C4, C5; C6 and C7 when 10 nodes are in stock.

- [ ] **C3. `obj-e2-mid`** (6 nodes expected).
  1. Console: cluster Active, no `dj-` node group left; `kubectl get dj` shows no obj-e2-mid CR (delete a Failed one).
  2. Live history must be exactly these 16 runs: E1 `e1-n1-b16 e1-n2-b16 e1-n5-b16 e1-n7-b16 e1-n10-b16 e1-n1-rep
     obj-e1-smoke`; E2 `e2-n1 e2-n2 e2-n2-rep e2-n5 e2-n7`; E3 `e3-n2 e3-n5 e3-n7`; `dbc-n1`. Commands (repo root,
     `export KUBECONFIG=$PWD/example/infra/hyperstack/kubeconfig.yaml`):

     ```sh
     # a) what is live now
     kubectl get djh -o custom-columns='NAME:.metadata.name,N:.spec.nodes,T:.spec.trainingSeconds,INNER:.spec.innerSeconds,DTYPE:.spec.gradCommDtype,HASH:.metadata.labels.config-hash'
     # b) state on 2026-12-02 evening: two extras to delete (warm-up entry = the e2-n1 with T=574; dropped E4 run)
     kubectl delete djh djh-e2-n1-pythia410m-jksq8 djh-e4-n2-pythia410m-ccxwd
     # c) only if the list is otherwise wrong: wipe and recreate from the archives (dry run first, read the list)
     kubectl delete djh --all
     make -C operator restore-history DRY=1 ONLY="e1-n1-b16 e1-n2-b16 e1-n5-b16 e1-n7-b16 e1-n10-b16 e1-n1-rep obj-e1-smoke e2-n1 e2-n2 e2-n2-rep e2-n5 e2-n7 e3-n2 e3-n5 e3-n7 dbc-n1"
     make -C operator restore-history ONLY="e1-n1-b16 e1-n2-b16 e1-n5-b16 e1-n7-b16 e1-n10-b16 e1-n1-rep obj-e1-smoke e2-n1 e2-n2 e2-n2-rep e2-n5 e2-n7 e3-n2 e3-n5 e3-n7 dbc-n1"
     # d) check again with a): 16 entries, one e2-n1 (T=468), no T=574, no T=689, no e4-n2
     ```
  3. Offline check with that list (repo root). Expected: communication model picks n=6, 5m48s, about $1.43;
     Amdahl 5 at 5m59s. If the communication pick is not 6, stop and compare the live list with step 2.

     ```sh
     script/venv/bin/python script/solver_whatif.py --hash 72e562ceac0c --cost 1.08 --target 6m \
       --only e1-n1-b16 e1-n2-b16 e1-n5-b16 e1-n7-b16 e1-n10-b16 e1-n1-rep obj-e1-smoke \
              e2-n1 e2-n2 e2-n2-rep e2-n5 e2-n7 e3-n2 e3-n5 e3-n7 dbc-n1
     ```
  4. `results/obj-e2-mid/notes.txt` before applying: target, both predictions, the live list, the fitted parameters
     line (`comm-aware: c=… L=… B=… serial(>1)=…`), and the two failed attempts of 2026-12-02 with their causes.
  5. Sample CR: `targetTime: "6m"`, `maxNodes: 10`, image v2.8.0; pool name free (`dj-oe2-mid` or `dj-oe2-mid1`,
     whichever has no leftover node group). `make run-experiment EXP=obj-e2-mid`.
  6. Within the first minute: `ScalingModel` event says `communication`, `status.resolvedTopology.nodes` is 6.
     Archive as `obj-e2-mid`; `make gpu-metrics RUN=obj-e2-mid`; `make runlog`.
- [ ] **C4. `man-e2-n2`** (manual baseline, `EXPERIMENTS.md` §1c; 2 nodes). Template: `kubectl get pytorchjob
  <name> -o yaml` from C3 while it runs, or rebuild from `results/e2-n2/cr.yaml`. Node group by hand in the console
  (name without `dj-`), bare PyTorchJob with owner references and operator labels removed, results via `kubectl cp`,
  node group deleted by hand, NotReady Node objects deleted. Timestamp every step, count commands and console
  actions; `notes.txt` + `all_results.json` + `transfer_profile.json` into `results/man-e2-n2/`. Writes no history.
- [ ] **C5. Notes catch-up:** `results/e2-n2/notes.txt`: serial time 210 s (trainingSeconds 669 vs inner 459)
  against about 95 s for e2-n2-rep/e2-n5/e2-n7, cause not identified; inner loop and profile valid.
- [ ] **Confirming the `bytes` model (added 2026-12-08; predictions in `EXPERIMENTS.md` §1).** Order on the
  cluster, after C0 (listed below this item):
  1. Restore history with `ONLY=` (the 16-run list of C3 minus `e2-n2`, which is being redone); list it.
  2. `nccl-scale-n2` (cheap; checks the probe and the log capture): `kubectl apply -f
     script/nccl-probe/nccl-scale-n2.yaml`, follow the master log into `results/nccl-scale-n2/master.log`
     (command in C6a), check for `SCALEPROBE` lines and the TUNING lines, delete the CR, wait for the cluster to
     be Active. Then `kubectl get djh`: delete any entry a probe CR produced.
  3. `e2-n2` redo (C5a). Check: inner loop near 7m31s, serial time near 95 s.
  4. `nccl-scale-n5`, `nccl-scale-n7` (same handling as step 2).
  5. `obj-e2-mid` (C3; the sample now sets `scalingModel: bytes`). Offline first:
     `script/solver_whatif.py --hash 72e562ceac0c --cost 1.08 --target 6m --model bytes --only <live list>`;
     the `ScalingModel` event must say `bytes` and the pick must match (6 expected).
  6. When 10 nodes are in stock: `e1-n10-rep`, `e3-n10`, `nccl-scale-n10`, then `e2-n10` and the rest of C6. Save
     the master log of each.
  7. If budget remains: one repeat each of `e1-n5`, `e1-n7` (the growth term rests on single runs there).
  8. Offline afterwards: `make analyze`, then compare with the prediction tables; write the outcome under
     them in `EXPERIMENTS.md` with the rule stated there, whichever way it falls.
- [ ] **C0 (added 2026-12-08, before any further run). Deploy operator `v3.7.0`.** Built and pushed 2026-12-08
  (digest `sha256:a7a4c546...`, `config/manager/kustomization.yaml` pins it); nothing is deployed yet. From
  `operator/` with `KUBECONFIG` set:
  1. `make install` (CRDs: new status fields `poolTeardown`, `jobSubmittedAt`; `scalingModel` accepts `bytes`;
     spec is immutable).
  2. `make hs-deploy` (no build, no CR).
  3. Check the image: `kubectl -n distributed-training-system get deploy -o jsonpath='{..image}'` shows `v3.7.0`.
  4. Check the CRD: `kubectl get crd distributedtrainings.training.distributedtraining.io -o yaml | grep -c poolTeardown`
     prints 1 or more.
  Behaviour that changed: a Failed job deletes its own pool (`kubectl delete dj` is still needed before
  re-applying the same CR name); a job whose pods have not started 30 min after submission fails
  (`--job-start-timeout`); spec edits are rejected, so delete and re-apply to change a CR.
- [ ] **C5a (added 2026-12-08). Redo `e2-n2`** (user decision): the archived run has 210 s of serial time
  against about 95 s in `e2-n2-rep`. Before archiving the new run, move the current `results/e2-n2` to
  `results/e2-n2-cold2` (names ending in `-cold` or `-cold<digit>` are listed but feed no baseline or fit) and
  delete its live history entry (T = 669 s).
- [ ] **C6a (added 2026-12-08). Save the NCCL log of every remaining 10-node run.** Pod logs are not archived and
  the pods go with the nodes, so follow the master while it runs (label names as Kubeflow v1.7 sets them; check
  with `kubectl get pod --show-labels` once):
  `kubectl logs -f -l training.kubeflow.org/job-name=<CR>,training.kubeflow.org/replica-type=master > results/<RUN>/master.log`.
  `e3-n10` now sets `NCCL_DEBUG_SUBSYS=TUNING` (as `e2-n10` already did). The line to look for is
  `<bytes> Bytes -> Algo <0 Tree|1 Ring> proto ...` at the 32 MiB bucket size: the ring cost model and the
  `2(n-1)/n` byte convention are assumed above two nodes, never observed.
- [ ] **C6. When 10 `n3-A100x1-spot` nodes are in stock** (console check first), in this order:
  1. Delete the live E2 entries e2-n2, e2-n2-rep, e2-n5, e2-n7 (keep e2-n1). Record the list.
  2. `e2-n10` (naive baseline). Archive, gpu-metrics, runlog. `GPUMissing` event = failed fast: note the node, re-apply.
  3. `obj-e2-2pt`: offline `--subset 1,10 --target <T>` on the E2 hash with the live list; notes before applying;
     verify `resolvedTopology` and the `Solver`/`ScalingModel` events are in the archived `cr.yaml`.
  4. `make restore-history ONLY="e2-n2 e2-n5 e2-n7 e2-n2-rep" DRY=1`, then without `DRY`. Check the list.
  5. `obj-e2-tight` (expect pick 10): target from the offline tool with the live list; notes first.
  6. `e3-n10` (compare with the prediction table the same day, `notes.txt` like e3-n5/e3-n7) and `e1-n10-rep`.
  Fallback if stock never returns: run `obj-e2-tight` with `maxNodes: 7` (user's call; costs the two-point
  prediction and the naive baseline at 10).
- [ ] **C7. Before teardown:** every run has `results/<RUN>/` with `cr.yaml`, `history.yaml`,
  `transfer_profile.json`, `all_results.json`, `gpu_metrics.json`; `make runlog`; `make prometheus-snapshot`;
  `make analyze NETPROBE_GBIT=6.78`; look at every figure. Then `make monitoring-uninstall` and `terraform destroy`.
- [ ] **C8. Commit** `results/`, `analysis_out/`, notes, scripts and docs (ask first; stage by name).

End of each cluster day: `kubectl get dj -A`, `kubectl get nodes | grep dj-`, console node groups = `default` only.

## Part D. Analysis (no cluster)

**Done 2026-12-08 (uncommitted), from the review:** `analyze.py` duration formatter fixed (299.6 s printed as
4m00s; two cells of `model_loo` were wrong); warm-up runs (`-warmup`, `-warmup2`) are no longer loaded and
`*-cold` runs are listed as kind `cold` but feed no baseline, variance or model fit (`solver_whatif.py`,
`analyze.py`, `restore_history.py`); new table `model_compare` and `solver_whatif.py --hash <h> --compare`: five
models, leave-one-node-count-out, both clocks. **D2 is answered by that table:** the per-hop term is not
supported, and Amdahl fitted on multi-node runs only is the best model on E1 (1.7 % wall). See the fxwarning
under Table `tab:model-compare` in `06_transfer_analysis.tex`. Still open in D1: `e2-n2` (210 s serial) inflates
the E2 2-node wall mean; decide whether it is a cold run.

- [ ] **D1.** `make analyze NETPROBE_GBIT=6.78`; check `tables.md`: `solver_live` (live predictions + smoke),
  `solver_loo` and `model_loo` for E1, E2 **and** E3, `variance` (E1 n=1, 2; E2 n=1, 2; E1 n=10 after C6),
  `cost_vs_naive` (vs `e2-n10`), `bottleneck` including `dbc-n1` as data-bound, E3 vs the pre-registered prediction.
- [ ] **D2.** Three-model comparison for chapter 6.6: Amdahl, latency + bandwidth, and bandwidth-only with
  n-dependent effective bandwidth, on E1, E2 and E3 together (`solver_whatif.py --loo`, `fig_scaling_models`). E3
  showed the AllReduce time scaling with the bytes at 5 and 7 nodes (`results/e3-n*/notes.txt`): the fitted per-hop
  latency is not a fixed cost. This is the chapter-6 headline next to the solver result.
- [ ] **D3.** Lifecycle table for 5.5: provisioning/collection/teardown distribution over all runs; `man-e2-n2` row.
- [ ] **D4.** Every number in `docs/PROJECT.md` §6 refreshed from the new tables; findings list §8 updated (add the
  E3 result and the restore/history lesson).
- [ ] **D5.** Figures checked by eye for label collisions and axis ranges; PDF versions regenerated.

Nits for one sweep later (not blocking): `analyze.py` names the dbc-n1 series by hash prefix (label is not e1/e2);
`restore_history.py` and `analyze.py` skip only directories ending in `-warmup`, not `-warmup2`; operator could
retry node-pool creation on Hyperstack "reconciling" instead of failing the CR.

## Part E. Writing (start chapters 3 and 4 now; the rest after Part D)

Target ~80 pages; structure and page budget in `docs/PROJECT.md` §9; format in `docs/THESIS_STANDARD.md` §5.

- [x] **E1. Skeleton** (2026-12-07, `/home/jmukaj/Semester5/thesis`, UniVie template; `python3 tools/sync_results.py`
  copies figures/tables after `make analyze`; `latexmk -pdf main.tex`). In LaTeX: chapters, front matter (abstract, Kurzfassung placeholders, lists of tables/figures/
  listings, acronyms), appendices A (code link to a tag), B (CRs, profile schema, raw results), C (AI tool usage
  table: keep a running log from now on of what AI tools were used for).
- [x] **E2. Chapter 3, the operator** (drafted and revised 2026-12-08, 22 pages with floats. By the user's decision it
  contains no GKE campaign, no operator version history and no list of weaknesses; those are parked in a note in
  §5.7. Open notes: the two LoRA runs for the clock finding, line counts, the worked-example table to regenerate
  after the e2-n2 redo, and the bytes-model paragraph to update after the 10-node runs). Original brief (~20 pp): from `docs/PROJECT.md` §5, `operator/plan.md`, `feature.md`,
  `AGENTS.md`, findings 1, 4, 8, 9. Argue design and trade-offs; GKE in half a page as provider-abstraction evidence,
  Spark one paragraph. Two or three short listings (CRD excerpt, solver core, comm hook).
- [x] **E3. Chapter 4, transfer instrumentation** (drafted 2026-12-08, 11 pages; one open note: add the 10-node
  runs and the e2-n2 redo to the probe-ratio table). Original brief (~12 pp): comm hook and CUDA events, byte convention, data-load
  timer, NFS counters, profile schema, collector and classifier; validation (findings 3, 10; §6.4 table; the bf16
  probe-check false alarm as an honest instrumentation note).
- [ ] **E4. Chapter 2, background and related work** (~15-18 pp): verify every candidate in `docs/THESIS_STANDARD.md`
  §4 first; sections: operators; DDP and ring AllReduce with the α-β model; Amdahl, Gustafson, Karp-Flatt; data
  movement; schedulers and predictors; the gap.
- [ ] **E5. Chapter 5, operator evaluation** (§5.1 drafted 2026-12-08: environment, workload, series, metrics;
  open: Kubernetes and driver versions, image digests, where iperf3 was measured, images and clusters per run.
  §5.2-5.6 wait for the objective runs and e2-n10; §5.7 holds parked notes). Original brief (~10 pp): 5.1 setup and metric definitions (every quantity defined once,
  exact versions); 5.2 solver accuracy (live + LOO, two-point vs five-point); 5.3 topology selection (mid run =
  interpolation to an unmeasured count); 5.4 cost vs naive; 5.5 lifecycle incl. manual baseline; 5.6 provider
  findings (stock, reconciling lock, spot); 5.7 threats to validity.
- [x] **E6. Chapter 6, transfer analysis** (drafted 2026-12-08 from the archived runs, 14 pages with 5 figures
  and 6 tables; six notes mark what the pending runs change: the e2-n2 redo, e2-n10, e1-n10-rep, e3-n10, the
  node-scaling probe and the NCCL algorithm above two nodes). Original brief (~10 pp): scaling, AllReduce bytes and bandwidth, data loading (E2 vs E1,
  `dbc-n1`), α vs share and the three-model comparison, bottleneck table, bf16 intervention (E3 vs prediction).
- [ ] **E7. Chapters 1 and 7, abstract, Kurzfassung.** (2026-12-08: Chapter 1 drafted in full, and the
  limitations and future work of Chapter 7. Open: the answers to the research questions in §7.1, the abstract and
  the Kurzfassung, and the claim paragraph of Chapter 1 after the ten-node runs.) Original brief: One question in one sentence in the introduction; limitations
  central in the conclusion (five node counts, repeats only at 1, 2, 10; one provider/region/GPU; no InfiniBand;
  AllReduce time an upper bound; 10-node bandwidth drop unexplained; latency term rejected by E3).
- [ ] **E8. Appendix C** (2026-12-08: Appendices A, B and C drafted; A needs the repository URL, tag and image
  digests; C is a draft declaration the author must check line by line and extend to earlier phases.) Original:
  **Appendix C** filled from the running log; code tagged (`git tag thesis-final`) and linked in Appendix A.