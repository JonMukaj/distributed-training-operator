# Next steps: experiments and thesis

Written 2026-11-29. The ordered checklist for finishing the measurements and writing the thesis. Tick items as
they are done and keep the **Status** line current; a fresh session reads this file after `docs/PROJECT.md`.
Commands run from `operator/` with `KUBECONFIG` set. Details: `EXPERIMENTS.md` (runbook), `README.md` (setup),
`docs/THESIS_STANDARD.md` (what the thesis must meet), `docs/SCALING_MODELS.md` (the two models).

**Status (update me):** cluster destroyed; images operator v3.6.0 and training v2.8.0 pushed; HEAD `63f994a` plus
uncommitted doc edits; advisor note drafted, not sent. Next action: A1.

Decisions that this plan rests on (do not reopen without the user): Hyperstack only; one model (Pythia-410M); the
run matrix of `EXPERIMENTS.md` §1 and §1c; no training image after v2.8.0; variance from repeats only.

---

## Part A. Before the cluster
- [X ] **A3. Pre-flight in the repo:** `operator/config/manager/kustomization.yaml` pins `v3.6.0`; every non-E1 CR in
  the sample file uses `gpu-fine-tuner-hf:v2.8.0`; both tags visible on Docker Hub; `HYPERSTACK_API_KEY` exported.

## Part B. Cluster day 1: bring-up, smoke test, start of E2

- [ ] **B1. Create the cluster** (`README.md` → Bootstrap): `IMG=<operator image:tag> script/hyperstack-bootstrap.sh`;
  then write the kubeconfig and `export KUBECONFIG`. Update `HYPERSTACK_CLUSTER_ID` in the overlay if the script did
  not (`make hs-configure`). Apply the machine-costs ConfigMap.
- [ ] **B2. Pre-flight table** of `EXPERIMENTS.md` §0: operator image, storage Bound, monitoring Running, Prometheus
  target UP, costs ConfigMap, no leftover node groups. `make netprobe` on the base workers; write the Gbit/s into
  `results/netprobe-<date>.txt` (used by `make analyze NETPROBE_GBIT=`).
- [ ] **B3. Warm-up:** `make run-experiment EXP=e2-n1` → archive as `RUN=e2-n1-warmup2` → delete its history entry
  (`kubectl get distributedtraininghistories`, delete the newest). Not a measurement.
- [ ] **B4. Restore history:** `make restore-history ONLY="e2-n1 e1-n1-b16 e1-n2-b16 e1-n5-b16 e1-n7-b16 e1-n10-b16"`.
  Check: E2 hash holds n=1 only; E1 hash holds 1, 2, 5, 7, 10 with per-step fields
  (`kubectl get djh -o custom-columns=...` as in §3).
- [ ] **B5. `obj-e1-smoke`** (`EXPERIMENTS.md` §1c). Gate: `ScalingModel` event says `communication`. If `amdahl`,
  stop, read the reason in the event (`docs/SCALING_MODELS.md` §3), fix, delete the run's history entry, rerun.
  Archive as `obj-e1-smoke`; `make gpu-metrics RUN=obj-e1-smoke`; `make runlog`.
- [ ] **B6. Stock check** in the console for ten `n3-A100x1-spot` nodes.
- [ ] **B7. `e2-n10`** (naive baseline). Archive, gpu-metrics, runlog. A `GPUMissing` event means the run failed fast:
  note the node in `notes.txt`, re-apply.
- [ ] **B8. `obj-e2-2pt`:** first `python3 ../script/solver_whatif.py --hash <e2 hash> --subset 1,10 --target <T>`; write
  target, predicted time and cost into `results/obj-e2-2pt/notes.txt` **before** applying; then run, archive,
  runlog. Verify `status.resolvedTopology` and the `Solver`/`ScalingModel` events are in the archived `cr.yaml`.
- [ ] **B9. End of day:** `kubectl get dj -A`, `kubectl get nodes | grep dj-`, console node groups = `default` only.

## Part C. Cluster day 2: rest of E2, objective runs, repeats, E3, control

Order matters up to C6 (it fixes the history each objective run sees). After C6 any order.

- [ ] **C1.** Rename `results/e2-n2` → `results/e2-n2-cold` (keep; its inner loop and profile are valid). Run `e2-n2`.
- [ ] **C2.** `e2-n5`, then `e2-n7`. History now holds all five E2 node counts.
- [ ] **C3.** `obj-e2-tight` (expect pick 10) and **C4.** `obj-e2-mid` (an unmeasured count): set each `targetTime` with
  `solver_whatif.py --hash <e2 hash> --target <T>` and record the prediction first.
- [ ] **C5.** `e2-n2-rep` (variance; replaces the cold `e2-n2` wall clock in the history). While it runs:
  `kubectl get pytorchjob <name> -o yaml > results/man-e2-n2/pytorchjob-template.yaml` for C6.
- [ ] **C6. `man-e2-n2`** (manual baseline, `EXPERIMENTS.md` §1c): node group by hand in the console (name without
  `dj-`), bare PyTorchJob from the saved template with owner references and operator labels removed, results via
  `kubectl cp`, node group deleted by hand, NotReady Node objects deleted. Timestamp every step; count commands and
  console actions; `notes.txt` + `all_results.json` + `transfer_profile.json` into `results/man-e2-n2/`.
- [ ] **C7.** `dbc-n1` (data-bound control). Gate: profile data load ≈ 6.4 s per step, class `data-bound`.
- [ ] **C8.** `e3-n5`, `e3-n7`, `e3-n10` (bf16). Compare each with the prediction table in `EXPERIMENTS.md` §1 the same
  day; write the comparison into `notes.txt`.
- [ ] **C9.** `e1-n1-rep`, `e1-n10-rep`.
- [ ] **C10. Before teardown:** every run has `results/<RUN>/` with `cr.yaml`, `history.yaml`, `transfer_profile.json`,
  `all_results.json`, `gpu_metrics.json`; `make runlog`; `make prometheus-snapshot`; `make analyze
  NETPROBE_GBIT=<B2 value>`; look at every figure. Then `make monitoring-uninstall` and `terraform destroy`.
- [ ] **C11. Commit** `results/`, `analysis_out/`, notes.

If stock or budget cuts the day short, the priority order is: C1-C5 (chapter 5 depends on them), C8, C6, C7, C9.

## Part D. Analysis (no cluster)

- [ ] **D1.** `make analyze`; check `tables.md`: `solver_live` (4 live predictions + smoke), `solver_loo` and
  `model_loo` for E1 **and** E2, `variance` (E1 n=1, 2, 10; E2 n=2), `cost_vs_naive` (vs `e2-n10`), `bottleneck`
  including `dbc-n1` as data-bound, E3 vs the pre-registered prediction.
- [ ] **D2.** Three-model comparison for chapter 6.6: Amdahl, bandwidth-only, latency + bandwidth, with parameter
  counts, on E1 and E2 (`solver_whatif.py --loo`, `fig_scaling_models`). Extend the figure to E2 if it is E1-only.
- [ ] **D3.** Lifecycle table for 5.5: provisioning/collection/teardown distribution over all runs; `man-e2-n2` row.
- [ ] **D4.** Every number in `docs/PROJECT.md` §6 refreshed from the new tables; findings list §8 updated.
- [ ] **D5.** Figures checked by eye for label collisions and axis ranges; PDF versions regenerated.

## Part E. Writing (start chapters 3 and 4 now; the rest after Part D)

Target ~80 pages; structure and page budget in `docs/PROJECT.md` §9; format in `docs/THESIS_STANDARD.md` §5.

- [ ] **E1. Skeleton** in LaTeX: chapters, front matter (abstract, Kurzfassung placeholders, lists of tables/figures/
  listings, acronyms), appendices A (code link to a tag), B (CRs, profile schema, raw results), C (AI tool usage
  table: keep a running log from now on of what AI tools were used for).
- [ ] **E2. Chapter 3, the operator** (~20 pp): from `docs/PROJECT.md` §5, `operator/plan.md`, `feature.md`,
  `AGENTS.md`, findings 1, 4, 8, 9. Argue design and trade-offs; GKE in half a page as provider-abstraction evidence,
  Spark one paragraph. Two or three short listings (CRD excerpt, solver core, comm hook).
- [ ] **E3. Chapter 4, transfer instrumentation** (~12 pp): comm hook and CUDA events, byte convention, data-load
  timer, NFS counters, profile schema, collector and classifier; validation (findings 3, 10; §6.4 table).
- [ ] **E4. Chapter 2, background and related work** (~15-18 pp): verify every candidate in `docs/THESIS_STANDARD.md`
  §4 first; sections: operators; DDP and ring AllReduce with the α-β model; Amdahl, Gustafson, Karp-Flatt; data
  movement; schedulers and predictors; the gap.
- [ ] **E5. Chapter 5, operator evaluation** (~10 pp): 5.1 setup and metric definitions (every quantity defined once,
  exact versions); 5.2 solver accuracy (live + LOO, two-point vs five-point); 5.3 topology selection; 5.4 cost vs
  naive; 5.5 lifecycle incl. manual baseline; 5.6 provider findings; 5.7 threats to validity.
- [ ] **E6. Chapter 6, transfer analysis** (~10 pp): scaling, AllReduce bytes and bandwidth, data loading (E2 vs E1,
  `dbc-n1`), α vs share and the three-model comparison, bottleneck table, bf16 intervention.
- [ ] **E7. Chapters 1 and 7, abstract, Kurzfassung.** One question in one sentence in the introduction; limitations
  central in the conclusion (five node counts, repeats only at 1, 2, 10; one provider/region/GPU; no InfiniBand;
  AllReduce time an upper bound; 10-node bandwidth drop unexplained).
- [ ] **E8. Appendix C** filled from the running log; code tagged (`git tag thesis-final`) and linked in Appendix A.
- [ ] **E9. Advisor review rounds**; keep the answers in `docs/PROJECT.md` §2.

## Working agreements (from `docs/PROJECT.md` §10)

Never touch a live cluster unless the user says so; the user builds and pushes images; do not commit unless
asked; GPU runs cost money (`hs-reset-cr`, `hs-rebuild`, `hs-apply-config` start the paid sample CR).
