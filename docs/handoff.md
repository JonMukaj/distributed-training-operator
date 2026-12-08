# Handoff: thesis literature review (Chapter 2), 2026-12-07

## Goal

Help the user with the literature review for Chapter 2 of the thesis.

- Triage every entry in `docs/references.md`: check it exists, check it's accessible, rate its relevance.
- Then read **one paper at a time** and write a short report per paper covering:
  - the main points;
  - what it does that the operator also does;
  - the operator's advantage, or the paper's limitation.
- Reports go in `/home/jmukaj/Semester5/review/`.

## Working rules the user set (keep following them)

- **Be very conservative.** Don't extrapolate beyond what the paper says, and don't draw overconfident
  conclusions.
  - Label every inference of your own as such ("my analysis", "my reading").
  - Quote the paper when possible, with section and page.
- **Ask the user before each reading task.** One paper per confirmation.
- **Sources:** the Consensus MCP isn't available. Use open-access full text, fetched with curl and converted with
  `pdftotext`. Put PDFs and text in the session scratchpad, which doesn't survive a session; re-download as needed.
- **Report format** (keep it consistent with reports 01-12):
  - Source (citation, which version was read, caveats)
  - Main points (as stated)
  - What it gives the thesis
  - What it does that the operator also does
  - Where the operator differs or the paper is limited
  - Things to check
  - Uncertain or not checked
- **After each report:**
  - add a "Full read done" note to that paper's entry in `00_relevance_triage.md`;
  - reply briefly to the user (changes only);
  - ask before the next paper.
- **Global CLAUDE.md rules:** explicit `model` on Agent calls, no commits or staging without permission, short
  status replies.

## Context decisions (from the user)

- **No Volcano** in the setup.
- **Kubeflow Training Operator v1.7.0** (`script/hyperstack-bootstrap.sh` line 143).
- The operator does per-job right-sizing; it is not a multi-tenant scheduler.

## Files created or changed

**Review folder** (outside the repo, not under git): `/home/jmukaj/Semester5/review/`
- `00_relevance_triage.md`: 55 entries, all verified as existing; 21 rated High. Updated after every full read.
- Paper reports:
  - `01_venkataraman2016_ernest.md`
  - `02_qiao2021_pollux.md`
  - `03_li2020_pytorch-ddp.md`
  - `04_thakur2005_mpich-collectives.md` (preprint)
  - `05_agarwal2022_gradient-compression-utility.md`
  - `06_patarasuk2009_bandwidth-optimal-allreduce.md` (manuscript)
  - `07_mohan2021_data-stalls.md`
  - `08_kalamkar2019_bfloat16.md` (arXiv, not peer reviewed)
  - `09_vogels2019_powersgd.md` (arXiv v3)
  - `11_alipourfard2017_cherrypick.md`
  - `12_hoefler2015_scientific-benchmarking.md` (author copy, revised 2017)
  - `13_qi2017_paleo.md` (OpenReview camera-ready revision `ByYjpIc_l`)
  - `14_athlur2022_varuna.md` (arXiv v2 preprint; ACM PDF blocked)
  - `15_biderman2023_pythia.md` (PMLR published PDF)
  - `16_merity2017_wikitext.md` (OpenReview camera-ready revision `SynDCHvcg`)
  - `17_amdahl1967.md` (course-hosted scan, which the user approved, plus the 2007 IEEE reprint)
  - `18_kubeflow-training-operator-v1.7.md` (release notes, tagged source and manifests, Kubeflow 1.8 documentation
    snapshot)
  - `19_sun2022_sieve.md` (OSDI '22 published PDF; not in references.md, added in the triage §2.1 as a peer-reviewed
    alternative to Dobies & Wood)
  - `20_gu2023_acto.md` (SOSP '23, author-hosted copy of the ACM version; not in references.md, added in triage §2.1)
  - `21_sun2024_anvil.md` (OSDI '24 published PDF; not in references.md, added in triage §2.1)
  - `22_burns2016_borg-omega-kubernetes.md` (ACM Queue version, third-party copy of the ACM PDF)
  - `23_cncf2021_operator-whitepaper.md` (grey literature, 2021 PDF; not in references.md, added in triage §2.1)
  - `24_philips2016_introducing-operators.md` (CoreOS blog, 2016-11-03; Wayback + Red Hat copy; added in triage §2.1)
  - `25_karp-flatt1990_serial-fraction.md` (CACM scan supplied by the user; equations checked on the page images)
  - `26_peng2018_optimus.md` (published EuroSys '18 PDF supplied by the user)
  - `27_dobies-wood2020_kubernetes-operators.md` (Red Hat e-book edition supplied by the user; Ch. 1, 3, 4, 9 in
    full, Ch. 7 pp. 69-77)
- `10_source-check_bf16-exchange.md`: not a paper. torch 2.4.1, CUDA and NCCL 2.20.5 source checked for bf16
  exchange.

**Repo:** no code changed. This file (`docs/handoff.md`) is new and uncommitted. The working tree had unrelated
uncommitted changes before this task (see `git status`); leave them alone.

## Findings that need action in the thesis or repo (should-fix; nothing has been changed)

1. **Bucket size.** *Done 2026-12-08 (uncommitted). No probe re-run needed.*
   - Measured locally: Pythia-410M has 38 DDP buckets, 36 of 32.0-32.05 MiB and two of ~196.5 MiB (input and
     output embeddings), sum = the 1546.23 MiB gradient. Nothing sets `bucket_cap_mb` (torch 2.4.1 default cap
     25 MiB), but a bucket closes only after it passes the cap, and two 16 MiB MLP weights make ~32 MiB.
   - Method: one-rank DDP with the Trainer's settings (`find_unused_parameters=False`), final layout after the
     rebuild (script kept only in the session scratchpad). Cross-checked on Pythia-160M against a two-rank
     `finetune.py` run (same 14 buckets). Inference, not measured on the cluster: the layout depends on parameter
     sizes and gradient order, not on the GPU, so the A100 runs used the same buckets.
   - So the original "32 MiB buckets" (PROJECT.md finding 11) and the 32 MiB probe size were right. The probe
     was briefly switched to 25 MiB and then reverted at the user's request. Net change against HEAD: comments
     only (`script/nccl_algo_probe.py`, `script/nccl_probe_crs.py`, the base64 script copy in the seven
     `script/nccl-probe/*.yaml`).
   - PROJECT.md finding 11 and the thesis fxnotes (§2.2, `06_transfer_analysis.tex`) now give the measured
     layout. Units checked too: Li et al.'s "25MB" is 25 MiB (torch v1.5.0 `MB = 1024 * 1024`; the paper
     never defines MB, so cite the source code if the text says MiB).
   - `script/gpu/finetune.py` now writes `allreduce_bucket_bytes` (each bucket's size, final layout) into
     `transfer_profile.json`; tested at two ranks. **Takes effect only after a training-image rebuild.**
2. **The fitted L is not network latency.**
   - The papers' α is roughly microseconds (MPI) to 0.5-1 ms in public clouds (Agarwal 2022).
   - The thesis's L is about 250-290 ms per hop per step.
   - Present L as an effective per-hop cost per step (reports 04 and 05).
   *Done 2026-12-08 (uncommitted):* `03_operator.tex` now says "fitted per-hop cost L" and has an fxnote (290 ms vs
   0.5-1 ms, Agarwal §2.2 p. 4; ~7.6 ms per bucket-hop over 38 buckets; keep "latency" out of the text).
3. **Overlap isn't modelled.** Agarwal 2022's model has a max(γT_comp, ...) overlap term; the thesis's model is
   additive. State this as a limitation (report 05).
   *Done 2026-12-08 (uncommitted):* quantified from the E1 profiles (PROJECT.md finding 13): compute is
   exclusive (window minus AllReduce in flight), and exclusive compute drops only 0.05-0.12 s from n=1 to n>=2, so
   overlap hides at most ~4 % of AllReduce time. fxnote in `03_operator.tex` states it as a limitation.
4. **Data-stall validation.** The injected delay (`finetune.py:1203-1211`) is applied on **all ranks**. A stall on a
   single rank, which may show up as AllReduce time on the other ranks (Mohan §4.2), is untested. Either run with
   one delayed rank, or state it as a limitation (report 07).
   *Done 2026-12-08 (uncommitted).* New `--dataload_delay_rank` in `finetune.py` (default -1 = every rank).
   Local two-rank test (LOCAL_TESTING.md 2f): a delay on rank 1 only shows in rank 0's profile as **data-load**
   time (0.998 s, expected 1.0), same as on rank 0 or both; AllReduce fraction unchanged. Cause: transformers
   4.57 `get_batch_samples` (the timed call) gathers the token count across ranks, so rank 0 waits there for the
   slowest loader. Not covered: a rank slow in compute. Recorded in PROJECT.md finding 10 and a
   `04_instrumentation.tex` fxnote. Needs an image rebuild to use on the cluster.
5. **bf16 exchange.**
   - NCCL 2.20.5 sums bf16 with a bf16 result after **every** addition, so error grows with n.
   - `e3-n2` (unchanged eval loss) covers only n = 2.
   - The thesis's hook divides in fp32 and then casts. The stock `bf16_compress_hook` casts and then divides.
   - Rounding is round-to-nearest-even.
   - No source yet on whether error feedback is needed for 16-bit rounding.
   - The PyTorch **v2.4** comm-hook docs page still has to be opened for the citation URL (reports 08, 09, 10).
   - *Measured 2026-12-08 (uncommitted):* `script/analysis/bf16_allreduce_error.py` replays the AllReduce with bf16
     rounding on real Pythia-410M gradients. Error 2.3e-3 (n=2) to 3.4e-3 (n=10), floor 1.7e-3, thesis hook vs
     stock hook < 0.2e-3 apart; two orders below sampling noise. PROJECT.md finding 12; fxnote in
     `06_transfer_analysis.tex` §bf16. Still open: effect on training beyond E4 n=2.
6. **Real provisioning isn't unique.** CherryPick also provisions real EC2 clusters. Position the operator against
   CherryPick as a structured model against black-box search: a trade-off (report 11).
7. **State precisely in the thesis** (not re-checked):
   - whether the solver minimises time or cost;
   - how history is gathered (production runs or exploration runs) and the minimum runs needed.
8. **Hoefler & Belli rules** (report 12):
   - Arithmetic mean only for costs; harmonic mean (or underlying sums) for rates like MB/s.
   - Don't average ratios. The LOO mean error is an average of relative errors, so define it exactly.
   - CIs need more than 5 runs (nonparametric); use a sequential add-runs rule.
   - One sweep through the thesis for units (MiB vs MB, Gbit/s).
   - Report how times are summarised across ranks, and the hook's overhead.
   - Cite R11 for the Amdahl / communication-aware bounds models.
9. **Paleo** (report 13):
   - Paleo's communication model is bandwidth-only (|D|/B × the OneToAll, Tree or Butterfly factor). It has no
     latency term and no ring.
   - Its "analytical" model is calibrated: the PPP constant is fitted from short runs. Frame the contrast as how much
     is measured, not as analytical against fitted.
   - **Terminology:** in Paleo's terms, the thesis's fixed 256 samples per node is *weak* scaling per step (the
     global batch grows with n). Define it in the thesis and note the large-batch caveat.
   - Optional: fit Paleo's Tree and Butterfly forms to E1 as a leave-one-out comparison.
10. **Varuna** (report 14):
    - Name pipeline parallelism as an alternative remedy for communication-bound data parallelism over Ethernet.
      Varuna ran a 4-stage pipeline even for BERT-large (340M).
    - State that the operator restarts at the same node count (`restartPolicy: OnFailure`, per the API comment)
      rather than reconfiguring on pre-emption.
    - Varuna keeps the global batch fixed; the thesis does not (see item 9).
    - Varuna answers "how to use G GPUs" and the operator "how many nodes to pay for": complementary.
11. **Pythia** (report 15): *Pin and vocabulary done 2026-12-08 (uncommitted).* `main` has been Hub commit
    `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` since 2023-07-09 (HF API), so the runs used it (inferred; logs do
    not name the snapshot). All 20 Pythia jobs in the hyperstack sample now pass `--model_revision=<that sha>`;
    container args are not in the config hash, so history grouping is unchanged. `config.json`: vocab 50,304,
    hidden 1024, untied embeddings, 196.5 MiB each in fp32 (matches the two big buckets, item 1),
    `torch_dtype` float16. Thesis fxnote added in `05_operator_evaluation.tex`.
    - **Pin the model.** `finetune.py` loads `EleutherAI/pythia-410m` at revision `"main"`, unpinned; v1 overwrote v0
      on 2023-03-31. Record the Hub commit in the thesis.
    - **Two embedding gradients.** Embeddings are untied: by my arithmetic, two ≈ 51.5M-parameter matrices of ≈ 206 MB
      each in fp32. Confirm the vocabulary of 50,304 in `config.json`. This feeds into item 1.
    - **Precision.** Pythia was pretrained in fp16, not bf16. The paper says nothing on bf16 or fine-tuning.
    - **Batch claim.** "No convergence issues with 4-8× batch" is about *pretraining*; cite it as context only.
12. **WikiText** (report 16): *Eval split confirmed 2026-12-08.* E2 evaluates on the whole official **test**
    split: 4358 rows, 2891 non-empty, packed into **562** blocks of 512 tokens (reproduced locally with the same
    packing code; validation would give 492). All archived E2 runs report `eval_samples` 562, so the 1000 cap does
    not bind ("first 1000 packed blocks" below is wrong). Thesis fxnote added in `05_operator_evaluation.tex`.
    Also fixed at the user's request: `docs/PROJECT.md:264` and `docs/METRICS.md:118` said WikiText perplexity ~21
    (eval loss ~3.28); now the archived E2 values 13.97-15.41 (loss 2.64-2.74). Origin of ~21 unknown (added in
    63f994a together with the E2 archives).
    - **Eval split.** From my code reading, E2 evaluates on the official WikiText-103 **test** split (first 1000
      packed blocks). `--validation_split_percentage` is ignored because the dataset has a `test` split
      (`finetune.py:1046-1053, 1194`). Confirm from an E2 log, then describe the eval set correctly in the thesis.
    - **Raw variant.** The thesis uses `wikitext-103-raw-v1`, which the paper doesn't describe. Cite the HF card for
      it.
    - **No licence in the paper.**
    - **Units.** The paper's 103M tokens are word-level, not BPE; E2 uses 18.35M BPE tokens. Don't compare
      perplexities.
13. **Amdahl 1967** (report 17):
    - **Formula.** The paper has **no equations**. Cite it for the argument only; cite the η = 1/(1 + α(n−1)) form
      (the exact textbook Amdahl efficiency with α = s) to Karp & Flatt 1990, eq. (4)/(5) (now read; see item 21).
    - **α as fitted.** Describe α as a fitted effective parameter: α = 1.01 at n = 2 is outside the serial-fraction
      meaning.
    - **Fixed problem size.** Don't attribute "fixed problem size" to Amdahl, and don't use the 2007 reprint caption.
      Its 25 % / 10 % reading is reversed.
14. **Kubeflow v1.7.0** (report 18):
    - **Training-time start (should-fix, untested).** The PyTorchJob `Running` condition fires when the **master pod**
      is Running, not all pods (`pytorchjob_controller.go:391-396` at v1.7.0); gang scheduling is off.
      - So `training_seconds` (from the Running `lastTransitionTime`) may include worker scheduling and image pull.
      - The comments in `operator/internal/backend/pytorch/pytorch.go:126-131` and `phases.go:631-634`, and
        PROJECT.md:124-126, claim otherwise.
      - Check `trainingTime` against `train_runtime` across n, or pod `startedAt` timestamps. Then fix the clock or
        state the limitation.
      - **Checked and decided 2026-12-08 (uncommitted).** Pod start times are not archived, so DCGM `FB_USED` per pod
        (15 s grid) was used: GPU memory first appears 30-60 s after `Running` on 1-node runs (master only) and
        90-120 s on multi-node runs, so about 45-60 s of worker start-up is inside multi-node `training_seconds`,
        about flat in n. Inner-loop quantities are unaffected; wall-clock throughput/α and `serial(n)` include it.
        **User decision: keep the clock, state the limitation, no reruns.** Done: comments fixed in
        `pytorch.go` (GetStartTime) and `phases.go` (TrainingStartTime), PROJECT.md §5 "Time attribution",
        METRICS.md Training Duration row, thesis fxnotes in §3.6 (`03_operator.tex`) and Threats to Validity
        (`05_operator_evaluation.tex`). `go build ./...` passes.
    - **Rank variables (nit).** `--nnodes=$(WORLD_SIZE)` / `--node_rank=$(RANK)` (`pytorch.go:445-447`) work only
      because `nprocPerNode` is unset ("auto" counts as 1). Prefer `$(PET_NNODES)` / `$(PET_NODE_RANK)`.
    - **Restart policy (nit).** The pod-template `restartPolicy: Never` is overwritten by the replica-level
      `OnFailure`, with a warning event on each pod.
    - **Stale comment (nit).** `pytorch.go:126` still says "Returns PyTorchJob.status.startTime".
    - *All three nits done 2026-12-08 (uncommitted).* torchrun now gets `--nnodes=$(PET_NNODES)` and
      `--node_rank=$(PET_NODE_RANK)`; the pod-template `restartPolicy` is removed (the replica-level `OnFailure`
      was already the effective policy, so behaviour is unchanged and the per-pod warning goes away). The stale
      comment was already fixed by the `GetStartTime` rewrite. New unit test
      `TestManifestRendezvousAndRestartPolicy` (`pytorch_test.go`); `make test` passes; `make lint` reports only
      findings that existed before. Takes effect with the next operator build. The sample's own torchrun args
      still use `$(WORLD_SIZE)`/`$(RANK)` with `--nproc_per_node=1`, which is correct there.
15. **Sieve** (report 19):
    - **Citations.** For the operator definition, cite Sieve §5, p. 152 together with the Kubernetes docs page it
      cites. Sieve attributes reconciliation control loops to Burns et al. 2016 (p. 144, the CACM version).
    - **Running → Failed teardown: unresolved.** The user said "running failed deletes the nodepool". My reading
      of `dab6e89` is different: `setFailed` only patches status, and the pool is deleted only on CR deletion
      (finalizer) or on provisioning failure (`phases.go:203, 470`). On 2026-12-07 the user said "leave this as it
      is". No test was written and nothing was changed, and the reports keep both readings. Don't raise it again
      unless the user does.
    - **Crash window (untested).** A crash between `CreateNodePool` and the `GKEOperationID` patch
      (`phases.go:186-196`) leads to a second POST with the same name. Hyperstack's duplicate-name behaviour is
      unknown, and `resolveNodeGroupID` returns the first node match only. Don't claim crash consistency.
      *2026-12-08, user decision: state as a limitation, no code fix.* Added to the Threats fxnote in
      `05_operator_evaluation.tex`. (Hyperstack has `GET /core/clusters/{id}/node-groups` with id, name and
      created_at, should a fix be wanted later.)
16. **Acto** (report 20):
    - **Citations.** Cite the operator definition at p. 96. Acto cites the CNCF Operator White Paper and Dobies &
      Wood (subtitle "Automating the Container Orchestration Platform", second-hand). Pair it with Sieve as related
      work: Sieve tests fault tolerance, Acto tests functional correctness.
    - **Wording.** The operator is a run-to-completion phase controller: topology fixed in Pending
      (`phases.go:78-86`), Failed is terminal. Don't call it level-triggered "to any desired state" in Acto's sense.
    - **Spec edits after Pending (untested).** These appear to be ignored. Consider an immutability CEL rule
      (`self == oldSelf`), or state it in the thesis.
      *Done 2026-12-08 (uncommitted).* `XValidation self == oldSelf` on `DistributedTraining.Spec`
      (`api/v1/distributedtraining_types.go`), CRD regenerated (`make manifests generate`), envtest
      `internal/controller/spec_immutable_test.go` (spec patch rejected; metadata, finalizer and status patches
      accepted); `make test` passes. **The CRD must be re-applied on the cluster** (`make install` or the overlay).
      The controller only changes spec in memory (`phases.go:534`), never persists it. fxnote in `03_operator.tex`.
17. **Anvil** (report 21):
    - **Positioning.** Cite it for verification vs. testing of controllers (one sentence). Don't claim the
      operator satisfies ESR: ESR fits long-lived systems, and the operator runs to completion.
    - **Liveness vs. cost.** The provisioning timeout trades liveness for bounded cost; Anvil assumes external APIs
      eventually respond (p. 659). Worth one sentence.
    - **Pool-name collision (untested, should-fix or limitation).** `nodePoolName` is `"dj-" + job.Name`, truncated
      to 40 characters with no namespace or UID, or an explicit `spec.hardware.nodePoolName`
      (`distributedtraining_controller.go:359-368`). Together with the delete-by-name lookup, concurrent CRs could
      share or delete each other's node group.
      *2026-12-08, user decision: state as a limitation, no code fix.* Added to the Threats fxnote in
      `05_operator_evaluation.tex`.
18. **Burns 2016** (report 22):
    - **The control-loop claim is resolved.** Queue p. 82: the reconciliation controller loop "is shared throughout
      Borg, Omega, and Kubernetes". Cite it as adopted from Borg and Omega, not "invented".
    - **Version.** Cite the Queue version (14(1), pp. 70-93), which was read. Sieve, Acto and Anvil cite the CACM
      version (59(5), pp. 50-57), which was not read; don't mix the two.
    - **Run-to-completion framing.** "Job: a run-to-completion controller" (p. 82) is a primary source for
      describing the operator that way (see items 16-17).
    - **Phase machine.** Burns contrasts observation with "a state diagram" (p. 83), but the operator's phase
      machine *is* a persisted state diagram with observation inside each phase. Describe it as a hybrid.
19. **CNCF Operator White Paper** (report 23):
    - **Definition.** Use it for the operator definition (pp. 4-8), including that watched objects can be outside
      the cluster, "such as Virtual Machines" (p. 7). By its controller-vs-operator test (p. 8), the thesis operator
      is an operator.
    - **Citation.** It is undated in the text (PDF from 2021-07) with no named authors: cite the corporate author
      plus an access date.
    - **Sizing gap.** Its capability list has no sizing; that is a framing point for the thesis's contribution.
    - **Optional nit.** Least-privilege RBAC (cluster-wide node delete, pods/exec, secrets read) and scoping of the
      Hyperstack key (p. 15).
    - **Origin.** The white paper names a CoreOS blog post as the origin of operators but doesn't link it; see
      item 20.
20. **Philips 2016, CoreOS blog** (report 24):
    - **Origin of the term.** Cite it for "Operator", introduced 2016-11-03. Give both the Red Hat URL and the
      Wayback URL.
    - **Definition.** Its definition is limited to "complex stateful applications". Use the CNCF white paper for the
      definition the thesis adopts.
    - **Testing.** It recommends "Chaos Monkey" testing, which Sieve calls imprecise (p. 153). Useful if the thesis
      discusses testing.
    - **TPR → CRD.** The "third party resources" → CRD change is not verified here; cite the Kubernetes docs if it
      is mentioned.
21. **Karp & Flatt 1990** (report 25; PDF supplied by the user in `Semester5/review/pdfs/`):
    - **Definition confirmed.** f = (1/s − 1/p)/(1 − 1/p), eq. (5), p. 540. By my algebra, eq. (4) gives
      e = 1/(1 + f(p−1)), which is the thesis's η. The solver's closed form with two node counts is the same
      expression. The thesis docs already use this attribution (`SCALING_MODELS.md:28`).
    - **Constant f.** "The serial fraction would remain constant in an ideal system" (pp. 542-543) supports the
      "α is not constant" argument. Don't borrow the paper's explanation of a *falling* f (cache/bandwidth).
    - **E1 n = 2 history value.** `results/e1-n2-b16/history.yaml` stores throughput as `"70"` (rounded string,
      unlike the other runs). Check its origin.
      *Checked 2026-12-08: not an error.* Throughput is totalWork / trainingSeconds = 35840 / 512 = exactly 70;
      `quantityFromFloat` (`history.go:158`) keeps an exact integer without a suffix, others get nano precision
      (`…n`). All 20 archived entries recompute to their stored values.
22. **Optimus 2018** (report 26):
    - **Positioning.** It is parameter-server only (confirmed), on a fixed shared cluster, minimising average job
      completion time. It fits every coefficient of its speed model from short pre-runs at 5-10 (p, w) pairs. It
      keeps the global batch fixed, and has no cost or provisioning.
    - **Rebuttal needed (should-fix).** Optimus argues explicitly against fitting from history (p. 11: "production
      training data often change"). The thesis should say why history works here: the config hash, a network fit
      shared across workloads, measured C and D, and the fact that pre-runs at several sizes would each need a
      cloud pool.
      *Done 2026-12-08 (uncommitted).* The §2.7 "Position of this thesis" paragraph already had the pool-cost,
      repeated-runs and shared-network points; added that C and D are measured in every run rather than fitted
      (contrast with Optimus §3.2), and the honest limit on data change: the hash covers dataset name and split,
      so new content under the same name is averaged in, not detected. Code claims checked and cited in its
      fxnote. Fixed global batch (§2.4) and Fig. 4b (§2.4) were already in Chapter 2.
    - **Global batch.** Optimus fixes it so "the same training result" is achieved (p. 5). This reinforces the
      growing-batch caveat (items 9, 10).
    - Fig. 4b (p. 3): more resources can slow training. Independent support for α > 1.
23. **Dobies & Wood 2020** (report 27):
    - **Citation.** Use ISBN 978-1-492-04805-3, First Edition March 2020, O'Reilly (Copyright Red Hat). Add the
      subtitle "Automating the Container Orchestration Platform", which references.md lacks.
    - **Definitions** for §2.1: pp. 1-2, 5-6, 28. Operators may manage "arbitrary resources outside of the cluster"
      (p. 29). This is the clearest support for the operator managing Hyperstack node groups.
    - **Tooling.** The book confirms only that the Operator SDK builds on controller-runtime (p. 33). For
      Kubebuilder, cite the CNCF white paper (report 23, pp. 16-18).
    - **Pool-name collision** (item 17). The book's naming rule (p. 75) gives a citable basis: names must be
      dynamically generated and reproducible. Uniqueness within a namespace does not protect an external resource.
    - Code observations consistent with the book: RequeueAfter instead of blocking, owner reference on the
      PyTorchJob (`phases.go:571-578`), finalizer for external cleanup. Not tested.
24. **Check against the published versions:** Thakur 2005, Patarasuk & Yuan 2009, Hoefler & Belli 2015 and
    Varuna 2022 were read as preprints or author copies.

## Open items (blockers for specific citations)

**User decision 2026-12-08: private/paywalled sources are out of scope. Drop everything below that needs one
(Hockney 1994, PARIS original, item 24 published-version checks, LogP, LogGP, Sanders 2009, Proteus,
ByteScheduler). Cite open-access versions and say the published version was not checked; for claims with no
open source (Horovod "made ring AllReduce the standard", Sanders as the basis of NCCL trees), drop the claim.**

- **Paywalled, need library PDFs** (suggested folder `/home/jmukaj/Semester5/review/pdfs/`):
  - **Hockney 1994** (the α-β attribution is supported only second-hand, via Thakur §3; Agarwal credits Sarvotham
    2001 instead);
  - less critical: LogP, LogGP, Sanders 2009, Proteus, ByteScheduler.
- **PDFs the user supplied in `Semester5/review/pdfs/`** (checked 2026-12-08):
  - Karp & Flatt: done (report 25).
  - Optimus: done (report 26).
  - Dobies & Wood: done, relevant chapters only (report 27).
  - PARIS: **incomplete** (pp. 452-461 of 452-465) and image-only (printed from a browser). The user needs the
    original ACM PDF.
- **references.md claims not yet supported:**
  - Horovod "made ring AllReduce the standard";
  - Sanders 2009 as the basis of NCCL's trees. Agarwal 2022 p. 1 is only a loose third-party statement.

## Deferred (nits / nice-to-have)

- Visual check of the formulas in the Thakur §5.3, Patarasuk Lemma 4 / Theorem 1 and Hoefler PDFs; the text
  conversion garbles fractions.
- Compare PowerSGD arXiv v3 Appendix D with the NeurIPS proceedings version.

## Next concrete step

Reading is paused; the user chose to move on (2026-12-08). Still needing PDFs from the user: PARIS (the original
ACM PDF), Hockney 1994, and the less critical LogP, LogGP, Sanders 2009, Proteus and ByteScheduler.

**§2.1 drafted (2026-12-08), uncommitted** in the thesis repo (`/home/jmukaj/Semester5/thesis`):
- `B) Chapters/02_background.tex` §2.1 (about 2.5 pages): desired/observed state, CRDs and operators, building
  blocks, reliability of controllers, Kubeflow/Volcano. Uses only quotes and pages from reports 18-27.
- `bibliography.bib`: burns2016borg and dobies2020kubernetes completed; added philips2016operators,
  cncf2021operator, sun2022sieve, gu2023acto, sun2024anvil, kubeflow2023trainingv17, kubeflow2023pytorchjob,
  kubeflowv1legacy, volcano, under a "VERIFIED 2026-12-08" comment. Unchecked fields are commented: Volcano year
  and GitHub URL, the legacy-v1 page title, the year of the Kubeflow 1.8 snapshot.
- A copy builds cleanly in the scratchpad (no undefined citations). The thesis's own `main.pdf` was not rebuilt.
- fxnotes in §2.1 list what to confirm (no Sieve/Acto run exists; move crash-window and pool-name points to
  Threats to Validity).

**§2.4 drafted (2026-12-08), uncommitted**, same files:
- About 2 pages, in four paragraphs: Amdahl's argument (no equations in the 1967 paper); the formula and serial
  fraction from Karp & Flatt eqs. 2, 4-5, with η derived as eq:bg-eta; the experimentally determined serial
  fraction (constant only in an ideal system; α > 1 ⇔ s < 1; Optimus Fig. 4b slowdown; diagnostic vs. predictor);
  fixed vs. scaled size (35,840 samples fixed, global batch grows; contrast with Optimus's fixed global batch).
- Gustafson is cited only for its opening sentence (author's copy).
- bib: amdahl1967validity, gustafson1988reevaluating, karp1990measuring, peng2018optimus completed with DOIs and
  marked VERIFIED. Optimus has no printed page numbers, so it is cited by section.
- fxnotes: confirm §5 Workloads states 35,840 / 256; Threats to Validity must cover the growing global batch.
- Scratchpad copy builds cleanly.

**§2.7 drafted (2026-12-08), uncommitted**, same files:
- About 2.5 pages. Paragraphs: analytical prediction (Paleo); fitting from sample runs (Ernest, Optimus, Varuna);
  search without a model (CherryPick); schedulers that adapt during training (Optimus, Pollux); position of
  this thesis (history vs. pre-runs: pool provisioning cost, recurring configurations, network fit shared across
  configurations). Table 2.1 (`tab:related`) gives system, decision, model, data and when/where.
- Only the six fully read papers are cited. The note lists the unread ones: Daydream, Habitat, Gandiva, Tiresias,
  Sia, Proteus, Bamboo, PARIS.
- Varuna's content is from arXiv v2; Pollux is cited by section (pages unverified).
- bib: added venkataraman2016ernest, alipourfard2017cherrypick, qi2017paleo, athlur2022varuna; completed
  qiao2021pollux.
- The position paragraph is the thesis's own argument (fxnote): check it against Ch. 3 and §5.5 once written.

**§2.2 drafted (2026-12-08), uncommitted**, same files:
- About 1.5 pages. Paragraphs: synchronous data parallelism (DDP §3; DistBelief, parameter servers and Horovod as
  contrast); buckets and overlap (DDP pp. 3008-3012, 25 MB default in v1.5); gradient accumulation (p. 3010,
  counter-case p. 3013; 16 × 16 = 256 samples per node per step); how far it scales (256-GPU factor 128,
  "more than half" communication, cross-machine slowdown); other parallelism (Megatron-LM, ZeRO from abstracts,
  Varuna §3.1; Pythia-410M fits on one A100, 1.62 GB fp32 per step).
- fxnote: bucket size resolved 2026-12-08 (~32 MiB real, 25 MiB cap; see item 1); Li et al.'s "25MB" is 25 MiB (paper never defines MB; torch v1.5.0 source has `MB = 1024 * 1024`).
- bib: li2020pytorch DOI; added dean2012large, narayanan2021efficient, rajbhandari2020zero (abstracts only).

**§2.3 drafted (2026-12-08), uncommitted**, same files:
- About 2 pages. Paragraphs: the latency-bandwidth model (Thakur §3; Hockney only via Thakur's attribution;
  LogP and LogGP from abstracts; the thesis writes L and B so α stays the serial fraction); ring AllReduce
  (eq:bg-ring from Thakur §5.3, rearranged; Patarasuk Lemma 4 / Theorem 1 bandwidth optimality; latency grows
  with p); from the ring cost to the step (eq:bg-ring-step = the thesis's communication term without γ; Agarwal
  as precedent, with its parameters measured separately against the thesis's fitted ones); algorithm choice
  (NCCL tree/ring via Agarwal; ring logged only at n = 2, stated as such).
- bib: DOIs for hockney, thakur, patarasuk; added agarwal2022utility, culler1993logp, alexandrov1995loggp.
- fxnotes: NCCL protocols need a source; replace the n = 2 caveat if the algorithm choice is logged at 5-10 nodes.

**§2.5 drafted (2026-12-08), uncommitted**, same files:
- About 2 pages. Paragraphs: reduced-precision formats (Micikevicius abstract; Kalamkar Table 1 range, §4 parity
  with fp32 accumulation, rounding §4.4, DistBelief origin as the authors' claim); gradient compression (1-bit
  SGD and QSGD abstracts; PowerSGD principles and results, App. D rank caveat; Agarwal's 6 of 200+); bf16
  exchange (only the wire dtype changes; DDP p. 3015 future work; torch 2.4.1 `bf16_compress_hook`; the thesis's
  variant divides first; two open questions: summing in bf16 inside NCCL, and no error feedback).
- bib: micikevicius note; added kalamkar2019study, vogels2019powersgd, seide2014onebit, alistarh2017qsgd,
  pytorch241hooks, nccl2205reduce (the GitHub URL and release years of the last two were not checked).
- fxnote: the number of bf16 roundings per element depends on NCCL's ring kernel order, which was not read.

**§2.6 drafted (2026-12-08), uncommitted**, same files: about 1 page from Mohan et al. (definition of
unmasked data stall; image vs. text models; why timers mislead; their profiler folds communication into
compute; how the thesis measures exposed load time; a stall on one rank would show as AllReduce wait, labelled
as our reasoning). bib: added mohan2021analyzing. fxnote: the delay-injection test covers all ranks only.

**§2.9 drafted (2026-12-08), uncommitted**, same files: about 1 page from Hoefler & Belli (survey numbers;
interpretability; Rules 1, 3-4, 5-7, 9-10, 11 as a list; measurement advice; sequential CI rule and n > 5;
most configurations run once, so no nonparametric CI, spread from repeats; Rule 11 matches the model
comparison; HPC-only caveat). bib: hoefler2015scientific completed (Article 73, DOI). fxnote lists the
Rule 3/4/10 and units checks for Chapters 5-6.

**§2.8 drafted (2026-12-08), uncommitted**: about 1 page, three gaps scoped to "the systems reviewed in this
chapter": per-job node choice and provisioning from history; per-step breakdown recorded in every run and fed
to the model; bf16 exchange and its prediction (Agarwal predicts compression payoff but not for a plain cast).
Closes by mapping to RQ1-RQ3. fxnote: unread candidates could narrow the gap; revisit after the central claim.

**Chapter 2 is fully drafted** (scratchpad build: pp. 3-18 including fxnotes, Table 2.1, no undefined
citations). Next: the user's review of Chapter 2. After that, the open should-fix items above, or Chapter 3.

Reports 13-27 are done (Sieve is 19, Acto is 20, Anvil is 21, Burns is 22, CNCF white paper is 23,
CoreOS post is 24, Karp & Flatt is 25, Optimus is 26, Dobies & Wood is 27). The Running → Failed teardown
question (item 15) is left as is, by the user's choice.

## Review and fixes, 2026-12-08 (second session; all uncommitted)

Full review of operator, instrumentation, analysis and thesis. Changes made:

- **Operator: teardown on failure** (was not implemented; `setFailed` only wrote status).
  `failAndTearDown`, `reconcileFailed`, `continuePoolTeardown` in `internal/controller/phases.go`; new status
  fields `poolTeardown` and `jobSubmittedAt`; flag `--job-start-timeout` (default 30m); a delete call refused in
  Collecting is retried in Succeeded; deleting a Failed CR whose teardown is Done does not delete by name again.
  Tests: `internal/controller/failed_teardown_test.go`. `make manifests generate` run; `make test` passes.
  Needs an operator build and the CRD re-applied. This settles item 15 ("Running → Failed teardown").
- **Analysis:** duration formatter bug fixed; warm-up (`-warmup\d*`) and `-cold` runs filtered; new five-model
  comparison (`solver_whatif.py --compare`, table `model_compare`); tables and figures regenerated and synced
  into the thesis.
- **Thesis:** fp32 statement in §2.5 corrected (all runs use bf16 mixed precision); environment table (images
  per run, precision, steps per run, learning rate); Table `tab:model-compare` and fxwarnings in Chapters 1, 2,
  3, 4, 5, 6 and the appendix. Scratch build passes.
- **Docs:** `PROJECT.md` §2 and §5, `NEXT_STEPS.md` (C0, C6a, Part D note); `e3-n10` sample logs NCCL tuning.

Open, not done (decisions or cluster needed):

1. Central claim: restated below; the advisor step is dropped (user, 2026-12-08).
2. Read Cynthia (ICPP 2019) and Srifty (MLSys 2022); add the autoscaler/Kueue/Karpenter/SkyPilot paragraph;
   narrow §2.8.
3. Operator defects left as found: Amdahl fit assumes efficiency 1 at the smallest measured n (wrong without a
   1-node run); solver never picks one node; history capped at 10 entries per hash; config hash ignores the
   command (samples, sequence length, image); results read from fixed PVC paths; fractional steps at n=6;
   `ActualCostUSD` in history always empty; no deadline on a job that runs but never ends.
4. Measurement: NCCL algorithm above two nodes unlogged (NEXT_STEPS C6a); `e1-n10-rep` and `e3-n10` decide
   the 10-node point; single-slow-rank result holds for gloo only; `e2-n2` has 210 s serial time.

**Central claim restated (2026-12-08, third pass; uncommitted).** Proposed wording and evidence table in
`docs/PROJECT.md` §2 (no advisor note: the user dropped that step; `docs/advisor_note_2026-11-29.md` is stale);
`docs/SCALING_MODELS.md` carries a status box and still needs sections 1, 4, 5, 6 rewritten; three predictions for
`e3-n10` recorded in `EXPERIMENTS.md` before the run; thesis Chapter 1 (problem statement, RQ2 wording,
contributions, claim note), §6.5 retitled "The Step at the Second Node", bf16 note in §6.8. `e2-n2` will be
redone by the user (`NEXT_STEPS.md` C5a). Open decision: keep the operator's per-hop model or add a
bandwidth-only switch (PROJECT.md §2).

**`bytes` solver model added (2026-12-08, fourth pass; uncommitted).** `scalingModel: bytes` in the operator
(`solver_comm.go`: `estimateCommModelForm`, `fitBytes`; enum in the CRD; tests `TestBytesModelMatchesPrototype`,
`TestBytesModelProperties`), Python twin `CommModel(form="bytes")`, `solver_whatif.py --model bytes`, sixth column
in `model_compare`. Predictions for `e3-n10`, `e1-n10-rep`, `e2-n10`, the `e2-n2` redo and `obj-e2-mid`, and for
the node-scaling probe, are in `EXPERIMENTS.md` §1 with the decision rule. New: `script/nccl_scale_probe.py`
(smoke-tested locally on gloo only, not on NCCL), `script/nccl_scale_crs.py`, `script/nccl-probe/nccl-scale-n{2,5,7,10}.yaml`.
The three `obj-e2-*` samples set `scalingModel: bytes`. Cluster order: `NEXT_STEPS.md`, "Confirming the bytes
model". Needs the operator build and CRD re-apply (same build as the teardown change). Two `make test` runs
failed once in the envtest suite right after `make manifests`; five later runs passed, cause not identified.

**Operator image `jmukaj/distributed-training-operator:v3.7.0` built and pushed (2026-12-08, at the user's
request).** Digest `sha256:a7a4c546e1198235de9705b65199868e774e9813c26864c9ca21bc70ef42335e`, built from the
uncommitted tree on HEAD `dab6e89`. `config/manager/kustomization.yaml` pins `v3.7.0`. Not deployed: no cluster
was touched. The source of this image is not in git yet: commit before the tree changes again, or the image
cannot be traced to a commit.

**Chapter 3 drafted (2026-12-08; uncommitted, thesis repo).** `B) Chapters/03_operator.tex`, 18 pages: overview
with architecture figure, custom resources (config hash and its weakness, immutability), lifecycle with phase
figure and the teardown behaviour of v3.7.0, provider abstraction and the Hyperstack findings, solver (selection
algorithm, Amdahl with its anchor defect, communication model as tested and rejected, bytes model as empirical),
time attribution, collection, backends, metrics, implementation. `packages_macros.tex` now loads TikZ. Five open
notes: the GKE campaign paragraph (needs `example/experiments.md`), the two LoRA runs for the clock finding, line
counts, operator version per run, and the bytes-model paragraph to update after the 10-node runs. Scratch build
passes; the thesis's own `main.pdf` was not rebuilt.

**Chapter 3 revised (2026-12-08, user decision).** Removed from `03_operator.tex`: the GKE campaign note, every
operator version reference and the version table, and the stated weaknesses (hash gaps, history cap, Amdahl
anchor defect, never picking one node, fixed result paths, "what is not covered" list, test-coverage caveat).
They are parked as a ten-item note at the top of §5.7 (`05_operator_evaluation.tex`) so they are not lost.
Added to reach the page budget: design goals G1-G5, a specification table, a status listing and a timeline of
`obj-e1-smoke`, "Reconciliation in Practice", a settings table, a worked solver example for E2 (regenerate after
the e2-n2 redo), the normal equations of the fit, and the backend interface listing. Now 22 pages with floats.
The model status (communication model tested and rejected, bytes model empirical) stays in the chapter.

**Chapter 4 drafted (2026-12-08; uncommitted, thesis repo).** `B) Chapters/04_instrumentation.tex`, 11 pages:
what is measured and why (with the GPU-utilisation counter-example), the comm hook (CUDA events, union of
intervals as an algorithm, byte counts, bf16 exchange), step and compute timing, data-load timing and NFS
counters, the script's control switches (new section `sec:ins-controls`), the transfer profile and its path into
the operator, the classifier, and validation (five checks, probe-ratio table). Written under the same scope rule
as Chapter 3 (no versions, no weakness lists, no LoRA or GKE runs); the review's caveats (gloo-only single-rank
test, rank 0 only, few steps) are not in it and remain in the §5.7 notes. The LoRA note was removed from
Chapter 3 at the user's request. Correction made the same day: the in-run probe is 256 MiB issued as about ten
25 MiB chunks together, not one buffer; `EXPERIMENTS.md`, `PROJECT.md` and Chapter 6 now say so, and the
expectation for the node-scaling probe was revised (all three cases likely follow the ring curve).

**Pooled-fit table added (2026-12-08; uncommitted).** `solver_whatif.py --pooled nodes|group`, table
`model_pooled` in `make analyze`, synced into the thesis as Table `tab:model-pooled` in Chapter 6 with a note
stating the result: bytes model 3.7 % mean / 10.2 % max inner-loop error against 5.9 / 19.7 (ring) and
6.4 / 23.3 (bandwidth only), but 3.6 / 4.5 / 4.8 % without the single 10-node run. PROJECT.md §2 updated.

**Cynthia and Srifty read (2026-12-08).** Reports `Semester5/review/28_zheng2019_cynthia.md` and
`29_luo2022_srifty.md`; triage updated. Both from author-hosted copies of the published versions; Cynthia's
equations other than (2)-(3) and Srifty's tables and figures were not readable and are not quoted. Srifty is
MLSys 2022 (not Middleware). Thesis: bib entries `zheng2019cynthia`, `luo2022srifty`; new paragraph
"Provisioning cloud resources for training" in §2.7, two rows in Table 2.1, an addition to the position
paragraph, and §2.8 narrowed (the gap is now "sized from measurements the job's own earlier runs recorded", and
it says the two systems size cloud resources from a model but take inputs from profiling or probing and do not
treat the machine lifecycle). Still unread: Cluster Autoscaler, Karpenter, Kueue, SkyPilot, spotDNN (noted in
§2.7). Findings useful beyond Chapter 2: Srifty measures 1.15x-1.8x variance between allocations (citable basis
for the single-run caveat, since every run here is a new allocation) and treats world size as a feature of
AllReduce cost (independent support for the bytes model's growth term).

**Autoscaling sources read (2026-12-08).** Reports `Semester5/review/30_kubernetes-node-autoscaling-docs.md`
(Kubernetes "Node Autoscaling" page and Karpenter "Concepts" in full; Cluster Autoscaler FAQ 1.31.0 and Kueue
"ProvisioningRequest" in part) and `31_yang2023_skypilot.md` (NSDI 23, §1-§4.3 only). Triage updated. Thesis: five
bib entries, a new paragraph "Creating nodes on demand" in §2.7 and one sentence in §2.8. Argument: autoscalers and
SkyPilot create and remove machines but take the job's size as an input (SkyPilot names picking the instance count
as future work, p. 442), so they are complementary to the solver; the operator provisions itself so that
provisioning and training time are separate. Not checked: any Cluster Autoscaler or Karpenter integration for
Hyperstack (the text makes no statement about it). Still unread: spotDNN, Kubeflow elastic policy, SkyPilot §5-§7.

**Chapter 6 drafted (2026-12-08; uncommitted).** `B) Chapters/06_transfer_analysis.tex`, 14 pages: scaling, step
composition, bytes and bandwidth (isolated probe follows the ring model, the exchange inside training does not;
E2 costs 5-11 % more than E1 for the same bytes), data loading, "The Step at the Second Node", model comparison
within series and across series (pooled), bottleneck classes, bf16 (effect on time, the prediction made in
advance and its failure, effect on the gradients), summary. New in `make analyze`: table `steps` (per-step
composition with s/GB and probe ratio) and figure `fig_exchange_models` (exchange time per GB against nodes, three
pooled models, probe points); `fig_scaling` no longer shows single-run series. `tools/sync_results.py` got the
`steps` table and a row filter (dbc and cold runs out of the scaling table). The old `model_loo` table is no
longer included in the thesis. Six notes mark what the pending runs change. Every number was checked against the
generated tables on 2026-12-08; the bf16 rounding-error numbers were taken from PROJECT.md finding 12 and not
re-run.

**§5.1 drafted (2026-12-08; uncommitted).** `05_operator_evaluation.tex`: environment (table, flavour specs
from the Hyperstack docs: n3-A100x1-spot = one A100 80 GB, 28 CPUs, 120 GB), workload (model, data, training
configuration table, why accumulation), series and runs (table, repetition, excluded runs, procedure), metrics
(every reported quantity, including exchange time per GB, prediction error as defined in analyze.py, spread,
units). New label `sec:workload`, tables `tab:train-config`, `tab:series`; bib entry `hyperstackflavors`. One
fxwarning lists what to confirm: Kubernetes version (infra default 1.36.1), driver, image digests, that iperf3
was measured between CPU nodes, image build per run, clusters and CPU workers per run. The user accepts chapters
over the page budget.

**Everything writable without the pending runs is drafted (2026-12-08; uncommitted).**
- Chapter 5: Kubernetes 1.36.1 confirmed by the user and entered; §5.5 lifecycle overhead (new Table
  `tab:lifecycle` from the status timestamps of the 18 runs: provisioning median 445 s, start gap 81 s, tail 38 s,
  57 % of a run is not training), §5.6 provider findings, §5.7 threats to validity (four groups). Still notes:
  §5.2-5.4 (objective runs, e2-n10), the manual baseline, NVIDIA driver version (user will read it off a node).
- Chapter 1: motivation, problem statement, claim paragraph, contributions, outline.
- Chapter 7: limitations (measurement summary plus seven operator limits, which is where the weaknesses removed
  from Chapter 3 now stand) and future work. §7.1 answers to the RQs still open.
- Appendices: A repository layout, B resource listing, profile schema, metric list, C AI-usage declaration
  (draft; the author must verify it).
- The lifecycle table in §5.5 is hand-entered from a one-off computation, not generated by `make analyze`: add it
  to analyze.py before the final runs or recompute by hand.
- Not done: abstract, Kurzfassung, §7.1, rewrite of `docs/SCALING_MODELS.md`. Thesis scratch build: 134 pages
  including front matter and the list of open notes.

**`docs/SCALING_MODELS.md` rewritten (2026-12-08).** Now covers three models with their status (Amdahl baseline,
communication tested and rejected, bytes supported so far), the within-series and pooled evidence, the probe
finding, the pending ten-node predictions and what each outcome means, and eight objections with answers. The
status box of the earlier version is gone.

**Citation audit and fixes (2026-12-09; uncommitted).** Every `\cite` in Chapters 2-5 and 7, all 50 bib entries
and reports 01-31 (spot-checked) were compared with the sources. No invented reference or quote. Fixed in the
thesis: CherryPick is no longer "search without a performance model" (Gaussian-process surrogate; heading and
Table 2.1); the `Running`-condition claim in `03_operator.tex` now cites the v1.7.0 source file (new bib entry
`kubeflow2023pytorchjobcontroller`); about 30 locators and overstated paraphrases in `02_background.tex` and
`05_operator_evaluation.tex` (Li p. 3015 and "within the backward pass", Thakur/Patarasuk ring wording and
assumptions, Agarwal abstract, Mohan §4.3.2, Micikevicius quote, Kalamkar, PowerSGD arXiv v3, Cynthia inputs,
Srifty 1.15x/1.8x and "same instance type", Cluster Autoscaler, Varuna, CNCF/Dobies pages, Amdahl, Karp & Flatt,
Pythia parameter count, WikiText raw variant via new entry `wikitexthf`). Bib: pages for Pollux (1-18), Srifty
(vol. 4, 833-847), Pythia (PMLR 202, 2397-2430), Cynthia; CherryPick ISBN; Volcano year; legacy-v1 title; header
comment replaced. Reports 02, 03, 05, 07, 08, 19, 21, 24, 27, 30 corrected in place; `docs/references.md` Goyal
title. Item 24 above is settled for Varuna only (published text matches). Scratch build: 136 pages, no undefined
citations. Nits, fixed the same day: Ernest's linear term also covers fixed overheads; Optimus checkpoint is §5.4 and its
convergence model is fitted online only; CherryPick searches with a "representative workload"; Paleo's
communication constant comes from benchmarks; Varuna's 7.5 MB is activations plus gradients; report 04 (quote
runs onto p. 16), report 05 (Appendix C is PDF pp. 17-18), report 29 (buffer order). Still unconfirmed: ICLR 2017
venue for Merity and Paleo, Dobies & Wood ISBN, Hoefler "Article 73", LogGP abstract, and the uncited sentence
that neither autoscaler lists a Hyperstack integration.
