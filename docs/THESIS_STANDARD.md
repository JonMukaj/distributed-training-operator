# Thesis standard and gap list

Written 2026-11-29 after comparing the project with the reference thesis `main.pdf` (repo root). Use it when
planning runs, writing chapters, or deciding what "good enough" means. Scope decisions it relies on are in
`docs/PROJECT.md` §3; the runs it adds are in `EXPERIMENTS.md` §1c.

## 1. The reference: `main.pdf`

Kevin Tenolli, *Faster Community Detection on Large Graphs Using Compressed Label Propagation*, master's thesis,
University of Vienna, 2026, supervisor Siegfried Benkner. 105 pages; about 68 pages and 30,000 words of main text;
26 references. The core was also a workshop paper (BigHPC at Euro-Par 2026), which is not required of us.

| Part | Pages | What it does |
|---|---|---|
| 1 Introduction | 4 | one question in one sentence, a bullet list of contributions, chapter overview |
| 2 Literature review | 26 | the algorithm, how it is measured, prior optimisations, storage formats, the gap |
| 3 Method | 18 | why the existing approach fails (one named problem with a figure), the design, trade-offs, three code listings |
| 4 Evaluation and Results (setup) | 6 | environment with exact versions; implementations compared; datasets table; benchmark scripts; **a metrics section defining every reported quantity** |
| 5 Results | 12 | one table or figure per question, captions state the finding, negative results explained with hypotheses labelled "we did not verify" |
| 6 Conclusion and Future Work | 2 | revisits the question; limitations are the centre, not an afterthought |
| Back matter | | bibliography, acronym list, Appendix A source-code link to a git tag, Appendix B extra figures, **Appendix C "Documentation of AI Tool Usage"** (tool, purpose, how the output was used) |
| Front matter | | English abstract, **German Kurzfassung**, lists of tables, figures, algorithms, listings |

Evaluation standard it sets: every runtime is a mean over 10 repetitions (construction: 4-5); an external
reference implementation plus a tuned internal baseline; parameter sweeps (window size, tolerance); strong scaling
over 1-32 threads; quality measured next to speed; the speedup is computed per graph and averaged over groups.

## 2. Where the project already meets or exceeds it

- **Artifact size.** An 8.6k-line Go operator with two providers, two CRDs, solver, classifier, metrics and
  dashboard, plus 3.3k lines of instrumentation and analysis, against two C++ kernels and two Python scripts.
- **The finding.** The single-α model has the wrong shape because ring AllReduce cost is latency-dominated; a
  two-term model fitted from history predicts held-out node counts about four times better (`PROJECT.md` 6.2). The
  original hypothesis was contradicted by data and kept as a result. Same kind of insight as the reference's
  "compression ratio alone does not decide runtime", and sharper.
- **Measurement validation.** Comm hook checked against a blocking probe, against step-time differences between node
  counts, and against a byte-coverage invariant; data-load timer validated with an injected delay. The reference
  times with `omp_get_wtime` and stops there.
- **Pre-registered prediction.** The E3 bf16 prediction recorded before the runs (`EXPERIMENTS.md` §1).
- **Reproducibility.** Generated tables, run log, one-command analysis, documented run order and its rationale.

## 3. Gaps, ranked, with the fix for each

1. **Repetition.** Every E1 speedup rests on one run; the 1-node baseline has no repeat; the plan had one repeat in
   total. *Fix:* `e1-n1-rep` and `e1-n10-rep` (the ends of the fit, about $3 together); report min and max next to
   every E1 number; within-run spread needs a small change to `finetune.py` (write step-time std and percentiles
   into `transfer_profile.json`; new image tag), because the archives hold only averages. Cite Hoefler & Belli (SC 2015) on reporting variance when stating what the sample allows.
2. **Parameter-count objection.** The communication-aware model has more free parameters than Amdahl (L, B plus
   measured compute and data-load time vs α alone), so the leave-one-out win over five points can be read as
   overfitting. *Fix:* state the parameter counts; show the bandwidth-only fit (same number of parameters as
   Amdahl plus the measured compute) also fails, so the gain comes from the latency term; derive the model from the
   α-β cost model literature rather than present it as a fit; use E3 as the genuine held-out test. Three models in
   every comparison table: Amdahl, bandwidth-only, latency + bandwidth.
3. **Related work.** Four systems cited; 12 pages budgeted for background and related work together. *Fix:* 15-18
   pages, 35-50 references. Candidate list in §4 below (verify every entry before citing).
4. **Chapters 5 and 6 have no data yet.** No objective run has executed; E2 incomplete; E3 one point; operator
   v3.6.0 has never run on a cluster. *Fix:* `obj-e1-smoke` before the E2 campaign (§1c): one cheap objective run
   on the restored E1 history exercises the communication-model path live, yields a sixth live prediction and an
   `e1-n2` repeat.
5. **External comparison.** The reference compares against an external implementation. Ours compares against the
   naive maximum and our own Amdahl solver. GKE is out of scope for measurements (`PROJECT.md` §3), so the external
   point must come from Hyperstack itself. *Fix:* `man-e2-n2`, one manual run of the E2 workload at 2 nodes with a
   hand-provisioned node group and a bare PyTorchJob: lifecycle overhead, number of commands, and a second
   2-node repeat. The GKE campaign is cited in chapter 3 only, as evidence the provider abstraction works.
6. **Focus.** Spark, GKE, LoRA, 18 metrics and the dashboard can turn chapter 3 into a manual. *Fix:* a few
   paragraphs each as design evidence; spend the pages on why, trade-offs and failure modes (findings 1-4, 8, 9),
   the way the reference spends its method chapter on the branching problem.
7. **Framing.** The working title carries two ideas and the central claim is pending. *Suggestion:* one question:
   can an operator's own run history yield a scaling model that right-sizes training jobs, and why does the
   textbook model fail. The operator is the vehicle; the transfer analysis is the evidence. Advisor decides.

## 4. Candidate references (verify each before citing)

Cost model and collectives: Hockney 1994 (α-β model, *Parallel Computing*); Thakur, Rabenseifner & Gropp 2005
(MPICH collectives, *IJHPCA*); Patarasuk & Yuan 2009 (bandwidth-optimal AllReduce, *JPDC*).
Scaling laws: Amdahl 1967; Gustafson 1988 (*CACM*); Karp & Flatt 1990 (experimentally determined serial fraction,
*CACM*; this is our α and must be cited).
Data-parallel training: Li et al. 2020 (PyTorch Distributed, *VLDB*); Sergeev & Del Balso 2018 (Horovod);
Narayanan et al. 2021 (Megatron-LM, *SC*); Rajbhandari et al. 2020 (ZeRO, *SC*).
Gradient precision and compression: Micikevicius et al. 2018 (mixed precision, *ICLR*); Seide et al. 2014 (1-bit
SGD); Alistarh et al. 2017 (QSGD, *NeurIPS*).
Performance prediction: Qi, Sparks & Talwalkar 2017 (Paleo, *ICLR*); Zhu et al. 2020 (Daydream, *ATC*); Yu,
Phanishayee & Mars 2021 (Habitat, *ATC*).
Cluster scheduling and right-sizing: Peng et al. 2018 (Optimus, *EuroSys*); Qiao et al. 2021 (Pollux, *OSDI*);
Xiao et al. 2018 (Gandiva, *OSDI*); Gu et al. 2019 (Tiresias, *NSDI*); Jayaram Subramanya et al. 2023 (Sia,
*SOSP*); Harlap et al. 2017 (Proteus, spot markets, *EuroSys*); Thorpe et al. 2023 (Bamboo, preemptible
instances, *NSDI*).
Kubernetes and operators: Burns et al. 2016 (Borg, Omega, Kubernetes, *ACM Queue*); Dobies & Wood 2020
(*Kubernetes Operators*, O'Reilly); Kubeflow Training Operator and Volcano documentation.
Methodology: Hoefler & Belli 2015 (scientific benchmarking of parallel systems, *SC*).

## 5. Format checklist carried into the chapter plan

- English abstract and German Kurzfassung; lists of tables, figures and listings; acronym list.
- A metrics section (chapter 5.1 or 4) defining every quantity: provisioning time, training time, inner loop, η, α,
  the three fractions, bandwidth, cost, prediction error. Source: `EXPERIMENTS.md` §4 and §5.
- Environment section with exact versions: `PROJECT.md` §12 plus image tags, torch, NCCL, driver.
- Appendix A: source-code link to a tagged commit. Appendix B: raw results per run and the
  `transfer_profile.json` schema. **Appendix C: AI tool usage table.**
- Every table: units in the caption, best value in bold where there is a best. Every figure caption states the
  finding, not only the content.
