# Reading list for Chapter 2 (Background and Related Work)

Written 2026-12-07. Extends the candidate list in `docs/THESIS_STANDARD.md` §4. Grouped by the sections of
`B) Chapters/02_background.tex` in the thesis repo (`/home/jmukaj/Semester5/thesis`). Target: 35-50 references.

Every entry was written from memory. **Metadata audit 2026-12-09:** authors, venue and year of all entries were
checked against Crossref, arXiv or the proceedings pages and are correct (one truncated title fixed, Goyal 2017).
The content of unread papers is still unchecked. Tick `[x]` once verified and added to
`bibliography.bib`.

**Bold** = core (~20, read fully). The rest can be covered in a sentence each.

For every paper, note three things for the summary table in §2.7-2.8: **what it models**, **from what data**,
**at which layer** (scheduler, framework, operator, network).

**Read first** (they decide how the gap is framed): Ernest, Optimus, Pollux, PyTorch Distributed, Hockney,
Thakur et al., Agarwal et al.

## 2.1 Kubernetes and operators

- [ ] **Burns et al. 2016, *Borg, Omega, and Kubernetes* (ACM Queue):** where the control-loop design comes from.
- [ ] Verma et al. 2015, *Large-scale cluster management at Google with Borg* (EuroSys): background for the above.
- [ ] **Dobies & Wood 2020, *Kubernetes Operators* (O'Reilly):** the operator pattern, CRDs, reconciliation.
- [ ] Kubeflow Training Operator and Volcano documentation (grey literature): the systems the operator builds on or
  sits next to.

## 2.2 Data-parallel training

- [ ] **Li et al. 2020, *PyTorch Distributed* (VLDB):** DDP buckets and overlapping communication with backward.
  This is why the measured AllReduce time is an upper bound.
- [ ] **Sergeev & Del Balso 2018, *Horovod* (arXiv):** made ring AllReduce the standard for training.
- [ ] Dean et al. 2012, *Large Scale Distributed Deep Networks* (NeurIPS): parameter servers, as contrast.
- [ ] Li et al. 2014, *Scaling Distributed Machine Learning with the Parameter Server* (OSDI): as contrast.
- [ ] Goyal et al. 2017, *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour* (arXiv): large effective batches, which is what gradient
  accumulation creates.
- [ ] Paszke et al. 2019, *PyTorch* (NeurIPS): software stack.
- [ ] Wolf et al. 2020, *Transformers* (EMNLP demos): software stack.

## 2.3 Collective communication and cost models

- [ ] **Hockney 1994 (Parallel Computing):** the latency-bandwidth (α-β) model the communication-aware model comes
  from.
- [ ] **Thakur, Rabenseifner & Gropp 2005 (IJHPCA):** ring and other AllReduce algorithms with their costs.
- [ ] **Patarasuk & Yuan 2009 (JPDC):** proof that ring AllReduce is bandwidth-optimal.
- [ ] **Culler et al. 1993, *LogP* (PPoPP):** the alternative latency model; needed to discuss where the per-hop
  latency term breaks down (E3).
- [ ] Alexandrov et al. 1995, *LogGP* (SPAA): LogP extended to long messages, which fits the 32 MiB buckets.
- [ ] Sanders, Speck & Träff 2009, *Two-tree algorithms for full bandwidth broadcast, reduction and scan*
  (Parallel Computing): the tree algorithms NCCL can choose instead of rings.

## 2.4 Scaling laws and the serial fraction

- [ ] **Amdahl 1967 (AFIPS Spring Joint Computer Conference):** the first solver model.
- [ ] **Gustafson 1988, *Reevaluating Amdahl's Law* (CACM):** weak scaling, to say why we use strong scaling.
- [ ] **Karp & Flatt 1990, *Measuring Parallel Processor Performance* (CACM):** α is their experimentally
  determined serial fraction. Must be cited.
- [ ] Williams, Waterman & Patterson 2009, *Roofline* (CACM): optional, for the compute-bound side.

## 2.5 Reducing communication (context for RQ3)

- [ ] **Micikevicius et al. 2018, *Mixed Precision Training* (ICLR).**
- [ ] **Kalamkar et al. 2019, *A Study of BFLOAT16 for Deep Learning Training* (arXiv):** bf16 specifically.
- [ ] Seide et al. 2014, *1-bit SGD* (Interspeech): gradient compression.
- [ ] Alistarh et al. 2017, *QSGD* (NeurIPS): gradient compression.
- [ ] Lin et al. 2018, *Deep Gradient Compression* (ICLR): gradient compression.
- [ ] **Vogels et al. 2019, *PowerSGD* (NeurIPS):** ships as a DDP comm hook, the same mechanism used here for
  timing.
- [ ] **Agarwal et al. 2022, *On the Utility of Gradient Compression in Distributed Training Systems* (MLSys):**
  measures when compression actually pays off in real systems. A direct comparison point for the E3 result.
- [ ] Jiang et al. 2020, *BytePS* (OSDI): speeding up communication on commodity clusters.
- [ ] Peng et al. 2019, *ByteScheduler* (SOSP): scheduling communication to overlap with compute.
- [ ] Rajbhandari et al. 2020, *ZeRO* (SC): other parallelism, one paragraph as contrast.
- [ ] Narayanan et al. 2021, *Megatron-LM* (SC): other parallelism, one paragraph as contrast.

## 2.6 Data movement

- [ ] **Mohan et al. 2021, *Analyzing and Mitigating Data Stalls in DNN Training* (VLDB):** the main reference for
  the data-loading result and the `dbc-n1` control.
- [ ] Murray et al. 2021, *tf.data* (VLDB): input pipelines; exposed vs hidden load time.

## 2.7 Performance prediction and right-sizing

- [ ] **Venkataraman et al. 2016, *Ernest* (NSDI):** fits a scaling model from a few runs to choose cluster size.
  The closest prior work to the solver; compare against it explicitly.
- [ ] **Alipourfard et al. 2017, *CherryPick* (NSDI):** chooses cloud configurations by search instead of a model.
- [ ] Yadwadkar et al. 2017, *PARIS* (SoCC): predicting VM performance.
- [ ] **Qi, Sparks & Talwalkar 2017, *Paleo* (ICLR):** an analytical model of DNN training time.
- [ ] Zhu et al. 2020, *Daydream* (ATC): trace-based prediction.
- [ ] Yu et al. 2021, *Habitat* (ATC): trace-based prediction.

## 2.8 GPU cluster schedulers

- [ ] **Peng et al. 2018, *Optimus* (EuroSys):** fits a throughput model online to allocate resources. Very close
  to this approach.
- [ ] **Qiao et al. 2021, *Pollux* (OSDI):** jointly adapts batch size and resources.
- [ ] Or et al. 2020, *Resource Elasticity in Distributed Deep Learning* (MLSys): autoscaling training jobs.
- [ ] Xiao et al. 2018, *Gandiva* (OSDI).
- [ ] Gu et al. 2019, *Tiresias* (NSDI).
- [ ] Jayaram Subramanya et al. 2023, *Sia* (SOSP).
- [ ] Jeon et al. 2019, *Analysis of Large-Scale Multi-Tenant GPU Clusters for DNN Training Workloads* (ATC):
  shows that node placement matters; supports the locality future-work item.

## 2.9 Spot and cloud training

- [ ] Harlap et al. 2017, *Proteus* (EuroSys).
- [ ] Thorpe et al. 2023, *Bamboo* (NSDI).
- [ ] **Athlur et al. 2022, *Varuna* (EuroSys):** training on spot VMs over commodity Ethernet, which is our
  setting.

## Workload and methodology

- [ ] **Biderman et al. 2023, *Pythia* (ICML):** the model.
- [ ] **Merity et al. 2017, *Pointer Sentinel Mixture Models* (ICLR):** WikiText.
- [ ] **Hu et al. 2022, *LoRA* (ICLR):** needed to justify full fine-tuning over LoRA.
- [ ] **Hoefler & Belli 2015, *Scientific Benchmarking of Parallel Computing Systems* (SC):** how to report
  variance and repetitions; cite in Threats to Validity.
