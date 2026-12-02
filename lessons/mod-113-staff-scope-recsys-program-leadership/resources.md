# Resources for mod-113-staff-scope-recsys-program-leadership

Primary references cited by the chapters. Links go to the original paper, dataset, library documentation, standards text, or engineering blog wherever possible.

## Module framing (chapter 01)

- *This chapter is a framing document; it composes references used in chapters 02 – 09.*
- mod-101 chapter 01 of this track — the role-scope definition at level 40.
- `principal-ml-engineer-learning` (level 50) — continuation upward (industry-wide and board-level framing).
- `ai-infra-team-lead-learning` (level 40 peer, EM path) — continuation sideways on the management path.

## Multi-team roadmap authoring (chapter 02)

- Will Larson. *An Elegant Puzzle: Systems of Engineering Management.* Stripe Press, 2019. [Site](https://press.stripe.com/an-elegant-puzzle) (canonical reference for team-shape and headcount decisions at staff / director altitude).
- Will Larson. *Staff Engineer: Leadership Beyond the Management Track.* 2021. [Site](https://staffeng.com/book) (the IC-staff altitude handbook).
- Tanya Reilly. *The Staff Engineer's Path.* O'Reilly, 2022. [O'Reilly](https://www.oreilly.com/library/view/the-staff-engineers/9781098118723/)
- Camille Fournier. *The Manager's Path.* O'Reilly, 2017. [O'Reilly](https://www.oreilly.com/library/view/the-managers-path/9781491973882/) (for the engineering-manager counterpart's view of the roadmap).
- mod-101 chapter 04 of this track — cross-peer hand-off contracts.
- mod-111 chapter 06 of this track — release gates, canary, shadow, rollback (the launch-gate vocabulary used in product-milestone framing).

## Build-vs-adopt defence (chapter 03)

### Training stack

- TorchRec. [Documentation](https://pytorch.org/torchrec/) · [GitHub](https://github.com/pytorch/torchrec)
- Naumov et al. *Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM).* arXiv 2019. [arXiv](https://arxiv.org/abs/1906.00091) (the architecture lineage TorchRec extends).
- TensorFlow Recommenders (TFRS). [Documentation](https://www.tensorflow.org/recommenders)
- TensorFlow Ranking. [Documentation](https://www.tensorflow.org/ranking) · [GitHub](https://github.com/tensorflow/ranking)
- NVIDIA Merlin. [Site](https://developer.nvidia.com/merlin) · [GitHub](https://github.com/NVIDIA-Merlin/Merlin)
- NVIDIA HugeCTR. [GitHub](https://github.com/NVIDIA-Merlin/HugeCTR) (large embedding-table training on GPU).
- Liu et al. *Monolith: Real Time Recommendation System With Collisionless Embedding Table.* arXiv 2022. [arXiv](https://arxiv.org/abs/2209.07663) · [GitHub](https://github.com/bytedance/monolith) (the canonical reference for the in-house framework shape).
- MLPerf Training DLRM-DCNv2 benchmark. [MLCommons](https://mlcommons.org/benchmarks/training/) (the benchmark baseline for recsys-training throughput).
- Opacus — PyTorch DP-SGD library. [Site](https://opacus.ai/) · [GitHub](https://github.com/pytorch/opacus)
- TensorFlow Privacy. [GitHub](https://github.com/tensorflow/privacy)

### Retrieval stack

- FAISS. [GitHub](https://github.com/facebookresearch/faiss) · [Wiki](https://github.com/facebookresearch/faiss/wiki)
- Guo et al. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN).* ICML 2020. [arXiv](https://arxiv.org/abs/1908.10396) · [GitHub](https://github.com/google-research/google-research/tree/master/scann)
- Malkov, Yashunin. *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW).* IEEE TPAMI 2018. [arXiv](https://arxiv.org/abs/1603.09320) · [hnswlib](https://github.com/nmslib/hnswlib)
- Vespa. [Site](https://vespa.ai/) · [GitHub](https://github.com/vespa-engine/vespa)
- Qdrant. [Site](https://qdrant.tech/) · [GitHub](https://github.com/qdrant/qdrant)
- Weaviate. [Site](https://weaviate.io/) · [GitHub](https://github.com/weaviate/weaviate)
- Milvus. [Site](https://milvus.io/) · [GitHub](https://github.com/milvus-io/milvus)
- pgvector. [GitHub](https://github.com/pgvector/pgvector)
- Elasticsearch — kNN search. [Documentation](https://www.elastic.co/docs/solutions/search/vector)
- ANN-Benchmarks. [Site](https://ann-benchmarks.com/) · [GitHub](https://github.com/erikbern/ann-benchmarks) (the recall-latency tournament the memo cites).

### Generative-vs-classical trajectory

- Tay et al. *Transformer Memory as a Differentiable Search Index.* NeurIPS 2022. [arXiv](https://arxiv.org/abs/2202.06991)
- Rajput et al. *Recommender Systems with Generative Retrieval (TIGER).* NeurIPS 2023. [arXiv](https://arxiv.org/abs/2305.05065)
- Hou et al. *Large Language Models are Zero-Shot Rankers for Recommender Systems.* ECIR 2024. [arXiv](https://arxiv.org/abs/2305.08845)
- mod-109 of this track — the LLM / generative-recsys depth that feeds this decision.

## Organisational reading cadence (chapter 04)

### Canonical venues

- ACM RecSys. [Site](https://recsys.acm.org/)
- ACM SIGKDD. [Site](https://www.kdd.org/)
- The Web Conference (formerly WWW). [Site](https://www.thewebconf.org/)
- ACM SIGIR. [Site](https://sigir.org/)
- ACM CIKM. [Site](https://www.cikm.org/)
- NeurIPS. [Site](https://neurips.cc/)
- ICML. [Site](https://icml.cc/)

### Deployed-ranker engineering blogs

- Netflix TechBlog. [Site](https://netflixtechblog.com/) · Netflix Research. [Site](https://research.netflix.com/)
- Spotify Engineering. [Site](https://engineering.atspotify.com/) · Spotify Research. [Site](https://research.atspotify.com/)
- LinkedIn Engineering. [Site](https://engineering.linkedin.com/blog)
- Pinterest Engineering. [Site](https://medium.com/pinterest-engineering)
- Meta AI. [Site](https://ai.meta.com/) · Engineering at Meta. [Site](https://engineering.fb.com/)
- Google Research. [Site](https://research.google/blog/) · Google DeepMind. [Site](https://deepmind.google/discover/blog/)
- ByteDance Research. [Site](https://research.bytedance.com/)
- Airbnb Engineering & Data Science. [Site](https://medium.com/airbnb-engineering)
- Instacart Tech. [Site](https://tech.instacart.com/)
- DoorDash Engineering. [Site](https://doordash.engineering/)
- Uber Engineering. [Site](https://www.uber.com/blog/engineering/)
- Shopify Engineering. [Site](https://shopify.engineering/)

### Required methodological references

- Krichene, Rendle. *On Sampled Metrics for Item Recommendation.* KDD 2020 Best Paper. [arXiv](https://arxiv.org/abs/2002.06273) (why many "+X % NDCG on sampled negatives" claims are measurement artefacts).
- Dacrema, Cremonesi, Jannach. *Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys 2019 Best Paper. [arXiv](https://arxiv.org/abs/1907.06902) (the sceptical-read exemplar for the triage step).
- arXiv — `cs.IR`, `cs.LG`, `cs.CL`. [Site](https://arxiv.org/)
- mod-101 chapter 06 of this track — the per-engineer weekly cadence this chapter wraps.

## Cross-audience briefings (chapter 05)

- mod-101 chapter 05 of this track — business-metric contract (the source of truth for product briefings).
- mod-110 of this track — evaluation + online experimentation (the discipline the A/B-attested numbers come from).
- mod-112 chapter 09 of this track — the regulated-verticals obligation inventory the legal briefing uses.

### Briefing-craft references

- Chip Heath, Dan Heath. *Made to Stick.* Random House, 2007. (For audience-matched messaging; vocabulary, memorability, concrete-over-abstract.)
- Barbara Minto. *The Pyramid Principle.* Prentice Hall, 1978. [Site](https://www.barbaraminto.com/) (McKinsey-era canonical structure for exec briefings — the "answer first, then reasoning" template chapter 05 invokes.)
- Edward Tufte. *The Visual Display of Quantitative Information.* Graphics Press, 2001. (Heat-map, chartjunk, and portfolio-visualisation craft for the governance-board briefing.)
- Yale School of Management. *Teaching Note on Executive Communication.* (General references on exec-briefing framing.)

## Portfolio recsys risk register (chapter 06)

### Risk-engineering foundations

- NIST. *AI Risk Management Framework (AI RMF 1.0).* NIST AI 100-1, 2023. [PDF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) · [Site](https://www.nist.gov/itl/ai-risk-management-framework)
- NIST. *Generative AI Profile — AI RMF Supplement.* NIST AI 600-1, 2024. [PDF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)
- ISO/IEC 42001:2023. *Artificial intelligence — Management system.* [ISO page](https://www.iso.org/standard/81230.html)
- ISO 31000:2018. *Risk management — Guidelines.* [ISO page](https://www.iso.org/iso-31000-risk-management.html)
- COSO. *Enterprise Risk Management — Integrating with Strategy and Performance.* 2017. [Site](https://www.coso.org/guidance-erm)

### Peer-track handoff anchors

- `ai-risk-engineer-learning` (level 25 peer) — scoring methodology, impossibility-result derivations, model-card / system-card authorship, RMF composition.
- `ai-privacy-engineer-learning` (level 25 peer) — DP / FL / PET depth, DPIA authorship.
- `ai-infra-security` (level 25 peer) — serving / training-stack threat models.

### Regulations recurring in register entries

- European Parliament and Council. *Regulation (EU) 2022/2065 — Digital Services Act.* [Full text](https://eur-lex.europa.eu/eli/reg/2022/2065/oj) (Articles 27, 38 for recommender transparency and non-profiling).
- European Parliament and Council. *Regulation (EU) 2024/1689 — AI Act.* [Full text](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) (Annex III high-risk categories; Articles 9, 11, 14, 15).
- NYC DCWP. *Automated Employment Decision Tools (LL 144 of 2021).* [Rule page](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page)
- US FTC. *Children's Online Privacy Protection Rule (COPPA, 16 CFR Part 312).* [Rule](https://www.ecfr.gov/current/title-16/chapter-I/subchapter-C/part-312)
- EU GDPR. *Regulation (EU) 2016/679.* [Full text](https://eur-lex.europa.eu/eli/reg/2016/679/oj) (Articles 22, 25, 35 for automated decisions, data-protection by design, DPIAs).
- California CPRA / CCPA. [Statute](https://oag.ca.gov/privacy/ccpa)
- US. *Fair Credit Reporting Act (FCRA).* 15 USC § 1681. [Statute](https://www.ftc.gov/legal-library/browse/statutes/fair-credit-reporting-act)
- mod-112 chapter 09 of this track — the full obligation-to-engineering-artefact map.

## Learning reviews + decision journal (chapter 07)

- Daniel Kahneman. *Thinking, Fast and Slow.* Farrar, Straus and Giroux, 2011. (System-1 / System-2, calibration, the psychological base for decision journalling.)
- Philip Tetlock. *Expert Political Judgment: How Good Is It? How Can We Know?* Princeton University Press, 2005. [Site](https://press.princeton.edu/books/paperback/9780691175973/expert-political-judgment)
- Philip Tetlock, Dan Gardner. *Superforecasting: The Art and Science of Prediction.* Crown, 2015.
- Annie Duke. *Thinking in Bets.* Portfolio, 2018. (Decision-journal practice in a broader frame.)
- Robyn Dawes. *House of Cards: Psychology and Psychotherapy Built on Myth.* Free Press, 1994. (For the "calibration over narrative" argument.)
- Google SRE. *Postmortem Culture: Learning from Failure.* [Chapter 15 of the SRE Book](https://sre.google/sre-book/postmortem-culture/) (the blameless-post-mortem framing adapted to recsys-shaped failures in chapter 07).
- Etsy. *Blameless PostMortems and a Just Culture.* [Blog](https://www.etsy.com/codeascraft/blameless-postmortems/)
- mod-110 of this track — evaluation + online experimentation (the source of launch-review material).
- mod-111 of this track — serving + MLOps (the source of failure-review material).

## Mentorship + promotion rubric (chapter 08)

- Will Larson. *Staff Engineer.* 2021. [Site](https://staffeng.com/) (observable-artefact framing for IC-staff altitude).
- Tanya Reilly. *The Staff Engineer's Path.* O'Reilly, 2022. [O'Reilly](https://www.oreilly.com/library/view/the-staff-engineers/9781098118723/)
- Camille Fournier. *The Manager's Path.* O'Reilly, 2017. (For the EM-counterpart perspective, chapter 09 boundary.)
- Lara Hogan. *Resilient Management.* 2019. [Site](https://larahogan.me/management/)
- The various org-specific ladders published publicly (CircleCI, Dropbox, Spotify, Rent the Runway, Patreon — see [progression.fyi](https://www.progression.fyi/)) — as structural references for how observable-ladder documents are written, not as prescriptions.

## Boundaries — principal and EM (chapter 09)

- `principal-ml-engineer-learning` (level 50, this ecosystem) — the continuation upward curriculum.
- `ai-infra-team-lead-learning` (level 40 peer, EM path) — the continuation sideways curriculum.
- Will Larson. *An Elegant Puzzle: Systems of Engineering Management.* Stripe Press, 2019. [Site](https://press.stripe.com/an-elegant-puzzle) (for the EM-counterpart's view of the three-role model).
- Camille Fournier. *The Manager's Path.* O'Reilly, 2017.
- mod-101 chapter 01 of this track — the role-scope and peer-role map at level 40.

## Cross-module anchors used throughout mod-113

- mod-101 — recsys role and multi-stage architecture.
- mod-103 — features, feature stores, and online/offline parity.
- mod-104 — candidate generation and ANN retrieval.
- mod-105 — deep ranking models and multi-task.
- mod-107 — learning-to-rank and counterfactual evaluation.
- mod-108 — bandits, RL, and exploration.
- mod-109 — LLM and generative recsys.
- mod-110 — evaluation and online experimentation.
- mod-111 — serving, MLOps, continuous training.
- mod-112 — fairness, diversity, calibration, debiasing, privacy, regulated verticals.
