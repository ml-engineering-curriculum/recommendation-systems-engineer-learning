# Build-vs-Adopt — the Training Stack, the Retrieval Stack, and the Generative Trajectory

## Motivation

Every quarterly roadmap (chapter 02) contains at least one decision that is *almost* reversible — you can argue the sprint allocation, re-sequence the dependencies, cancel the milestone — and at least one decision that is *not*: the framework the ranker trains on, the ANN system the retrieval stack runs on, and the trajectory the generative-recsys work commits to. These are the build-vs-adopt calls. They commit several years of maintenance cost, hiring signal, and migration risk. Getting one wrong and reversing it typically costs a full quarter of a platform team.

This chapter is the staff-engineer's defence template for the three build-vs-adopt calls that recur:

1. **Training stack** — TorchRec vs. TFRS vs. NVIDIA Merlin vs. an in-house Monolith-style framework.
2. **Retrieval stack** — FAISS vs. ScaNN vs. HNSW vs. Vespa (and the cloud-managed variants).
3. **Generative-vs-classical trajectory** — how much of the roadmap bets on generative / LLM-driven recsys (mod-109 depth), how much stays on classical two-tower-plus-ranker, and what the migration path between them looks like.

The chapter does not pick for you. The engineering trade-offs are context-dependent and change as each framework ships releases. What the chapter gives you is a *defensible structure* — a memo shape, a set of questions each candidate must answer, and a decision log entry — so when the next-quarter retrospective asks "why did we pick X," the answer is in a document and not in anyone's memory.

## The build-vs-adopt memo

A staff-scope build-vs-adopt memo is three to five pages, written before the decision, circulated for peer review, and filed with the decision journal (chapter 07). Its structure:

```
# Build-vs-Adopt Memo — <Decision>

## 1. Decision
One sentence. "We will <adopt / build / stay on> <system> for the next <horizon>."

## 2. Scope
What surfaces, what teams, what traffic volumes, what regulatory verticals.

## 3. Candidates evaluated
A list, with one paragraph per candidate.

## 4. Evaluation dimensions
For each dimension, a sentence of criteria and a one-line verdict per candidate.
Dimensions (chapter template below).

## 5. The call
The decision again, with the top two to three dimensions that tipped it.

## 6. Reversibility
How much it would cost to reverse this in 2 quarters, 6 quarters, 2 years.

## 7. Monitoring plan
What signals we will watch that would cause a re-opening.

## 8. Peer review
Named engineers and external references read before signing.
```

The evaluation dimensions are the heart of the template. Nine dimensions, evaluated for every candidate:

1. **Primary capability fit.** Does the candidate do the specific thing we need well?
2. **Scale headroom.** Does it survive 10× the current traffic / embedding table size / query volume?
3. **Ecosystem fit.** Does it compose with our serving (mod-111), our feature store (mod-103), our experimentation (mod-110), our training infra?
4. **Hiring signal.** Can we hire engineers who already know it, or is it a six-month onboarding tax?
5. **Vendor and community risk.** Is the maintainer a single company (and which), or is there a healthy open-source community? What is the release cadence? What is the deprecation history?
6. **Total cost of ownership (3-year).** Direct infra cost + engineering maintenance cost + migration cost if we have to leave it.
7. **Regulatory / governance posture.** Does the stack make it harder or easier to produce the artefacts mod-112 requires (parameter-disclosure, bias-audit pipeline, DP-SGD support)?
8. **Reversibility.** How does the exit look? Are the artefacts (trained models, indexes, schema) portable?
9. **Ops profile.** How does it fail? What is the on-call experience? Is there an SLA, or is the team on its own when the 3am page fires?

Every candidate gets a one-line verdict on every dimension. The decision tips on the top two or three; the memo names them explicitly.

## Decision 1 — the training stack

The four candidates that recur in a staff-scope recsys-training stack conversation today are:

### TorchRec (PyTorch, Meta)

Meta's open-source PyTorch extension for large-scale recsys training. Primary docs: [pytorch.org/torchrec](https://pytorch.org/torchrec/). Builds on the DLRM lineage (Naumov et al. 2019) and generalises the embedding-table sharding, variable-width batching, and planner pieces that make trillion-parameter embeddings tractable.

Dimension read:

- **Primary fit.** Strong for deep recsys with very large embedding tables; opinionated APIs for sharded embedding, planning, and data loading.
- **Scale.** Proven at Meta scale per the public talks; see the TorchRec documentation and release notes for current coverage.
- **Ecosystem.** Native PyTorch. Composes with TorchServe (mod-111); the HPS (NVIDIA Merlin Hierarchical Parameter Server) interop is non-trivial.
- **Hiring.** Many engineers know PyTorch; fewer know TorchRec specifically. Onboarding cost roughly a month for a mid-level engineer.
- **Vendor risk.** Meta-maintained open source. Public release cadence; community growing.
- **TCO.** Embedding-table sharding saves significant GPU-hour cost at scale; the engineering investment to run it is non-trivial.
- **Regulatory.** PyTorch Opacus (DP-SGD) integration is non-trivial at the sharded-embedding boundary but doable.
- **Reversibility.** Trained models export to PyTorch `nn.Module` + sharded embeddings; the embedding-table portability outside the TorchRec sharding scheme requires conversion.
- **Ops.** Fails like PyTorch fails — stack traces, OOMs, sharding misconfig. On-call engineers who know PyTorch recover quickly.

### TensorFlow Recommenders (TFRS) / TF Ranking

Google's TensorFlow-based stack. Docs: [tensorflow.org/recommenders](https://www.tensorflow.org/recommenders) (TFRS) and [tensorflow.org/ranking](https://www.tensorflow.org/ranking) (TF Ranking). TFRS covers retrieval + ranking patterns; TF Ranking is the learning-to-rank library.

Dimension read:

- **Primary fit.** Strong for teams already on TensorFlow; the retrieval + ranking APIs are opinionated and well-documented.
- **Scale.** Large production deployments at Google and in the Keras / TFX ecosystem.
- **Ecosystem.** Composes with TFX pipelines, TF Serving (mod-111), Keras training loops.
- **Hiring.** TensorFlow-fluent engineers are findable but the market is narrower than PyTorch today.
- **Vendor risk.** Google-maintained; the TF2 era ships steadily but the strategic weight at Google has shifted toward JAX for research work.
- **TCO.** Comparable to TorchRec on infra cost; TFX / Vertex AI integration lowers ops cost on Google Cloud.
- **Regulatory.** TensorFlow Privacy ships DP-SGD; TFX Transform is a tidy artefact for the audit log.
- **Reversibility.** SavedModel is a portable artefact; migration off TF is non-trivial if custom layers are deeply TF-idiomatic.
- **Ops.** Familiar TF-Serving on-call experience; Keras stack traces vary in clarity.

### NVIDIA Merlin

NVIDIA's end-to-end GPU-accelerated recsys stack: NVTabular (ETL), HugeCTR / Merlin Models (training), HPS (Hierarchical Parameter Server, for serving), Triton integration. Docs: [developer.nvidia.com/merlin](https://developer.nvidia.com/merlin).

Dimension read:

- **Primary fit.** Strong if you are already NVIDIA-GPU-first and want end-to-end acceleration. Fits well with DLRM-style baselines (MLPerf Training DLRM-DCNv2 benchmark lineage).
- **Scale.** Designed for billion-parameter models at throughput targets NVIDIA publishes with each release.
- **Ecosystem.** Tight NVIDIA stack coupling (Triton, HPS, GPUs). Composes less cleanly with cloud TPU infra.
- **Hiring.** Smaller fluent-engineer pool than PyTorch / TF; NVIDIA-specific optimisation is a specialised skill.
- **Vendor risk.** Single-vendor (NVIDIA); the open-source components have active commits but the "one company" pattern is a risk the memo must name.
- **TCO.** Strong throughput-per-GPU-hour if the shape fits; migration off is expensive.
- **Regulatory.** DP-SGD is not the native path.
- **Reversibility.** Hardest of the four to reverse — the HPS / Triton serving glue is NVIDIA-specific.
- **Ops.** Specialised but well-supported if you are a paying NVIDIA partner.

### In-house Monolith-style framework

ByteDance's Monolith (open source as of 2022; see the paper Liu et al. 2022, [arXiv:2209.07663](https://arxiv.org/abs/2209.07663)) is the canonical reference for an in-house framework built on the "collisionless hash embedding" design. Several large consumer companies run variants of this pattern internally.

Dimension read:

- **Primary fit.** Strongest if you need exactly the design the paper describes (collisionless embeddings, specific online-learning shape).
- **Scale.** Demonstrated at ByteDance scale.
- **Ecosystem.** By definition, bespoke — composes with whatever you build it to compose with.
- **Hiring.** Nobody comes in knowing your in-house framework. 100 % onboarding tax.
- **Vendor risk.** You are the vendor. Risk is internal attrition.
- **TCO.** Build cost is non-trivial — a multi-engineer-year investment. Maintenance cost compounds; every new PyTorch or TF feature is a decision whether to port.
- **Regulatory.** You control the audit surface — which is good if you have the capacity to build the audit plumbing, and bad if you do not.
- **Reversibility.** Low — once an in-house framework has a large codebase trained against it, exit is a multi-quarter programme.
- **Ops.** You own all of it. No external SLA.

### How to defend the call

The staff engineer's defence is rarely "candidate X is categorically better." It is almost always "for our company's scale / regulatory posture / hiring profile, candidates reduce to X and Y; between X and Y, the deciding dimension is Z; here is the evidence for Z." Three common shapes of defensible call:

- **"Adopt TorchRec, defer the generative-recsys bet until it is clearer"** — defensible when the team is PyTorch-fluent, the embedding-table scale is growing, the roadmap has two-year horizon on classical rankers, and the generative-recsys references are still too thin to invest against. Reversibility is medium; TCO is medium; scale headroom is high.
- **"Adopt TFRS, keep TFX as the pipeline substrate"** — defensible when the team is TF-fluent, the cloud is Google Cloud, and the TFX governance posture is a win against your regulatory load. Same reversibility profile as TorchRec.
- **"Stay on an in-house Monolith-style framework for the retrieval tier, adopt a mainstream framework for ranking"** — defensible when the online-learning shape is a core differentiator and no external framework matches it. The memo names a *maintenance ceiling* — "if TorchRec ships <X> we re-open" — so the in-house commitment is a choice, not a forgotten default.

## Decision 2 — the retrieval stack

Four candidates, with the same evaluation dimensions:

### FAISS (Meta, open source)

[github.com/facebookresearch/faiss](https://github.com/facebookresearch/faiss). The oldest of the open-source ANN libraries; strong for research iteration and self-hosted deployments.

- **Primary fit.** Strong library for ANN indexing and search on GPUs and CPUs.
- **Scale.** Mature at research scale; large-scale production deployments exist but require significant serving glue.
- **Ecosystem.** Python-first; integrates with most ML frameworks.
- **Hiring.** Widely known in the ML community.
- **Vendor risk.** Meta-maintained open source; stable.
- **TCO.** The library is free; the serving stack around it is not.
- **Regulatory.** Neutral — index artefacts are portable.
- **Reversibility.** High — FAISS indexes are standardised, and migrating to another ANN system is mechanically straightforward (re-build the index from embeddings).
- **Ops.** Self-hosted — you own the serving layer.

### ScaNN (Google)

Scalable Nearest Neighbors, see Guo et al. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization* (ICML 2020) and [github.com/google-research/google-research/tree/master/scann](https://github.com/google-research/google-research/tree/master/scann).

- **Primary fit.** Strong for high-recall-at-tight-latency workloads; the anisotropic quantisation is a measurable win on some distributions.
- **Scale.** Proven at Google-scale; public benchmarks show strong recall-latency Pareto.
- **Ecosystem.** Python / TensorFlow native; less native in a PyTorch stack.
- **Hiring.** Smaller fluent-engineer pool.
- **Vendor risk.** Google-maintained; release cadence steady.
- **TCO.** Open-source library; serving infra is on you.
- **Regulatory.** Neutral.
- **Reversibility.** Comparable to FAISS.
- **Ops.** Self-hosted.

### HNSW (algorithm family; multiple implementations — `hnswlib`, `nmslib`, etc.)

Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs* (IEEE TPAMI 2018, [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)). The algorithm; many implementations, including embedded ones in Vespa, Elasticsearch, Redis, Qdrant, Weaviate, Milvus, pgvector.

- **Primary fit.** Graph-based ANN with excellent recall / latency; the de facto choice for many in-memory ANN workloads.
- **Scale.** Scales via sharding; memory-hungry at very large N.
- **Ecosystem.** Multiple implementations with varying API shapes; portability across them is good because the index spec is well-understood.
- **Hiring.** The algorithm is widely known; specific implementations vary.
- **Vendor risk.** Algorithm, not vendor.
- **TCO.** Depends on the implementation.
- **Regulatory.** Neutral.
- **Reversibility.** High.
- **Ops.** Depends on whether you adopt HNSW inside a managed system (Vespa, pgvector, Qdrant, etc.) or run `hnswlib` yourself.

### Vespa (Yahoo, open source)

[vespa.ai](https://vespa.ai/). A full search / recommendation serving system — ANN plus structured filter plus ranking phase in one engine. Not just a library.

- **Primary fit.** Strong when the retrieval workload benefits from in-engine filtering + reranking + structured queries (e.g., inventory-constrained commerce or multi-attribute search).
- **Scale.** Documented at Yahoo and partner scale.
- **Ecosystem.** Replaces several stack layers (ANN index, structured search, first-pass ranker) with one engine; this is a significant architectural commitment.
- **Hiring.** Smaller fluent-engineer pool than any of the library-level candidates.
- **Vendor risk.** Open source, but the maintainer community is narrower.
- **TCO.** High upfront; lower steady-state ops because one system replaces several.
- **Regulatory.** Neutral to positive — Vespa's structured query log is an audit-friendly artefact.
- **Reversibility.** Lower than the library candidates — Vespa queries and schema are system-specific; migration off is a full platform project.
- **Ops.** Vespa-specific; well-documented; a non-trivial learning curve.

### How to defend the call

The retrieval-stack decision is almost always a *library vs. system* decision first and an *algorithm* decision second:

- **"Library + our own serving"** (FAISS or ScaNN embedded in a service) — defensible when you have a serving platform team that wants control, when the workload is "pure" ANN (vector in, top-K out), and when latency / throughput are the binding constraint.
- **"HNSW inside a managed system"** (Vespa / Qdrant / pgvector / Elasticsearch / Redis) — defensible when the workload mixes ANN with structured filtering, when the team is small and does not want to run a custom serving tier, or when the surface is adjacent to an existing search engine.
- **"Vespa as the retrieval + first-pass-ranker engine"** — defensible when the surface genuinely wants in-engine ranking (commerce, structured content), when the team is willing to invest in the Vespa-specific operational craft, and when the architectural commitment matches the two-year roadmap.

Watch the ANN-Benchmarks project ([ann-benchmarks.com](https://ann-benchmarks.com/)) for current recall-latency numbers. Freeze the benchmark at memo-writing time and link to the exact commit so the next retrospective can re-run the same comparison.

## Decision 3 — the generative-vs-classical trajectory

The third build-vs-adopt call is strategic rather than infrastructural. mod-109 covered generative / LLM-era recsys in depth — generative retrieval (Tay et al. *Differentiable Search Index*, NeurIPS 2022; Rajput et al. *TIGER: Transformer Index for Generative Recommender Retrieval*, NeurIPS 2023), LLM-as-ranker patterns, conversational-commerce surfaces where the LLM is the UX. The staff-scope question is: **what fraction of the roadmap commits to generative-recsys, and on what evidence?**

Three defensible shapes of commitment:

### Shape 1 — "classical remains primary, generative is a research-track line item"

The roadmap's default. The core two-tower + deep ranker stack is the production recommender; a research-track investigation line reads the generative-recsys literature, prototypes one or two recipes against production data, and reports back to the roadmap-review meeting each quarter. No production commitment is made.

Defensible when:

- The business metric is competitively strong under the current classical stack.
- The generative-recsys references are still thin in your vertical (e.g., not yet two independent large-scale reproductions matching your use case).
- The ANN / serving infrastructure is the latency bottleneck, not the ranker.

### Shape 2 — "hybrid — classical for retrieval, generative for a specific layer"

The most common shape of a *first* generative commitment. The classical two-tower retrieves; a generative step enters at one surgical layer — a reranker, a cold-start layer, an explanation / recommendation-rationale service, or an LLM-embedding bootstrap for cold items (mod-112 chapter 06 recipe 3).

Defensible when:

- One specific surface problem (cold-start, explanation, structured recommendation prompt) is clearly a generative-shaped problem.
- The latency and cost budget for that layer accommodates an LLM call.
- The regulatory posture allows LLM content in that layer.

### Shape 3 — "generative-retrieval as the retrieval tier"

The TIGER / generative-retrieval bet — the retriever is a generative model that emits semantic IDs or structured item descriptors directly, rather than ANN-over-dense-embeddings. Mod-109 covered this depth.

Defensible when:

- Two or more independent large-scale deployments of the recipe exist and have been publicly discussed.
- Your domain fits (TIGER-style recipes are best-studied on content catalogues with semantic hierarchy).
- The serving substrate can run the generative model at the retrieval latency budget (typically 5–20 ms budget for retrieval today), or your surface tolerates a wider budget.
- The migration path from the existing two-tower is scoped.

The staff engineer's defence is to pick the shape *explicitly* in the memo, state the evidence threshold that would move the commitment from shape 1 to shape 2 (and from shape 2 to shape 3), and name the specific generative-recsys papers and deployed-ranker blogs that are the evidence base. The migration between shapes is slow — budget two to four quarters per transition — and the memo should say what reversibility looks like if the evidence does not materialise.

A common anti-pattern: the exec reads a vendor pitch and asks "why are we not on generative-recsys yet." The staff engineer's answer is the memo — "we are on shape 1; we move to shape 2 when A, B, C; here is the research-track line that is monitoring A, B, C." A memo makes the conversation defensible; absence of a memo makes the conversation a vibe check.

## Three recurring mistakes

1. **Deciding before writing.** The memo is the *reasoning*, not the retrospective. If the memo is being written to justify a decision already made, the peer-review step will fail (or worse, will succeed against the wrong candidate). Write the memo before the call.
2. **One dimension dominates.** "TorchRec, because PyTorch" ignores the other eight dimensions. Even when one dimension is decisive, the memo names the other eight so the next retrospective knows what was considered.
3. **The exit cost is not budgeted.** Reversibility is the dimension most commonly omitted. A five-year commitment that nobody has calculated the exit from is an unbounded liability. State the exit cost explicitly, even when it is "approximately two quarters of platform-team time."

## Linking to peer tracks

The build-vs-adopt call is co-authored with peers:

- `ai-infra-ml-platform` (engineering-manager peer / ML platform team lead) — the team that will own the adopted stack. The memo is their input as much as yours.
- `ai-infra-performance` (level 25 peer, AI Infra family) — serving latency and throughput measurements for the ANN / inference side.
- `ai-infra-security` — the adopted stack's threat model; especially sharp on in-house frameworks.
- `ai-risk-engineer-learning` (level 25 peer) — the regulatory-posture dimension when the stack is used in a regulated vertical.

A memo that does not have at least the ML-platform and the serving-performance peers on the peer-review list is not ready for signature.

## Exercise

Exercise 02 of this module asks you to write a build-vs-adopt memo for one of the three decisions (training stack, retrieval stack, generative-vs-classical). The deliverable is a memo that follows the structure above, with real peer reviewers named, and a specific reversibility calculation.

## Summary

- Three recurring build-vs-adopt decisions at staff scope: the training stack (TorchRec vs. TFRS vs. Merlin vs. in-house Monolith-style); the retrieval stack (FAISS vs. ScaNN vs. HNSW inside a system vs. Vespa); and the generative-vs-classical trajectory (research-track, hybrid, or generative-as-retrieval).
- The memo has a fixed structure (decision, scope, candidates, dimensions, call, reversibility, monitoring, peer review) and nine fixed evaluation dimensions.
- Defensible calls name the two or three dimensions that tipped the decision, not a single-dimension verdict.
- The memo is co-authored with peers (ML platform, performance, security, risk) — unilateral build-vs-adopt calls are the clearest staff-engineer anti-pattern.
- Chapter 04 is next: how the organisational reading cadence keeps the memo's evidence base current.
