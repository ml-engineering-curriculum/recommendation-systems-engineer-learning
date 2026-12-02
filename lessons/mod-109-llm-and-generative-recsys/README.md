# mod-109-llm-and-generative-recsys: LLM-Era, Generative, and Semantic Recommendation

**Estimated effort:** 14 hours

This module covers the LLM-era shift in recommendation: generative retrieval and ranking (TIGER, HSTU), prompt-based LLM recsys baselines (P5, TallRec, InstructRec), and the hybrid LLM-feature + classical-ranker pipeline that most non-hyperscale teams actually ship. The staff-altitude call the module trains is the per-surface build-vs-adopt decision between the three shapes — and the discipline to name the surfaces where a 10× cheaper classical cascade is still the right answer at launch.

The module assumes mod-101 (role and cascade), mod-104 (retrieval), mod-105 (deep ranking), and mod-106 (sequential recsys). It feeds mod-110 (evaluation and experimentation), mod-111 (serving and MLOps), mod-112 (fairness and governance), and mod-113 (program leadership), and it draws the boundary to four peer tracks: `nlp-engineer-learning`, `fine-tuning-engineer-learning`, `rag-engineer-learning`, and `senior-agentic-ai-engineer-learning`.

## Learning objectives

- Read TIGER (Rajput et al., NeurIPS 2023) — generative retrieval with semantic-ID codebooks — and understand how a codebook-backed decoder can replace a two-stage retrieval + ranking system for a class of surfaces.
- Read HSTU (Zhai et al., ICML 2024) — trillion-parameter generative-recommendation transducers — and know the scaling-law-informed argument for replacing classical rankers with a single generative model.
- Build prompt-based LLM recsys baselines — P5 (Geng et al., RecSys 2022), TallRec and InstructRec (2023) — and read the Fan et al. LLM-for-Recsys survey (TKDE 2024) to place them.
- Fine-tune an embedding model (Sentence-Transformers / E5 / BGE / GTE / Nomic) for semantic retrieval on a recsys corpus; build a hybrid LLM-feature + classical-ranker pipeline where the LLM contributes a content embedding rather than driving the full decode.
- Author the build-vs-adopt call on generative recsys vs. classical two-stage vs. hybrid — and explicitly name the surfaces where a 10× cheaper classical ranker is still the right answer at launch.
- Cite the boundary to `nlp-engineer-learning` (peer, level 30) and `fine-tuning-engineer-learning` (peer, level 30) on deep NLP + post-training depth; to `rag-engineer-learning` (peer, level 25) on dense-retrieval depth for Q&A; to `senior-agentic-ai-engineer-learning` (peer, level 40) on agent-driven conversational commerce.

## Lecture chapters

| # | Chapter | What it covers |
|---|---|---|
| 01 | [TIGER — Generative Retrieval with Semantic-ID Codebooks](01-tiger-generative-retrieval-and-semantic-ids.md) | Semantic IDs via RQ-VAE, seq2seq retrieval, trie-constrained beam search, where TIGER-shape retrieval is and is not attractive. |
| 02 | [HSTU — Trillion-Parameter Generative-Recommendation Transducers](02-hstu-generative-transducers-at-scale.md) | Action-sequence transduction, the HSTU block, scaling laws on recsys data, Meta deployment scope, what it does and does not claim. |
| 03 | [Prompt-Based LLM Recsys Baselines — P5, TallRec, InstructRec](03-prompt-based-llm-recsys-baselines.md) | Text-to-text framing, instruction tuning with LoRA, intent-diverse instruction mixes, Fan et al.'s taxonomy, the honest "why not just prompt GPT-4" answer. |
| 04 | [Fine-Tuning an Embedding Model for Semantic Retrieval](04-finetuning-embedding-models-for-recsys.md) | Why fine-tune, the five reference encoder families, the contrastive-triples + hard-negatives recipe, retrieval-metric evaluation. |
| 05 | [The Hybrid Pipeline — LLM Features Feeding a Classical Ranker](05-hybrid-llm-feature-plus-classical-ranker.md) | Three LLM-feature classes, feature-store integration, ranker training with LLM features, the launch checklist. |
| 06 | [The Build-vs-Adopt Call — Generative vs Classical vs Hybrid](06-build-vs-adopt-generative-vs-classical.md) | Four decision axes, six classical-ranker-wins surfaces, three generative-investment surfaces, revisit cadence, the ADR shape. |
| 07 | [Cross-Track Boundaries — What You Consume, What You Defer](07-cross-track-boundaries.md) | Boundaries to `nlp-engineer-learning`, `fine-tuning-engineer-learning`, `rag-engineer-learning`, `senior-agentic-ai-engineer-learning`; three recurring anti-patterns to push back on. |

## Exercises

| # | Exercise | Effort |
|---|---|---|
| 01 | [TIGER Generative Retrieval Reproduction — Small Scale](exercises/exercise-01-tiger-generative-retrieval-reproduction-small-scale.md) | 3 h |
| 02 | [HSTU Architectural Read and Scaling Notes](exercises/exercise-02-hstu-architectural-read-and-scaling-notes.md) | 2 h |
| 03 | [P5 and TallRec — Prompt-Based LLM Recsys Baseline](exercises/exercise-03-p5-and-tallrec-prompt-based-recsys.md) | 3 h |
| 04 | [Embedding Model Fine-Tune for Semantic Retrieval](exercises/exercise-04-embedding-model-finetune-for-semantic-retrieval.md) | 3 h |
| 05 | [Hybrid LLM-Feature + Classical-Ranker Pipeline](exercises/exercise-05-hybrid-llm-feature-plus-classical-ranker-pipeline.md) | 2 h |

## Structure

- `01-…md` … `07-…md`: lecture chapters.
- `exercises/`: per-exercise prompts.
- `labs/`: long-form hands-on labs (populated in later cycles).
- `quizzes/`: knowledge checks (populated in later cycles).
- `resources.md`: external references.

## What comes next

- **mod-110 — Evaluation and Online Experimentation.** The full-rank evaluation and A/B discipline that this module's exercises lean on operationalises there.
- **mod-111 — Serving, MLOps, and Continuous Training.** The serving and versioning contracts for LLM features (chapter 05) and generative decoders (chapters 01–02) land there.
- **mod-112 — Fairness, Diversity, and Responsible Recsys.** The governance-exposure axis from chapter 06, and the hallucination-risk callout from chapter 05, get full treatment there.
- **mod-113 — Staff-Scope Recsys Program Leadership.** The build-vs-adopt ADR shape from chapter 06 and exercise 05 is operationalised at program scope there.
