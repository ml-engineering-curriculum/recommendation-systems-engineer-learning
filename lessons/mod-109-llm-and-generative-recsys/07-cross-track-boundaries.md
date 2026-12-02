# Cross-Track Boundaries — What You Consume, What You Defer

## Motivation

The LLM-era recsys territory overlaps with four peer tracks in this curriculum. Without an explicit boundary, two failure modes recur: a recsys engineer wastes months reproducing craft a peer owns, or a peer makes a decision that silently breaks the recsys stack because the hand-off was undocumented.

This chapter names each boundary, with the specific peer role, the specific adjacent craft, and the specific artefact the recsys stack consumes from them. It follows the same shape as mod-101 chapter 04 on hand-off contracts, but scoped to the LLM-era surface area.

## The four peer tracks

### 1. `nlp-engineer-learning` (peer, level 30) — deep NLP depth

**What they own.** Tokenisers; attention variants; long-context architectures; retrieval-encoder research; multilingual and multimodal encoders; NLP-specific training infrastructure (data pipelines for web-scale text).

**What you consume.**

- Base encoder checkpoints — the `bge-large`, `e5-base-v2`, `nomic-embed-text-v1` starting points for chapter 04. You pick among their outputs; you do not train them from scratch.
- Tokeniser choices for user and item text. The recsys surface should consume the tokeniser the NLP team recommends for its catalog's language mix.
- Published best practices for mixed-precision training, gradient-checkpointing, and long-context handling.

**What you defer.**

- Training a new encoder architecture from scratch.
- NLP-specific evaluation benchmarks (GLUE, MTEB-style sweeps) beyond spot-checking that a candidate encoder is in the healthy region of the leaderboard.
- Tokeniser design for new scripts or new modalities.

**The boundary in one line.** You fine-tune their encoders on your engagement signal. They do not fine-tune on your engagement signal; that is yours.

### 2. `fine-tuning-engineer-learning` (peer, level 30) — post-training depth

**What they own.** Supervised fine-tuning (SFT), LoRA / QLoRA / adapters (Hu et al., *LoRA*, ICLR 2022; [arXiv 2106.09685](https://arxiv.org/abs/2106.09685)), RLHF / RLAIF, DPO (Rafailov et al., *Direct Preference Optimization*, NeurIPS 2023; [arXiv 2305.18290](https://arxiv.org/abs/2305.18290)), ORPO, instruction-mix curation, alignment and refusal training.

**What you consume.**

- LoRA / QLoRA tooling and best practices — used in chapter 03 (TallRec, InstructRec) and chapter 04 (fine-tuning large encoders).
- Preference-optimisation methods when you have ranking-grade preference data — e.g. a preference pair (A, B) derived from co-engagement can in principle drive a DPO-style objective on a generative recsys backbone.
- Alignment and refusal training recipes when your surface has content-policy constraints that the LLM must honour (kids, regulated verticals).

**What you defer.**

- The deep craft of PEFT choice, hyperparameter sweeps, and training-recipe engineering for general LLM post-training.
- RLHF infrastructure — reward-model training, PPO loops, verifier design.
- Alignment research beyond applying established techniques.

**The boundary in one line.** They own the post-training craft; you own its application to recsys objectives, labels, and evaluation surfaces.

### 3. `rag-engineer-learning` (peer, level 25) — dense-retrieval depth for Q&A

**What they own.** Retrieval-augmented generation pipelines; semantic chunking; hybrid BM25 + dense retrieval; query expansion and rewriting; cross-encoder rerankers for Q&A; chunking and context-assembly strategies; grounding and citation evaluation.

**What you consume.**

- Dense-retrieval infrastructure patterns — ANN systems, bi-encoder + cross-encoder ensembles, hybrid lexical-plus-dense retrieval. These generalise directly to recsys retrieval.
- Evaluation-methodology patterns (Recall@K, NDCG, MRR, MAP) — the metrics are shared; the labels differ.
- Chunking, long-document, and multi-document techniques when your recsys surface involves long items (listings with multi-section descriptions, long videos).

**What you defer.**

- Q&A-specific evaluation — Natural Questions, TriviaQA, MS MARCO, BEIR-style benchmarks. These are not your north star.
- Groundedness and citation metrics for generative QA.
- RAG-specific prompt engineering for answer synthesis.

**The boundary in one line.** They optimise retrieval for answer quality to a query. You optimise retrieval for engagement with an item. The pipeline primitives are the same; the signal, the metric, and the business contract are different.

### 4. `senior-agentic-ai-engineer-learning` (peer, level 40) — agent-driven and conversational commerce

**What they own.** Agent-loop orchestration — plan / act / observe / reflect; tool selection and routing; multi-turn state management; evaluation of agent trajectories; guardrails, policy, and refusal for agent surfaces; conversational-commerce product surface area.

**What you consume.**

- Agent-callable **tool interfaces** to your recsys stack — the agent needs to call retrieval, call ranking, apply filters, return a slate. The tool schema and its latency, cost, and error surface are co-authored with this peer.
- Conversational-surface telemetry — the agent produces trajectory data (user said X, agent reasoned Y, called tool Z, returned W). Some of that trajectory is label for your ranker; some is not. Agree on what crosses.
- Guardrail output — the agent's refusal / escalation classifications are inputs your ranker should respect at render time.

**What you defer.**

- The agent loop itself — orchestration, memory, planning, reflection, tool-use training.
- Conversational-UX decisions — prompt scaffolds, system messages, dialog-state machines.
- End-to-end agent evaluation — tool-use benchmarks, trajectory quality, task completion.

**The boundary in one line.** In an agent-driven surface, the agent is the UX and the recsys stack is a tool. You negotiate the tool contract; they orchestrate the loop. Chapter 06, surface class I, is where this architectural choice gets made for a specific product.

## Working view of the four boundaries

```
                           ┌────────────────────────────┐
                           │  senior-agentic-ai-engineer │
                           │  (peer, level 40)           │
                           │  owns agent loop; your      │
                           │  recsys stack is a tool     │
                           └────────────┬───────────────┘
                                        │
                                        │ tool interface
                                        ▼
┌────────────────────┐    ┌────────────────────────────┐    ┌──────────────────────┐
│  rag-engineer      │    │  Recommendation Systems    │    │  nlp-engineer         │
│  (peer, level 25)  │    │  Engineer (this role)      │    │  (peer, level 30)     │
│  dense-retrieval   │ →  │  LLM-era recsys at scale   │ ←  │  encoder checkpoints, │
│  primitives for    │    │                            │    │  tokenisers, NLP      │
│  Q&A; same tools   │    │                            │    │  training craft       │
│  different signal  │    │                            │    │                       │
└────────────────────┘    └────────────┬───────────────┘    └──────────────────────┘
                                       │
                                       │ LoRA, DPO, SFT, alignment
                                       ▲
                           ┌────────────────────────────┐
                           │  fine-tuning-engineer      │
                           │  (peer, level 30)           │
                           │  post-training craft you    │
                           │  apply to recsys models    │
                           └────────────────────────────┘
```

## What a failed boundary looks like in the wild

Three recurring failure modes to watch for in design review:

1. **"We will train our own embedding model from scratch."** Red flag unless you have a specific reason none of the peer-owned encoders work. The NLP team almost always has a stronger starting point; the recsys team almost always lacks the training data to beat it from zero. Default to fine-tuning an existing checkpoint.
2. **"We will do RLHF on our ranker."** Usually a misapplication of a technique the fine-tuning-engineer owns. Preference data from co-engagement is not the same as ranked-preference labels from human raters; the alignment-training machinery is heavier than the signal justifies. Co-author with them before you commit.
3. **"The chat surface will replace the recsys stack."** The agent is the UX; the recsys stack is the tool. Rebuilding retrieval inside the agent surface loses the multi-stage cascade's offline evaluation, calibration, and governance surface. Push back; keep the recsys stack as the tool the agent calls.

## Summary

- Four peer tracks share the LLM-era recsys surface area: `nlp-engineer-learning` (encoders, tokenisers), `fine-tuning-engineer-learning` (post-training craft), `rag-engineer-learning` (dense-retrieval primitives), `senior-agentic-ai-engineer-learning` (agent orchestration).
- You *consume* each peer's outputs; you do not reproduce their craft. Fine-tune their encoders on your signal, apply their post-training recipes to your models, borrow their retrieval primitives for your objective, expose your stack as a tool to their agent.
- The boundary pattern mirrors mod-101 chapter 04 on hand-off contracts: name the peer, name the artefact, name the invariant, name the escalation.
- Three recurring red-flag anti-patterns: training a new encoder from scratch, running RLHF on the ranker, rebuilding retrieval inside an agent surface. Push back in design review.
- The level-40 collaboration move is to invite the right peer in early — a late peer is a veto, an early peer is a co-author.
