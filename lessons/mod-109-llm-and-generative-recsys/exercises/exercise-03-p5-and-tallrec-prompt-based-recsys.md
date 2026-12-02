# exercise-03: P5 and TallRec — Prompt-Based LLM Recsys Baseline

**Estimated effort:** 3 hours

## Objective

Build the smallest usable prompt-based LLM recsys baseline — in the shape of TallRec (Bao et al., RecSys 2023; [arXiv 2305.00447](https://arxiv.org/abs/2305.00447)), informed by P5 (Geng et al., RecSys 2022; [arXiv 2203.13366](https://arxiv.org/abs/2203.13366)) — on a content-rich small-catalog dataset, and compare it head-to-head against a well-tuned classical sequential baseline.

The goal is not to publish. The goal is to understand, from your own numbers, where prompt-based LLM recsys actually wins, where it loses, and at what cost. The write-up is the artefact that lets you answer the stakeholder question *"why not just prompt GPT-4?"* with calibrated evidence rather than a hot take.

## Prerequisites

- Chapter 03 of this module.
- Mod-106 on sequential recsys (at least enough to run a SASRec baseline).
- Working PyTorch / transformers / peft environment and ~1–2 GPU-hours on a consumer card (16 GB+ recommended if you want to LoRA-tune a ~7B model; smaller open-weights models are fine).
- Access to a small content-rich recsys dataset: MovieLens-1M or Amazon Reviews 5-core *Books* are the obvious picks.

## Steps

1. **Pick a backbone (~5 min).** Any pretrained open-weights instruction-tuned LLM in the ~7–8B class that fits your GPU — the specific choice is less important than the fact that it is an instruction-tuned model. Document the exact checkpoint and version.
2. **Build the instruction dataset (~30 min).** On your chosen split, construct instruction examples in two shapes, following the TallRec template:
   - *Binary:* `"User has liked: {liked_titles}. User has disliked: {disliked_titles}. Will the user like {target_title}? Answer yes or no."`
   - *Next-item:* `"User's watch history: {history_titles}. From this candidate list: {candidates}, which item will the user most likely engage with next?"`
   Keep instruction set size modest — 1K–10K examples is enough to see the TallRec effect. Document the sampling strategy (how are "disliked" titles chosen? how are candidates chosen?).
3. **LoRA-tune the backbone (~1 h).** Apply LoRA (`r=8` or `r=16`, `alpha=16`, standard attention target modules) and train for 1–3 epochs on the instruction set. Learning rate in the `1e-4` to `3e-4` range is the usual starting point. Save the adapter; do not modify base weights.
4. **Train the classical baseline (~30 min).** SASRec on the same split, same evaluation protocol. Use the standard leave-one-out with the last item in each user sequence held out.
5. **Evaluate both under full-rank protocol (~30 min).** Recall@10 and NDCG@10 for each system, over the full catalog (no sampled negatives). Per-slice decomposition: overall, head (top-10% most-popular items), tail (bottom-50% items), cold-start (items with few training interactions). For the LLM baseline, be explicit about the scoring protocol (score each candidate independently with a log-prob, or generate top-K; document the exact choice).
6. **Measure cost (~15 min).** Report, for each system: training wall-clock, inference wall-clock per user at serve time, and (for the LLM) an order-of-magnitude dollar cost per 1K predictions if served from a managed API or self-hosted. The per-request cost difference is often several orders of magnitude; your write-up should state the exact ratio you observed.
7. **Write up (~15 min).** A tight report answering:
   - Which system wins on which slice?
   - At what cost delta?
   - What is the explicit rejection or acceptance of a prompt-only serving architecture for this surface?
   - Which of the three "why not just prompt GPT-4" arguments from chapter 03 does your evidence support or refute?

## Starter guidance

- The sampling strategy for negative/unliked titles is the single biggest hyperparameter in the TallRec recipe. "User has disliked" titles that are actually cold-start popular items will produce a different model than "user has disliked" titles that are tail items. Pick one strategy, document it, and note that the choice matters.
- At catalog > 10³, you cannot fit the full candidate list in-prompt. Pre-filter candidates with a cheap retriever (BM25 or a frozen sentence-encoder nearest neighbour) and have the LLM rerank. Report the top-K at which you pre-filter.
- When the LLM is scoring binary yes/no, use the log-prob of the "yes" token (relative to "no"), not greedy decoding. Greedy decoding loses the calibration you need for ranking.
- Do not report sampled metrics. Full-rank evaluation on these small catalogs takes seconds; do not take the shortcut.

## Acceptance criteria

- A runnable repo or notebook with a one-command "reproduce" entry point for both systems.
- Documented instruction-set construction, including the sampling strategy for disliked/negative titles and for candidate lists.
- Recall@10 and NDCG@10 reported under full-rank evaluation for both LLM-baseline and SASRec, per slice (overall, head, tail, cold-start).
- Cost table: training wall-clock, inference wall-clock per user, approximate dollar cost per 1K predictions for the LLM path.
- Written answer to "why not just prompt GPT-4" for your surface, grounded in your numbers and in the three chapter-03 arguments.
- Any benchmark number you did not measure yourself is annotated with `<!-- needs-research: ... -->`.

## Stretch goals

- Add a *zero-shot* comparison: ask the same backbone to do next-item recommendation with no LoRA tuning. Report the delta. This isolates the value of the instruction tuning versus the backbone's prior knowledge.
- Ablate the pre-filter retriever: BM25 vs a frozen sentence-encoder nearest-neighbour vs a classical two-tower baseline. Report the metric delta downstream.
- Reproduce one P5-shape task (rating prediction or review summary) and report whether the unified text-to-text framing pays off relative to a task-specific baseline.
- Instrument hallucination: how often does the LLM return an item not in the candidate list, or produce an invalid title? A high rate undermines the serving story — report the number.
