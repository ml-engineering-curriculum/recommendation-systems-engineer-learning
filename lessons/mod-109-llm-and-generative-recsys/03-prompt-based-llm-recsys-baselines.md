# Prompt-Based LLM Recsys Baselines — P5, TallRec, InstructRec

## Motivation

TIGER (chapter 01) and HSTU (chapter 02) both *train a new sequence model from scratch* on recommendation data. A parallel research line asks the opposite question: can a pretrained general-purpose LLM, prompted or lightly tuned, do recommendation well enough to be competitive with classical rankers? This chapter introduces that line.

You should be able to place P5, TallRec, and InstructRec against one another and against the classical cascade, know where each actually wins and where each falls over, and use the Fan et al. survey as the map for the rest of the literature when a stakeholder asks about "LLM recsys".

These are **baselines in two senses**. They are the reference you compare your own LLM experiments against, and they are the reference you compare a classical ranker against when someone asks "why not just prompt GPT-4". The honest answer to that question — stated precisely, with citations — is a staff-altitude deliverable, not a hot take.

## The research line in one paragraph

Three waves overlap chronologically but are conceptually distinct:

1. **Text-to-text framing (P5).** Recast every recsys task — rating prediction, sequential recommendation, explanation, review summarisation, direct recommendation — as a text-in / text-out task with a shared prompt template, and pretrain / fine-tune a single T5-style model to serve them all.
2. **Instruction tuning for recommendation (TallRec, InstructRec).** Start from a pretrained general-purpose LLM (LLaMA-shaped), apply lightweight instruction tuning on recommendation-style prompts, and show that the resulting model can beat or match classical sequential baselines on the small-to-medium catalogs where a prompt fits.
3. **Zero-shot / few-shot prompting (various, 2023+).** Ask a frontier LLM to recommend from a candidate list in-prompt, with no gradient updates. Often surprisingly good on cold-start, often terrible on tail distribution, and extremely expensive per request.

The Fan et al. survey (*Recommender Systems in the Era of Large Language Models (LLMs)*, IEEE TKDE 2024; [arXiv 2307.02046](https://arxiv.org/abs/2307.02046)) is the one survey to actually read; it taxonomises the space into "LLM as feature extractor", "LLM as recommender", and "LLM as controller/agent" and is a reliable orientation document even as newer papers appear.

## Core concept 1: P5 — "Recommendation as Language Processing"

Geng et al., *Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt & Predict Paradigm (P5)*, RecSys 2022; [arXiv 2203.13366](https://arxiv.org/abs/2203.13366).

**What P5 does.** A T5 backbone is trained on a battery of recsys tasks phrased as text:

- *Rating prediction:* `"What rating would user_23 give to item 'The Shining'?"` → `"4"`.
- *Sequential recommendation:* `"User_23 has interacted with item_5, item_71, item_2. Recommend the next item."` → `"item_11"`.
- *Direct recommendation:* `"Pick the item user_23 is most likely to click from [item_5, item_71, item_2]."` → `"item_71"`.
- *Explanation / review / summary:* free-text outputs.

All tasks share a prompt template, one shared vocabulary (which includes item-ID tokens), and one set of weights. The paper's claim is that the unified model is competitive with purpose-built baselines on each task.

**What P5 teaches at a level-40 altitude.**

- The *framing* — text-to-text unification across recsys tasks — is more durable than the specific T5 weights. Modern replacements (open LLM backbones, fine-tuned instruction models) can be swapped in without touching the task schema.
- The *item-ID tokens* are treated as opaque symbols. P5 does not have TIGER's semantic-ID structure, so it generalises poorly to cold items. The TIGER insight — give the generator semantic structure over the vocabulary — is a natural complement, not a competitor.
- The *evaluation* is on the same Amazon Reviews splits used in sequential-recsys papers. The Krichene-&-Rendle caveat from mod-101 applies: sampled-metric numbers on these benchmarks overstate deltas. When you reproduce, verify under full-rank evaluation.

## Core concept 2: TallRec — instruction-tuning a LLaMA for recommendation

Bao et al., *TallRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation*, RecSys 2023; [arXiv 2305.00447](https://arxiv.org/abs/2305.00447).

**What TallRec does.** Start from a pretrained LLaMA-7B. Build a small instruction-tuning dataset of recommendation prompts — "User has liked the following movies: {list}. User has disliked the following movies: {list}. Will the user like {target}? Answer yes or no." Fine-tune with LoRA (Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022; [arXiv 2106.09685](https://arxiv.org/abs/2106.09685)) on this dataset. Evaluate on sequential-recsys datasets (MovieLens, BookCrossing).

**What it finds.**

- A LoRA-tuned 7B LLaMA beats several classical sequential baselines on these splits at *very* small training budgets (a few hundred to a few thousand instruction examples).
- The gains are strongest in the few-shot regime and shrink as the classical baseline is given more data.
- The model is small enough to run on a single GPU. The approach is *efficient*, not "just throw frontier compute at it".

**Where it does and does not transfer.**

- *Does:* content-rich catalogs with natural-language titles and metadata (movies, books, articles). TallRec rides on the LLaMA prior's knowledge of these items.
- *Does not:* catalogs where item titles are opaque (SKU codes, app bundle IDs), very large catalogs where the full item list cannot fit in the prompt, latency-sensitive surfaces where a 7B forward pass per request is unaffordable.
- *Conceptual sibling:* fine-tuning-engineer-learning (peer, level 30) owns LoRA and instruction-tuning depth. TallRec is a recsys-flavoured application of techniques the fine-tuning-engineer owns in full generality.

## Core concept 3: InstructRec — recommendation as instruction following

Zhang et al., *Recommendation as Instruction Following: A Large Language Model Empowered Recommendation Approach*, 2023; [arXiv 2305.07001](https://arxiv.org/abs/2305.07001).

**What InstructRec does.** Builds a larger and more diverse instruction-tuning dataset covering several recommendation intents — rating prediction, item similarity, user preference elicitation, item retrieval — and instruction-tunes an LLM (Flan-T5-shaped backbones in the paper). The emphasis is on **intent diversity in the instruction mix**, so one model can respond to different recommendation-shaped asks at serve time via instruction phrasing alone.

**Why it matters relative to TallRec and P5.**

- Where P5 fixes a small set of task templates and trains them end-to-end, InstructRec treats the instruction as a first-class input and leans on the LLM's general instruction-following ability. The model surface is closer to how a modern LLM is actually prompted in production.
- Where TallRec optimises one recommendation decision ("will the user like item X"), InstructRec is explicitly multi-intent. A single tuned model can be asked for retrieval, for ranking rationale, for user-profile elicitation, or for similarity, with the instruction string selecting the behaviour.
- The paper is an arXiv preprint; verify the exact numbers against the latest revision and against the Fan et al. survey's placement of it.

## Core concept 4: the Fan et al. survey — your map of the space

*Recommender Systems in the Era of Large Language Models (LLMs)*. The survey taxonomy is worth internalising because it is the one you will reach for when a cross-team stakeholder sends a paper and asks "where does this fit?":

- **LLM as feature extractor.** Chapter 04 and chapter 05 are the deep dive — fine-tuned embedding models producing content features that feed a classical ranker. P5 is partially in this bucket when used purely for embeddings.
- **LLM as recommender.** The generative-retrieval line (TIGER, HSTU) and the prompt-based line (P5, TallRec, InstructRec). The LLM emits an item (or a scoring / ranking distribution) directly.
- **LLM as controller or agent.** The LLM orchestrates the recsys stack — selects retrievers, composes filters, handles conversational commerce. Boundary with `senior-agentic-ai-engineer-learning` (peer, level 40); depth there, not here. Chapter 07 draws the line.

Treat the survey as a *reference you check* when placing new work, not as the authoritative verdict on which approach wins — the field moves fast, and the survey will lag by six to twelve months on specific papers. Its taxonomy is more durable than its benchmarks.

## Concrete baseline recipe

For the smallest usable end-to-end run — the shape exercise 03 asks you to reproduce — a credible stack is:

```python
# 1. Build a two-task instruction dataset on MovieLens-1M or Beauty-5core
instructions = [
    {
        "instruction": "Given the user's watch history: {history}. Will the user enjoy {target}?",
        "label": "yes" if rating >= 4 else "no",
    },
    {
        "instruction": "Given the user's watch history: {history}. Recommend the next movie from: {candidates}.",
        "label": str(target_title),
    },
]

# 2. LoRA-tune a small open-weights LLM
# Choose a model your GPU can actually hold; any ~7-8B class modern open-weights
# instruction model is a reasonable starting point.
model = AutoModelForCausalLM.from_pretrained(BASE)
model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","v_proj"]))
train(model, instructions, epochs=3, lr=2e-4)

# 3. Evaluate under full-rank protocol
for user, holdout in test:
    probs = llm_score_all_candidates(model, user.history, catalog)
    metrics.update(topk_metrics(probs, holdout, k=10))
```

Two staff-altitude disciplines you should bake in:

1. **Report full-rank metrics**, not sampled. The sampled-metric critique (Krichene & Rendle, KDD 2020) is why half the reported deltas in this literature are inflated; your reproduction should not add to that pile.
2. **Report wall-clock and dollar cost per prediction** next to the metric. A 2% NDCG win at 100× classical-ranker latency is a different decision than a 2% NDCG win at the same latency.

## The honest "why not just prompt GPT-4" answer

When a stakeholder asks why the team is not simply prompting a frontier LLM, the staff-altitude response has three parts:

1. **Prompts do not scale to big catalogs.** The full candidate list cannot fit in-prompt beyond O(hundreds) of items. Any serious retrieval must happen upstream of the LLM; the LLM is then at best a reranker, and even that is latency- and cost-prohibitive at consumer-feed QPS.
2. **Zero-shot LLM recommendation has strong popularity bias and weak tail behaviour.** The LLM reflects its training-time popularity signal, not the platform's current catalog and user base. Classical rankers trained on platform-specific signal continue to beat prompt-only LLMs on long-tail retrieval and on cold-item surfacing.
3. **Prompt-based systems lack the evaluation and governance surface classical rankers have.** The A/B framework, calibration, fairness evidence, and the business-metric contract from mod-101 chapter 05 are not free to re-establish on top of a prompt-only system. Chapter 06 is where you turn these points into a build-vs-adopt recommendation.

## Summary

- P5 (RecSys 2022) unifies recsys tasks as text-to-text with a shared T5 backbone — durable framing, opaque item IDs, cold-start weakness.
- TallRec (RecSys 2023) shows that a LoRA-tuned LLaMA-7B beats classical sequential baselines on small content-rich catalogs with very little instruction data.
- InstructRec (2023) scales the instruction mix to multiple recommendation intents, so one tuned LLM serves retrieval, ranking, similarity, and elicitation via instruction phrasing.
- Fan et al.'s *Recommender Systems in the Era of Large Language Models* (TKDE 2024) is the taxonomy to anchor stakeholder conversations against — LLM-as-feature, LLM-as-recommender, LLM-as-controller.
- Prompt-only frontier-LLM recommendation does not scale to real catalogs, carries strong popularity bias, and lacks the evaluation surface classical rankers have; chapter 06 turns this into a defensible build-vs-adopt call.
