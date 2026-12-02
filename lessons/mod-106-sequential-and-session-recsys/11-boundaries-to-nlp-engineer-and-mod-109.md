# Boundaries — `nlp-engineer-learning` and mod-109

## Motivation

A level-40 engineer's job is not to re-derive every component of every architecture they ship. It is to own the recsys-specific choices while consuming — knowingly, with the right abstractions — the depth that peer tracks already provide.

This module touches two large adjacent bodies of work that it deliberately does **not** re-teach:

- **The transformer backbone itself** — multi-head self-attention, layer-norm placement, positional encodings, FlashAttention, mixed-precision training, distributed transformer kernels. That is the territory of `nlp-engineer-learning` (peer track, level 30). SASRec, BERT4Rec, S³-Rec, PinnerFormer all *use* a transformer; none of them *redefines* the transformer. This chapter names what the recsys engineer consumes and what the NLP engineer owns.
- **Generative recsys** — TIGER, HSTU, generative retrieval, LLM-as-ranker, semantic-id decoders. That is the territory of **mod-109** in this same track. The architectural overlap with mod-106 (it is often the same transformer, differently used) is substantial; the *deployment* pattern is different (the generative model emits items, rather than scoring an existing candidate set). This chapter names the boundary.

Naming the boundary is not a boilerplate exercise. A level-40 engineer who claims ownership of transformer-backbone internals is over-reaching — those decisions belong to a peer. A level-40 engineer who defers generative-recsys decisions entirely is under-reaching — they belong to this track at mod-109. The chapter lands the boundary explicitly so the engineer knows where their authority starts and stops.

## Boundary 1 — `nlp-engineer-learning` (peer, level 30)

### What the NLP peer owns

The NLP engineer at level 30 owns the transformer *as a reusable backbone*:

- **Self-attention primitives.** Multi-head scaled dot-product, O(L²) vs. sub-quadratic attention variants, FlashAttention / FlashAttention-2 as the exact-attention kernel of choice.
- **Position encoding.** Absolute (sinusoidal, learned), relative (shaw-style, T5-style), rotary (RoPE), ALiBi. The empirical trade-offs.
- **LayerNorm placement and residual structure.** Post-LN vs. pre-LN; the training-stability implications of each.
- **Mixed-precision training.** FP16 vs. BF16 autocast, loss scaling, master-weight management.
- **Distributed transformer training.** DeepSpeed, Megatron-LM style tensor parallelism, FSDP, activation checkpointing.
- **Backbone evaluation.** Standard NLP metrics (perplexity, downstream task fine-tuning), the engineering mechanics for them.

### What the recsys engineer consumes

The recsys engineer at this track's level 40 uses transformer backbones to build recsys architectures. The *recsys-specific* choices they own:

- **The embedding tables that feed the transformer.** Item-id embeddings, attribute embeddings, positional embeddings over interaction history. Mod-105 chapter 09 (TorchRec sharding) and chapter 10 (collisionless tables) are their domain.
- **The training objective.** Next-item vs. masked-item vs. attribute-contrastive vs. multi-task. Chapters 02 – 07 of this module.
- **The sequence vocabulary.** What events get tokenised, how item ids map to table slots, what the attention budget looks like per request. Chapters 08 – 09.
- **The candidate-set interaction.** Candidate-conditional vs. candidate-independent (chapter 01); how the transformer's output is scored against items (chapter 05).

### Where the boundary gets crossed — a checklist

A recsys engineer *should* reach across to the NLP peer when:

- Deciding to adopt a linear-attention or sparse-attention variant for long sequences (chapter 08 strategy 3).
- Choosing a positional-encoding scheme for sequences longer than the training window (RoPE, ALiBi).
- Debugging training instability in a transformer — gradient spikes, loss divergence, mixed-precision underflow.
- Profiling the transformer kernel's performance on their hardware.

A recsys engineer *should not* reach across when:

- Deciding the next-item vs. masked-item training objective — that is a recsys decision.
- Deciding the candidate scoring / loss — sampled softmax vs. BCE vs. BPR; recsys.
- Deciding the embedding-table storage layer — recsys.
- Deciding the sequential-modelling standard for an organisation — recsys.

### How to engage the NLP peer

The *healthy* engagement pattern is: *the NLP peer owns the backbone API; the recsys engineer consumes it as a composable primitive*. Concretely:

- Transformer blocks are imported from an NLP-owned library (Hugging Face transformers, PyTorch's `nn.TransformerEncoder`, or an internal NLP-peer library). The recsys engineer does not fork them.
- Positional encoding variants are configurable options on the backbone — the recsys engineer selects, not implements.
- Long-sequence attention variants (FlashAttention, Linformer) are plug-in attention kernels — the NLP peer supplies the kernel; the recsys engineer configures it into the block.

If the recsys team ends up re-implementing FlashAttention from scratch, the boundary has been violated and it is costing the organisation money. Open a cross-team ticket, not a fork.

## Boundary 2 — mod-109 (generative recsys, this track)

### What mod-109 owns

mod-109 covers the *generative* sequential recsys line:

- **Semantic-id decoders.** TIGER (Rajput, Mehta, Singh et al., *Recommender Systems with Generative Retrieval*, NeurIPS 2023): items are quantised into semantic tokens via a learned residual-quantiser; a transformer decoder generates the semantic-id sequence autoregressively. The next-item recommendation is "decode the next token sequence".
- **HSTU — Hierarchical Sequential Transduction Unit.** Zhai, Liao, Liu, Wang, Li, Liu, Gao, Xue, Lam, Wang, Shah, Bu, Nagarkatti, Lu, Luo, Natesan, Yue, Huang, Yan, Rao, Mittal, Ananthakrishnan, Keerthi, Zhai, Xie, Sridharan, Yu, Li, Puvvada, Eisenschlos, Cheng, Chen, Mohan. *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations.* ICML 2024. A new transformer primitive engineered specifically for recsys scale, replacing scaled-dot-product attention with a transduction-friendly block.
- **LLM-as-ranker / prompt-based recommendation.** Using a pretrained large language model to rank items from text descriptions, as a complement or alternative to a trained recsys ranker.

### What mod-106 owns

mod-106 is about *encoder* architectures that read item sequences and produce user representations or rankings. It does not generate items — it scores or encodes them. The architectures in this module operate on an existing item vocabulary and either (a) score candidates against the encoded user state (chapters 05 – 07) or (b) produce a user vector for retrieval ANN or ranker consumption (chapter 08).

### The architectural overlap

A SASRec is "a causal transformer over item ids with a next-item prediction loss". Change the item ids to semantic tokens, add a quantiser on the item side, and you have the backbone of TIGER. The overlap is genuine; the deployment is different:

- **mod-106 transformer.** Serves as a user-side encoder; scores against candidate items via dot-product; retrieval is ANN over item embeddings; ranker is a DLRM-shape network with the transformer's output as a user feature.
- **mod-109 generative model.** Serves as a next-item generator; emits semantic tokens that re-constitute an item id; replaces or augments the retrieval stage.

The boundary is drawn at the **deployment contract**, not the architecture. mod-106's transformers slot into mod-104's retriever user tower or mod-105's ranker user slice. mod-109's transformers *replace* or *augment* mod-104's retriever itself. A level-40 engineer who wants to adopt a generative recsys decides to cross from mod-106 to mod-109 at the retrieval-stage interface, not at the transformer-block interface.

### When to cross

Reach for mod-109 when:

- Your retriever already uses a transformer user tower (this module), and you are considering whether a generative item decoder is a better retrieval pattern than ANN over learned item embeddings.
- You have an LLM infrastructure in-house and are considering an LLM-as-ranker experiment.
- Your catalogue is open-world (unbounded item universe) and a generative decoder over semantic ids extends further than a discrete-id retrieval index.

Do not cross for:

- Improving a ranker's user-slice. That stays in this module.
- Scaling a transformer to longer sequences. Chapter 08 of this module covers it.
- Replacing a GRU with a transformer. SASRec (chapter 05) in this module, not a generative model in mod-109.

### The chapter 10 standard's output on this boundary

A level-40 engineer's standard (chapter 10) should name — explicitly — the current organisation's position on mod-109 adoption. The three positions:

- **"Not adopted"** — the default. mod-106 covers all sequential modelling in the current stack. Standard says so.
- **"Under evaluation"** — mod-109 is being investigated for a specific surface. Standard names the surface, the owner, and the comparator (SASRec + DIN baseline from mod-106).
- **"Adopted"** — generative recsys is in production for retrieval or ranking. Standard names *where* and *under which training ownership* (sequential-model team vs. LLM team vs. shared).

Failing to name the position is leaving the organisation without a clear answer to "are we using a generative recsys", which produces duplicated teams and unclear ownership.

## Summary

- `nlp-engineer-learning` (peer, level 30) owns the transformer backbone — self-attention primitives, positional encodings, LayerNorm placement, long-sequence attention variants (FlashAttention, Linformer), mixed-precision and distributed-training infra. The recsys engineer *consumes* these as composable primitives.
- The recsys engineer owns the recsys-specific choices on top — embedding tables, training objectives, sequence vocabulary, candidate-set interaction, the sequential-modelling standard. Mod-106 does not re-derive the transformer; it specialises it for sequential recsys.
- mod-109 (generative recsys) overlaps architecturally with mod-106 — the transformer block is shared — but differs in the *deployment contract*. mod-106's transformers feed retrieval user towers and ranker user slices; mod-109's generate items and replace or augment retrieval itself.
- The level-40 engineer's standard (chapter 10) must name its position on mod-109 adoption: not adopted, under evaluation, or adopted (with named ownership).
- A healthy boundary means the recsys engineer opens a cross-team ticket rather than forking NLP-peer code, and names the mod-109 ownership rather than quietly letting an LLM team own a slice of the recsys stack.

This chapter closes the module. mod-107 (learning-to-rank and counterfactual evaluation) builds on top of the sequence-encoder user representations developed here; mod-108 (bandits and exploration) treats the sequence model's output as the exploitation score.
