# exercise-05: Hybrid LLM-Feature + Classical-Ranker Pipeline

**Estimated effort:** 2 hours

## Objective

Author the build-vs-adopt call for one real recsys surface as an architecture-decision record (ADR), and prototype the smallest possible end-to-end hybrid pipeline on a public dataset so the recommendation is backed by at least one concrete data point.

The ADR is the primary deliverable. The prototype is there to keep you honest — it is easy to recommend architectures in the abstract; writing the code even at toy scale surfaces the contracts and failure modes you would otherwise handwave.

## Prerequisites

- Chapters 05 and 06 of this module (hybrid pipeline + build-vs-adopt frame).
- Mod-101 chapter 04 on hand-off contracts (the ADR format borrows from there).
- Chapter 04 or exercise 04 output — ideally a fine-tuned encoder you already trained; otherwise a stock encoder is fine.
- Working PyTorch / transformers / a lightweight classical ranker implementation (any public DLRM, LightGBM, or XGBoost flavour works; the ranker is not the point).
- ~1 GPU-hour or ~2 CPU-hours.

## Part A — the ADR

1. **Pick a target surface (~10 min).** A real surface you know well, or a credible stand-in. Name:
   - Platform and surface (e.g. "a food-delivery app's 'recommended restaurants' home shelf", "a music app's 'new releases from artists you follow' carousel").
   - Catalog size, catalog churn rate, events per day.
   - Latency SLO.
   - Governance exposure (consumer-benign, regulated vertical, kids-safety, etc.).
2. **Score on the four axes from chapter 06 (~10 min).** Write the scores in a table. Mark any axis where the surface is outside the paper-evidence region for generative recsys.
3. **State the chosen architecture (~5 min).** One of: *classical-only*, *hybrid (classical ranker + LLM features)*, *generative-retrieval (TIGER-shape)*, *generative-full-stack (HSTU-shape)*, or *prompt-based LLM recsys*.
4. **State the three rejected alternatives (~10 min).** For each, name the architecture and the specific reason this surface rejects it in one or two sentences.
5. **Name the review triggers (~5 min).** On what change to catalog size, events per day, latency SLO, or governance exposure would you re-open this decision? Make the thresholds concrete numbers.
6. **Name the quarterly evidence plan (~10 min).** What will the team measure over the next quarter that would disturb or confirm this choice? (E.g. "cold-start retrieval metrics by week", "ranker ablation with LLM feature on vs off, by slice", "competitor paper or shipment landing that disturbs assumption X".)

## Part B — the prototype

Pick the architecture from Part A (or, if you chose *classical-only*, prototype the hybrid shape anyway as the comparison point). On a public dataset (Amazon Reviews, MovieLens, Yelp):

1. **Generate item embeddings (~20 min).** From your fine-tuned or stock encoder (chapter 04 / exercise 04). Cache to disk; tag with the encoder version.
2. **Train a classical ranker without the LLM feature (~20 min).** A small LightGBM or neural ranker on the usual recsys features: user history, item popularity, recency, category one-hots. Report Recall@10 and NDCG@10 under full-rank evaluation.
3. **Train the same ranker with the LLM feature added (~20 min).** Concatenate the LLM item embedding (or a projection of it, or a user-item dot-product scalar) into the feature vector. Same evaluation.
4. **Report the ablation (~10 min).** Per-slice (overall, head, torso, tail, cold-start). State the *size* of the lift and whether it survives on tail and cold-start — the two slices this architecture is supposed to help most.

## Steps combined

1. Write the ADR (Part A).
2. Run the prototype (Part B).
3. Insert the prototype numbers into the ADR under a "First empirical data point" section.
4. Red-pen pass: delete claims not backed by a citation or by your own measurement; mark the rest `<!-- needs-research: ... -->`.

## Starter guidance

- The ADR is the primary deliverable. If you spend more than an hour on the prototype and have not started the ADR, stop and switch.
- Rejected alternatives are the hardest part of an ADR to write honestly. The temptation is to list alternatives you obviously would not pick. Instead, list the ones a reasonable peer might pick, and defeat them on evidence.
- Ablating the LLM feature on a small ranker on a public dataset will usually move tail or cold-start slices a few percentage points. If the number is much larger than that, double-check for data leakage. If it is zero, double-check that the feature actually reached the ranker.
- Do not hide behind "we would also need to do governance work" in the ADR. Either name the governance work as a concrete deliverable with an owner or do not include it. Vague caveats are not evidence.

## Acceptance criteria

- A single markdown ADR, 2–4 pages.
- Four-axis scores for the chosen surface, with concrete numbers (or `<!-- needs-research: ... -->` on any number you cannot supply).
- One chosen architecture and three rejected alternatives, each with a one-to-two-sentence rejection reason.
- Concrete review triggers with numeric thresholds.
- Quarterly evidence plan: at least two concrete metrics or signals the team will monitor.
- Prototype code checked into a repo with a one-command reproduction entry point.
- Ablation table (ranker ± LLM feature), per slice, full-rank evaluation.
- "First empirical data point" section in the ADR tying prototype numbers back to the chosen-architecture defence.
- Every unverifiable claim annotated with `<!-- needs-research: ... -->`.

## Stretch goals

- Author the ADR as a *diff* against an existing architecture document for the same surface (if you have one). The diff is often more honest than a greenfield ADR.
- Extend the prototype with one LLM-derived structured attribute (chapter 05 feature class 2) — topic, intent, or sentiment — and ablate that separately. Which feature class pays off more?
- Draft the serving-time contract for this hybrid pipeline (feature-store schema, version pin, parity test, rollback plan). Mod-101 chapter 04 is the template.
- Tie the decision to a specific governance obligation (e.g. DSA Art. 27 transparency, EU AI Act Annex III risk tier, FCRA explanation) and state how the hybrid architecture satisfies it. Depth lives in mod-112; the pointer belongs here.
