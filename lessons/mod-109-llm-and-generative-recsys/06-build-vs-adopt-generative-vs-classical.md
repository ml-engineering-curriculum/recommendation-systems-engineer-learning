# The Build-vs-Adopt Call — Generative vs Classical vs Hybrid

## Motivation

Chapters 01–05 presented three distinct architectures for an LLM-era recsys stack: generative retrieval and ranking (TIGER, HSTU), prompt-based LLM recsys (P5, TallRec, InstructRec), and the hybrid LLM-feature + classical-ranker pipeline. The level-40 responsibility now is to make the **per-surface call** — which of these three does each surface on your platform get, and when do you revisit the decision?

This is not a modelling question. It is a program-leadership question with modelling inputs. It gets authored into an RFC, signed by your peer leads, defended at a design review, and re-opened on a schedule. The chapter gives you the frame and the explicit-named surfaces where "a 10× cheaper classical ranker is still right at launch".

## Core concept 1: the decision axes

Four axes reliably drive the call. Score your surface on each before you commit to an architecture:

1. **Catalog size and churn.**
   - *< 10⁵ items, slow churn:* prompt-based LLM recsys is on the table (TallRec-shape); hybrid is the default.
   - *10⁵–10⁷ items, moderate churn:* generative retrieval (TIGER-shape) is on the table; hybrid is the default.
   - *10⁸–10¹⁰ items, high churn:* generative retrieval only makes sense with HSTU-level investment; hybrid is almost always the right default.

2. **Data volume (user × action events per day).**
   - *< 10⁸ events/day:* HSTU's scaling-law argument does not clear the bar. Hybrid is the default; TIGER-shape generative retrieval is feasible on medium catalogs.
   - *10⁸–10¹⁰ events/day:* generative retrieval is a legitimate option on individual surfaces. Scaling of a HSTU-shape single model is still ambitious — the compute budget is the gate, not the data.
   - *> 10¹⁰ events/day on one surface:* HSTU-shape single-model replacement is a credible option; the Meta story applies.

3. **Latency budget.**
   - *p99 ≤ 50 ms:* a trillion-parameter generative model is a non-starter without serving investment that is itself a program; hybrid is the default; TIGER-shape generative retrieval is possible with careful decoder sizing.
   - *p99 100–500 ms:* all three architectures are feasible subject to the other axes.
   - *p99 ≥ 1 s (long-form generation, conversational, email send loops):* all three, including a prompt-driven LLM-as-recommender, is in play.

4. **Governance / auditability exposure.**
   - *Low-exposure consumer surface (photos, music carousel):* all three are feasible.
   - *Regulated vertical (finance, insurance, hiring, education, healthcare, kids):* hybrid is the default because per-feature auditability is easier than auditing a generative model. TIGER and HSTU are not disqualified, but the governance cost is a first-class design input. Depth in mod-112; project-103 is a regulated-vertical build.

## Core concept 2: the surfaces where a 10× cheaper classical ranker is still the right answer at launch

This is the explicit named list the module requires you to carry. In each case, the staff-altitude call at launch is **ship the classical ranker, invest in LLM features as follow-up** — not **start with a generative stack**.

### Surface A: a new vertical with no engagement history

A new vertical on an existing platform — an e-commerce platform adding a used-car vertical, a music platform adding podcasts, a food app adding grocery. **Zero engagement data at launch; catalog is a few tens to hundreds of thousands of items.** The right launch stack is a classical two-stage with content-embedding retrieval (fine-tuned per chapter 04) and a lightweight fine ranker. HSTU has no data to scale on; TIGER has no interaction sequences to pretrain the decoder on; prompt-based LLM recsys is latency-expensive and reveals little that a content-encoder baseline does not. The LLM shows up as a feature source; the ranker stays classical. Revisit six months in.

### Surface B: a cold-start-dominated UGC surface at a small platform

A newsletter, podcast, or short-video platform in its first 100K active users. **Catalog is content-rich (good titles, descriptions, transcripts) but engagement is thin and highly skewed to head items.** A classical cascade with a fine-tuned embedding retriever handles the content-vocabulary gap well; a generative retriever would overfit the thin signal. Hybrid; classical ranker; LLM feature.

### Surface C: regulated vertical with per-feature explainability

A credit-card offer surface under FCRA, a job-listing surface under NYC LL 144, a kids-content surface under COPPA, a lending-marketplace surface under ECOA. **Every ranking decision must be defensible against a per-feature audit.** The hybrid pipeline is the default because features are the auditable surface. Generative recsys carries a governance tax that is non-zero at small scale and often not worth paying; prompt-based LLM recsys compounds the hallucination risk. Depth in mod-112; project-103 is the full build.

### Surface D: a transactional search surface with tight p99

A hotel-search surface, a flight-search surface, a product-search surface — anywhere the user issues an explicit query and expects a 50 ms response. **Latency budget rules out a trillion-parameter generative model and most prompt-based systems.** A well-tuned classical ranker with content-embedding features is the architecture. TIGER-shape generative retrieval is on the table if the decoder fits in the latency budget; HSTU is not.

### Surface E: an operationally conservative organisation at the start of its recsys journey

A B2B SaaS adding recommendations. A traditional retailer adding a feed. A healthcare org adding an "articles for you" surface. **The organisation does not yet have the mod-110 experimentation discipline, the mod-111 serving discipline, or the mod-112 governance surface to support a generative stack.** The right call is to ship the classical cascade first — it establishes the operational muscles — and add LLM features in year two. Rushing to generative here is a pattern-matching mistake; the stack is not yet ready for the modelling artefact.

### Surface F: a small surface on a large platform where the classical ranker is already strong

A large platform's niche carousel — "new releases from artists you follow" on a music app, "recently viewed" on a marketplace. **The surface is small enough that model investment does not compound.** Even at Meta scale, HSTU is deployed on the large-volume surfaces where the scaling argument clears; not every surface on every platform gets the generative stack. Pick your surfaces carefully.

In all six surfaces, the honest form of the call is: *the classical cascade plus LLM features captures most of the available upside at a fraction of the cost and risk; revisit the decision when (a) catalog or data scale cross a named threshold, (b) a generative shape gains per-slice evidence not available today, or (c) a program-level investment in serving or governance changes the constraints*.

## Core concept 3: the surfaces where generative is worth the investment

To avoid reading as reflexively conservative, name the counter-cases too:

### Surface G: a flagship feed at a very large consumer platform

Meta's primary discovery feed. TikTok's for-you page. YouTube Home. Catalog > 10⁹; events > 10¹⁰/day; p99 budget was negotiable (and negotiated) when the investment started. **HSTU's scaling-law argument clears; the per-point-of-metric compute spend is justified by the per-point-of-revenue return.** This is the surface class the HSTU paper describes; you are almost certainly not working here, and if you are, this chapter is not where you learn how.

### Surface H: a content-rich, medium-catalog surface with strong tail pressure

An e-commerce long-tail product carousel at a platform with > 10⁸ items, a UGC article feed at a platform with ~10⁷ new items/month, a creator-side discovery surface. **The TIGER shared-prefix generalisation pays off; the catalog is big enough to need a generative retriever but small enough for one to serve cheaply.** TIGER-shape generative retrieval is a legitimate candidate; the hybrid remains the fallback.

### Surface I: a conversational / agent-driven surface

A chat-commerce product, a shopping-assistant agent, a "what should I watch tonight" chat. **The LLM is the interface; the recsys stack is a tool it calls.** The decision here is less "generative recsys vs classical" and more "how do we expose our recsys cascade as a tool to the agent". The classical ranker survives inside the hybrid; the generative story is about the conversational surface. Boundary with `senior-agentic-ai-engineer-learning` — chapter 07 and mod-109-aware project 103.

## Core concept 4: the revisit cadence

A build-vs-adopt call that is not revisited is a frozen call. Set the trigger:

- **Quarterly architecture review** — every surface's architecture is re-opened. Thirty-minute meeting, one-page refresh. The default is "keep". A change of default requires evidence on one of the four axes.
- **Threshold-triggered review.** When catalog, data volume, latency budget, or governance exposure crosses a named threshold, the review is forced regardless of the quarterly cadence.
- **Evidence-triggered review.** When a paper, a competitor shipment, or an internal experiment produces evidence that disturbs a prior conclusion, the review is forced. This is where the mod-101 chapter 06 reading cadence pays off — you spot the disturbing paper early.

The cadence is the artefact; the decisions themselves are expected to be stable most quarters.

## Core concept 5: write the decision down

The exercise-05 deliverable (and the project-level deliverable in project-101) is an architecture-decision-record that names:

1. The surface and its four-axis scores.
2. The chosen architecture (classical / hybrid / generative-retrieval / generative-full-stack) and the explicit *rejected* alternatives with their rejection reasons.
3. The named thresholds that force a review.
4. The evidence the team will collect over the next quarter to disturb or confirm the choice.

ADR-shape documents that leave the choice *and the thresholds that would change it* explicit are far more durable than architecture documents that only describe the chosen state.

## Summary

- The build-vs-adopt call is a per-surface decision on four axes: catalog size, data volume, latency budget, governance exposure.
- Six surface classes where the classical ranker plus LLM features is still the right launch answer: new verticals, cold-start-dominated small UGC, regulated verticals, tight-p99 transactional search, operationally new orgs, and small surfaces on large platforms.
- Three surface classes where the generative investment can clear: flagship consumer feeds at hyperscale, content-rich medium catalogs with tail pressure, and conversational / agent-driven surfaces.
- Write the call as an ADR with explicit rejected alternatives and explicit thresholds for revisiting; set a quarterly + threshold-triggered + evidence-triggered cadence.
- The classical cascade is not the past; it is the correct default for most surfaces on most platforms today. Chapter 02 is the evidence for when that default should give way; chapter 07 handles the agent-driven case; mod-112 handles the governance case.
