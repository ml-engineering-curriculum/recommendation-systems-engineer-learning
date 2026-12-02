# exercise-02: Multi Stage Recsys Architecture Diagram For One Surface

**Estimated effort:** 2 hours

## Objective

Produce a stage-by-stage diagram of the recsys pipeline for one specific product surface, grounded in the canonical cascade from chapter 02 and anchored to a real published reference from chapter 03. The output is a diagram the team could use as the shared mental model during a design review.

## Prerequisites

- Chapters 02 and 03 of this module.
- Chapter 01 to pick a surface at the right altitude (one surface, not an entire platform).

## Steps

1. **Pick a surface and a public anchor.** Choose one real recommendation surface — YouTube home feed, Netflix homepage, Pinterest home feed, LinkedIn feed, TikTok For You, Airbnb search, DoorDash store carousel, Instacart "Buy it again", Spotify Daily Mix, or equivalent. For each, there is at least one published paper or engineering blog post to anchor to; pick that as your primary reference.
2. **Draft the stages.** Starting from the canonical cascade in chapter 02 (event logging → feature store → candidate generation → coarse ranking → fine ranking → reranking → policy / serving), draw the stages as a left-to-right pipeline. Omit stages that the surface does not have and justify each omission in a note next to the diagram.
3. **Label each stage.** For each stage, write a one-line answer to:
   - What is the stage's *job* (input → output)?
   - What is the stage's *typical* cardinality (number of candidates in / out)?
   - What is the stage's *typical* latency budget?
   - What is the stage's *training label / loss* (chapter 02 table)?
   - What is the stage's *owning peer* (chapter 04) — who provides what the stage consumes?
4. **Annotate the deltas from canonical.** Note at least two places where your chosen surface deviates from the canonical cascade in chapter 02 (e.g. "no coarse stage because catalog is ≤ 10⁴ eligible items," "multi-interest retrieval with five parallel retrievers," "reranking enforces real-time inventory feasibility"). Cite your public reference for each delta.
5. **Mark the hand-offs.** On the diagram, mark the three or four hand-off boundaries from chapter 04 that are most load-bearing for this surface (event schema, feature store, serving kernels, release pipeline). For each, name the SLO that would wake someone up.
6. **One-paragraph commentary.** Below the diagram, write a short paragraph explaining what you would change about the pipeline if the latency budget were halved, if the catalog grew 10×, or if a new regulatory requirement (DSA Art. 27 / 38, EU AI Act Annex III) came into scope.

## Acceptance criteria

- One diagram file (Mermaid, Excalidraw, draw.io export, or hand-sketch scan; a plain markdown ASCII diagram like the one in chapter 02 is acceptable).
- Every stage carries the five labels (job, cardinality, latency, training label, owning peer) or an explicit "N/A" with justification.
- At least two deltas from canonical are annotated, each with a citation.
- At least three hand-off boundaries are marked with SLOs.
- The commentary answers the three "what if" prompts.
- The chosen surface is specific enough that a reader can look at the diagram and recognise the real product it describes.

## Stretch goals

- Produce two versions of the diagram — "today" and "two years from now" — and note the migrations required to go between them.
- Walk the diagram through to a peer in a different track (CV, agentic, infra) and get their questions; iterate the diagram against their confusion.
- Add a "failure-mode overlay" that marks, for each stage, the most common production incident shape (stale embedding, dedup error, calibration drift, late events, serving-kernel regression).
