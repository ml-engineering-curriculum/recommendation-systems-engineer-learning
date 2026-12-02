# exercise-02: Build-vs-Adopt Defence for the Stack

**Estimated effort:** 2 hours

## Objective

Write a defensible build-vs-adopt memo for *one* of the three recurring staff-scope decisions from chapter 03: the training stack, the retrieval stack, or the generative-vs-classical trajectory. The deliverable is a 3 – 5 page memo that follows the chapter-03 template, with the nine evaluation dimensions scored and the reversibility explicitly budgeted.

The emphasis is on the *structure* of a defensible call, not the specific verdict. A memo that recommends "stay on our current system" is as valid as one that recommends adoption, provided both are defended against the same dimensions.

## Prerequisites

- Chapter 03 of this module.
- Chapter 02 (the memo will link to roadmap milestones).
- Depending on the chosen decision:
  - **Training stack**: mod-105 (deep ranking) and mod-111 (serving + MLOps) for framework-level context.
  - **Retrieval stack**: mod-104 (candidate generation + ANN retrieval) for ANN-system-level context.
  - **Generative-vs-classical trajectory**: mod-109 (LLM / generative recsys).
- One hour of recent reading on the specific candidates (the official docs of TorchRec / TFRS / Merlin / etc., plus one recent engineering blog post or paper).

## Problem statement

Pick one of the three decisions:

### Decision 1 — training stack

Compare TorchRec vs. TensorFlow Recommenders (TFRS) / TF Ranking vs. NVIDIA Merlin vs. an in-house Monolith-style framework for the training stack of a real or hypothesised recsys org (same scenarios as exercise 01 work well). Recommend one for the next 18 – 24 months.

### Decision 2 — retrieval stack

Compare FAISS (self-hosted) vs. ScaNN (self-hosted) vs. HNSW inside a managed system (Vespa, Qdrant, pgvector, Elasticsearch, Redis) vs. Vespa as a full retrieval + first-pass-ranker engine. Recommend one for the next 18 – 24 months.

### Decision 3 — generative-vs-classical trajectory

Decide which of chapter 03's three commitment shapes (research-track only, hybrid, or generative-as-retrieval) your organisation should commit to for the next two to four quarters, and what evidence would move the commitment forward.

## Requirements

### Part A — the memo itself

Write a 3 – 5 page memo following the chapter-03 template exactly:

1. **Decision.** One sentence.
2. **Scope.** Surfaces, teams, traffic volumes, regulatory verticals.
3. **Candidates evaluated.** One paragraph per candidate, naming the official documentation / paper reference.
4. **Evaluation dimensions.** All nine dimensions from chapter 03, with a one-line verdict per candidate on each. Minimum 36 verdict cells for a four-candidate memo; don't skip dimensions.
5. **The call.** The decision restated, with the top two or three dimensions that tipped it named explicitly.
6. **Reversibility.** How much it would cost to reverse this in 2 quarters, 6 quarters, 2 years.
7. **Monitoring plan.** What signals would cause a re-opening of the decision.
8. **Peer review.** Named engineers and external references read before signing.

### Part B — the evidence appendix

Attach two appendices:

- **A1 — the specific references read.** At least five references total: two from peer-reviewed venues (ACM RecSys / KDD / WWW / SIGIR / CIKM / NeurIPS / ICML), two from deployed-ranker engineering blogs, and one from the official documentation of each candidate under consideration. For each reference, a one-paragraph summary and a note on which dimension it informed.
- **A2 — the reversibility calculation.** A back-of-envelope for exit cost in engineer-weeks for each of (a) 2 quarters from now, (b) 6 quarters from now, (c) 2 years from now. If the exit cost is "we don't know," name the specific unknown and the thing you would do to resolve it.

### Part C — peer-review simulation

In a half-page appendix, name two specific peers (by role, not necessarily by name) who would be on the peer-review list in chapter 03's step 8. For each:

- The dimension they would scrutinise most.
- The strongest objection they would raise, written as if you heard them raise it.
- Your response to that objection.

Suggested peer roles (not exhaustive):

- The ML-platform team lead who will own the adopted stack.
- A level-25 AI-infra-performance engineer, on the serving-latency dimension.
- A level-25 AI-infra-security engineer, on the vendor / threat-model dimension.
- A level-25 AI-risk engineer, on the regulatory-posture dimension.
- A level-40 peer staff engineer on an adjacent team.

### Part D — the one-paragraph reflection

Close with one paragraph naming:

- The one dimension on which your evidence is weakest.
- The specific research or benchmark you would run to strengthen it.
- The deadline by which you would run it if the committee requested.

## Starter guidance

- **Write the dimensions table first.** Before writing section 5 (the call), fill in the dimension-by-candidate verdict cells. The call often becomes obvious from the table; if it does not, one or two dimensions are the likely tipping point, and the memo's section 5 should name them.
- **Freeze your benchmark references.** If you cite ANN-Benchmarks or an engineering blog post, cite a specific commit / date so the next retrospective can re-run the comparison. The chapter-07 learning-review culture depends on this.
- **Don't force a build.** The chapter deliberately framed "in-house Monolith-style" as a candidate because it is a defensible choice on some axes — but the memo must honestly score the hiring, maintenance, and reversibility dimensions. Building defensibly is rare; defending a build dishonestly is more common and costs a quarter when the retrospective lands.
- **Name a specific generative-recsys reference by paper.** If you are writing Decision 3, cite the Rajput et al. *TIGER* paper (NeurIPS 2023), the Tay et al. *Differentiable Search Index* paper (NeurIPS 2022), or similar — not "generative recsys papers." The precision is what makes the memo defensible six months later.

## Acceptance criteria

- The memo has all eight sections of the chapter-03 template.
- All nine evaluation dimensions are scored for every candidate (minimum 36 verdict cells for a four-candidate memo).
- Reversibility is budgeted at three horizons (2q / 6q / 2y) with engineer-weeks estimates.
- At least five references are attached in the evidence appendix, split across peer-reviewed venues, engineering blogs, and official docs as described.
- The peer-review simulation names two specific peer roles with objection + response.
- The reflection names the weakest-evidence dimension and the research that would strengthen it.

## Stretch goals

- **Two decisions.** Write the memo for two of the three decisions. The second memo often exposes trade-offs the first did not.
- **A minority-opinion appendix.** Attach a half-page "minority opinion" written as if a peer disagreed strongly with the call. This is the pre-rebuttal that often strengthens the real review.
- **Decision-journal entry.** Attach a chapter-07-template decision-journal entry for the decision, with a numerical confidence on the prediction. In twelve months, re-read the entry and compare.
- **Reproduce the ANN-Benchmarks curve.** If you wrote Decision 2 (retrieval stack), reproduce a specific recall-latency measurement from [ann-benchmarks.com](https://ann-benchmarks.com/) on your own hardware for your top two candidates, and append the chart to the memo.
- **Interview a peer.** If you have access to engineers at companies that run the candidate you are leaning toward, do a 20-minute interview and attach the notes. Primary-source evidence beats blog posts.
