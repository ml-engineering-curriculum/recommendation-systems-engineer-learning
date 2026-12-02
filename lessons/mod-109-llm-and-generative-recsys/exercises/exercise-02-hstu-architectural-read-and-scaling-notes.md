# exercise-02: HSTU Architectural Read and Scaling Notes

**Estimated effort:** 2 hours

## Objective

Produce a four-to-six-page architectural read of HSTU (Zhai et al., *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations*, ICML 2024; [arXiv 2402.17152](https://arxiv.org/abs/2402.17152)) that a staff peer could review in ten minutes and come away able to defend a build-vs-adopt call on a specific real surface.

This is not a book report. It is the artefact you would land in your team's design-review channel the week a competitor publishes a generative-recsys result. The write-up must answer: *what does this paper actually claim, what does it not claim, what are the preconditions for the claim to transfer, and should our surface X start an investment toward this shape in the next quarter?*

## Prerequisites

- Chapter 02 of this module.
- Chapter 01 (TIGER) for context on the generative-retrieval line.
- Chapter 06 for the four-axis build-vs-adopt frame.
- Mod-105 (deep ranking) and mod-106 (sequential recsys) for baselining vocabulary against classical sequence models.
- The [HSTU paper](https://arxiv.org/abs/2402.17152), with time budgeted to read it properly rather than skim.

## Steps

1. **Read the paper end-to-end (~45 min).** Focus on the framing section (generative recommendation as action-sequence transduction), the HSTU block definition, the scaling-law experiments, and the online-experiment section. Skim the appendix on first pass.
2. **Place the paper against prior sequential recsys (~15 min).** Draft a table that maps HSTU against SASRec (Kang & McAuley, ICDM 2018), BERT4Rec (Sun et al., CIKM 2019), PinnerFormer (Pancha et al., KDD 2022), and the DLRM / DCN v2 ranker baseline from mod-105. Columns: architecture family, training objective, scale at which it was reported, surface it was deployed on, what it replaces.
3. **Extract the scaling-law claim (~15 min).** Transcribe (or describe faithfully) the loss-vs-compute curve the paper reports on recommendation data. State explicitly: the compute range shown, the data range shown, the model size range shown. Any claim that extrapolates past the shown range is a `<!-- needs-research: ... -->` candidate.
4. **Pick a target surface (~5 min).** Choose a real recsys surface you know — your employer's, one documented in the industry references in mod-101 chapter 03, or a public reference such as NVIDIA Merlin's example notebooks. Name it concretely: platform, surface, catalog size, events per day, latency SLO, governance exposure.
5. **Score the surface on chapter 06's four axes (~15 min).** Catalog size, data volume, latency budget, governance exposure. Explicitly cross-reference HSTU's demonstrated regime; mark any axis where the surface is outside the paper's evidence region.
6. **Write the recommendation (~30 min).** Four-to-six pages (tight, not padded):
   - *Summary of the paper's claims.* What it does and does not claim.
   - *Preconditions for transfer.* Data volume, compute budget, serving infrastructure, governance tolerance.
   - *Surface characterisation.* Four-axis score for your chosen surface.
   - *Recommendation.* One of: (a) *ignore this quarter*, (b) *monitor — set a review trigger on axis X crossing threshold Y*, (c) *invest in the sequence-modelling direction without the HSTU scale* (a mod-106-shape move), (d) *invest in a HSTU-shape single-model replacement with explicit precondition work in Q__*.
   - *Rejected alternatives and why.* For the three recommendations you did not pick, state why in one or two sentences each.
7. **Red-pen pass (~15 min).** Read the write-up back as the on-call person for the surface. Delete every sentence that is not either a verifiable claim, a cited claim, or an explicit judgement. Annotate any remaining unverifiable claim with `<!-- needs-research: ... -->`.

## Starter guidance

- The paper's scaling-law plot is the heaviest load-bearing piece of evidence; your write-up should state its boundaries explicitly. "The curve is shown over compute budgets C1 to C2 at model sizes M1 to M2 on dataset D"; not "the curve extends indefinitely".
- A legitimate recommendation at this altitude is "monitor, do not act". Do not force an "invest" recommendation to feel decisive. Chapter 06's six classical-ranker-wins surfaces are there for a reason.
- If the surface you pick is one where you *do* recommend investment, state the precondition work — serving capacity, data-platform capacity, governance review — as named deliverables with owners, not as "we need to do X eventually".

## Acceptance criteria

- A single markdown deliverable, four to six pages.
- A placement table with at least four prior-work rows (SASRec, BERT4Rec, PinnerFormer, DLRM/DCN v2 — add more as useful).
- Explicit transcription or description of the paper's scaling-law claim with its stated boundaries.
- Named target surface with four-axis scores, cross-referenced to chapter 06.
- One recommendation out of {ignore, monitor, invest-sequence, invest-HSTU-shape} with a one-paragraph defence.
- Named rejected alternatives with one- or two-sentence rejection reasons each.
- Every HSTU claim is cited to a specific section of the paper. Every claim beyond the paper's evidence is marked `<!-- needs-research: ... -->`.

## Stretch goals

- Repeat the same exercise against a second recent generative-recsys paper (e.g. M6-Rec, LlamaRec, GenRec) and reconcile the recommendations. Different paper, same surface: do you reach the same recommendation?
- Interview one practitioner (or read one recent engineering-blog post) from Meta / TikTok / YouTube / Pinterest on their current generative-recsys production state. Reconcile what they publicly describe against the HSTU framing.
- Draft the "monitor trigger" as a concrete event: "if our DAU crosses X and events/day crosses Y, reopen this decision". Put the trigger in a place your team will see it six months from now.
- Extend the placement table to include TIGER and relevant HSTU-shaped follow-ups; classify each as a *variation*, *competing design*, or *new direction* in the mod-101 chapter 06 sense.
