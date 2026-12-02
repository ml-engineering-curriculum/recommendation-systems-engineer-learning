# Learning Reviews + the Decision Journal

## Motivation

Any recsys organisation that has shipped for a few years has made every mistake twice. Shipped a ranker that degraded long-tail exposure; rolled back a feature-store schema change in a rush and lost two weeks; adopted an ANN system on a vendor pitch without running the serving-latency benchmark; reverted a promising offline win after it did not reproduce online. The question is not whether the mistakes happen — they will — but whether the organisation compounds a durable lesson from each one or re-learns it in two years when the engineer who remembered the last incident has moved on.

Compounding is cultural and it is operational. Culturally, the staff engineer is the one who models "I was wrong about X; here is the record." Operationally, the staff engineer runs three practices that institutionalise that modelling:

- **Post-launch reviews** — after every significant launch, won or lost, a short retrospective that writes down what happened, what we expected, and the delta. The delta is the lesson.
- **Post-failure reviews** — recsys-shaped post-mortems that go beyond generic incident reviews and interrogate the specific recsys failure modes (feature parity, propensity misspecification, reranker drift, ANN index staleness, etc.).
- **A decision journal** — a staff-engineer-owned log of significant decisions (build-vs-adopt calls, roadmap trades, risk acceptances, launch gates) with the reasoning at the time, so future retrospectives can compare predicted-to-actual.

This chapter is the mechanic for all three.

## Post-launch reviews

### What a post-launch review is

A short (1 – 2 pages) retrospective, written within 1 – 2 weeks of the launch or roll-back, structured around the *difference between what we predicted and what we observed*. It is not a victory lap and it is not a scapegoat exercise; it is a calibration event.

### When to run one

Every launch that passed the mod-107 / mod-110 launch gate and shipped to a non-trivial fraction of traffic, plus every launch that was killed in flight. The "non-trivial" threshold is org-specific; a useful rule of thumb is any launch whose predicted business-metric delta would show up in a quarterly review.

Also every roll-back, even quiet ones. The lesson from a quiet roll-back is often sharper than the lesson from a visible launch.

### Template

```
# Post-Launch Review — <Launch Name> — <Date>

## 1. What shipped
One paragraph. The change, the surface, the rollout fraction.

## 2. What we predicted
From the launch gate / A/B design / the decision-journal entry that
authorised the launch:
- Primary metric delta: <value>, with confidence <band>
- Guardrails: <list>
- Horizon on which we expected the result to be clear: <days>

## 3. What we observed
Same fields, with actual observations and the A/B window.

## 4. The delta
Where prediction ≠ observation, and why. Candidate explanations with
evidence weight on each.

## 5. What we learned
Two or three bullet points. The most useful lessons are often about
*how we predicted*, not *what we shipped*. Did we systematically over-
or under-weight a guardrail? Was the horizon miscalibrated?

## 6. What changes next time
Concrete changes to the launch-gate checklist, the decision-journal
template, or the roadmap-review cadence. If the answer is "nothing,"
ask one more time; it is usually something.

## 7. Where this entry is linked
The decision-journal entry that authorised the launch; the risk-register
items (chapter 06) it touched; the briefing (chapter 05) that referenced it.
```

### Who writes it

The owning engineering lead, typically L30 / L35. The staff engineer reviews it before it lands in the team's shared archive. The staff engineer's fingerprints should be on (a) making sure section 4 engages with the *predicted-vs-observed* delta honestly, and (b) making sure section 5 contains a lesson that is not an observation (good: "we systematically under-weight 72-hour guardrails"; bad: "the ranker had a bug").

### What to archive

Every post-launch review goes in the team's shared archive, tagged by surface, by launch type, and by the primary metric. Searchability over the next two to three years is the goal. The archive is the resource the next staff engineer reads before their own first launch on the surface.

## Post-failure reviews

### What a post-failure review is

A recsys-shaped post-mortem. Not just the generic site-reliability post-mortem — those exist and cover the serving-outage shape. The post-failure review is for recsys-specific failures: "we shipped a ranker whose offline NDCG was +0.8% and whose online CTR was –1.2%"; "the LL 144 bias audit returned a ratio that violates the statutory floor and we did not detect it in the launch gate"; "the ANN index stopped refreshing on the long-tail surface and six weeks of catalog additions were invisible to retrieval."

The template echoes the post-launch review but widens sections 3 – 5:

```
# Post-Failure Review — <Incident / Issue> — <Date>

## 1. What happened
Timeline, from the trigger through detection through mitigation.

## 2. What was supposed to happen
The control that should have caught it, the monitoring that should
have surfaced it, the launch gate that should have blocked it
(or the incident-response that should have shortened detection).

## 3. The failure modes we tripped
A recsys-specific checklist:
- Feature-store online/offline parity (mod-103)
- Propensity misspecification (mod-107)
- Click-model misspecification (mod-107)
- Reranker drift / policy decay (mod-108, mod-112 ch 04-05)
- ANN index staleness (mod-104, mod-111)
- Embedding-table drift (mod-111)
- Continuous-training silent-failure (mod-111)
- Evaluation / A/B sampling bias (mod-110)
- Cold-start handling (mod-112 ch 06)
- Debiasing-pipeline failure (mod-112 ch 07)
- Privacy-plumbing failure (mod-112 ch 08)
- Regulatory artefact drift (mod-112 ch 09 / register item)

Mark each row: tripped / caught / not-applicable.

## 4. Root cause
Not a single-person-blame root cause. The system-level root cause,
usually at least two factors.

## 5. Corrective actions
Specific, dated, owned. Each tagged to the register entry it
updates (chapter 06).

## 6. What we learned
Structural lesson. The lesson is almost always about a signal that
*should* have been in the launch gate and was not.

## 7. Archive links
```

### Running the review

Three practical rules:

- **No blame.** A recsys failure is almost always a sampling of a system-level gap. If the review culture rewards finding the person who shipped the bug, the next incident will be concealed and the lesson will be lost. The staff engineer is the model for "I would have done this too; our launch gate did not catch it, which is the real issue."
- **No lessons-learned decoration.** "We learned the importance of testing" is not a lesson. "Our offline NDCG lift masks a –CTR online in 30 % of cases when the training distribution's query mix differs from the online query mix by more than X" is. If section 6 is decoration, the staff engineer sends it back for a redraft.
- **Timing matters.** Within two weeks of the resolution. Later, the specific details have faded and the review becomes a vibes exercise.

### Linking to the risk register

Every post-failure review updates at least one register entry (chapter 06). The register entry's `controls` section gets the corrective action; the entry's `monitoring` section gets the detection-gap closure. A review that does not touch the register is incomplete.

## The decision journal

### What a decision journal is

A staff-engineer-owned chronological log of significant decisions, each entry written at the time of the decision with the reasoning, the evidence, the alternatives considered, and the expected outcome. The point is not to produce a document; it is to make the engineer's own calibration auditable to themselves over months and years. A year of entries later, a retrospective can compare predicted to actual at the decision level, not just the launch level.

The practice is well-established outside engineering — it is a standard pattern in investing, in medicine, and in intelligence analysis. The reference most-cited inside engineering teams is Shreve, Hastie, and Dawes on probability-calibrated judgement; closer to home, the staff-engineer practice is documented in several industry blog posts (see `resources.md`).

### What counts as a journal-worthy decision

A rough list for a recsys staff engineer:

- A build-vs-adopt call (chapter 03 memo = journal entry).
- A roadmap trade-off that forecloses another option (chapter 02).
- A launch authorised over a yellow guardrail.
- A launch deferred despite an offline win.
- A risk acceptance (chapter 06, `status: accepted`).
- A hiring call on a new team shape (chapter 02, Shape A/B/C re-org).
- A major cross-team contract (chapter 02 dependency edge with significant forward commitment).
- A notable refusal: "we will not build X, even though team Y asked us to."

Not every design-review comment is journal-worthy. The filter is "would my future self want to know what I was thinking when I made this call."

### Template

```
# Decision Journal Entry — <Decision Title> — <YYYY-MM-DD>

## 1. The decision
One sentence, imperative form.

## 2. The context
The scope, the constraints, the alternatives considered.

## 3. The evidence
Papers, memos, briefings, data runs, peer input.

## 4. The alternatives
What else we considered and why we did not pick each.

## 5. The expected outcome
What success looks like at <horizon>, with a specific prediction.
Confidence (percentage or word-scale).

## 6. The expected failure mode
If this is wrong, how we will know. What would cause a re-open.

## 7. Follow-up schedule
When I will revisit this entry.
```

Section 5 is the one most frequently skipped and the one most valuable in retrospect. The habit of writing a numerical or verbal confidence next to each prediction turns a journal from narrative into an evaluable record.

### The follow-up schedule

Each entry's "follow-up schedule" is either a specific date or a trigger ("when the pilot's offline evaluation returns"). The staff engineer runs a quarterly sweep across the journal and re-reads every entry whose follow-up is due. For each, they write a one-paragraph update: what happened, how my prediction compared, what the lesson is.

Over a year, this produces a small corpus of "decisions I was right about" and "decisions I was wrong about" — the single most compounding learning artefact a staff engineer owns. The corpus also becomes useful in two external ways:

- As an input to the staff engineer's own promotion packet (chapter 08).
- As an artefact to share with the next staff engineer who takes over the stack.

### What to keep private, what to share

Not every entry is shareable. Hiring calls, risk-acceptance deliberations, and sensitive peer conflicts belong in the private journal. Technical and roadmap decisions almost always belong in a team-visible journal. The default is "share unless there is a specific confidentiality reason"; the private journal is the overflow, not the default.

## The three practices together

Post-launch reviews, post-failure reviews, and the decision journal fit together:

- A **decision-journal entry** authorises an action.
- The action ships, with the action's launch becoming a **post-launch review** 1 – 2 weeks later.
- If the action fails in a recsys-specific way, a **post-failure review** follows.
- All three link to the **risk register** (chapter 06) and the **roadmap** (chapter 02).

Over a year, the artefact set — journal + reviews + register updates — is both the staff engineer's own learning record and the organisation's collective memory.

## The compounding effect

Three concrete payoffs over 18 – 24 months:

- **Calibration improves.** Engineers who write down predictions get measurably better at them. The effect is quantified in the forecasting literature (Tetlock and co-authors' *Expert Political Judgment* and *Superforecasting* are the canonical references).
- **Onboarding cost falls.** When a new engineer joins the team, two days with the archive gets them to a shared understanding that previously took two months of hallway conversation.
- **Attrition risk falls.** When a staff engineer moves on, the stack's institutional knowledge does not leave with them. The journal and reviews are the hand-off.

The practices are low-cost and under-adopted. The staff engineer who adopts them durably is the one whose team still functions a year after they move teams.

## What this is not

Two near-misses:

- **It is not a project retrospective.** Agile / Scrum teams run sprint retrospectives. Those are useful at a different altitude; they are process retrospectives. Post-launch and post-failure reviews are *recsys-specific* retrospectives — the focus is the recsys failure modes, not the team's process.
- **It is not an incident post-mortem alone.** Site reliability has a post-mortem culture that covers the serving-outage shape. Recsys-shaped failures often do not involve an outage — they involve a shipped model that turned out to be worse than offline predicted. Those are the failures this chapter's reviews catch.

## Exercise

There is no exercise paired specifically to this chapter in the module's exercise set (exercises 01 – 05 cover roadmap, build-vs-adopt, reading cadence, briefings, risk register). The template and practice described here are expected to be used *across* the other exercises: every exercise asks for a short decision-journal entry attached as a stretch goal.

Readers who want to practise the reviews themselves are pointed to the mod-110 (evaluation + online experimentation) labs, which generate the launch-review material; the mod-111 (serving + MLOps) labs, which generate the failure-review material; and this chapter's templates, which they can apply directly.

## Summary

- Three compounding practices: post-launch reviews (predicted-vs-observed), post-failure reviews (recsys-shaped post-mortems with a failure-mode checklist), and a decision journal (staff-engineer-owned chronological record of significant decisions with confidences).
- Each practice has a short template, a timing rule, and a linkage to the risk register (chapter 06) and roadmap (chapter 02).
- The decision journal is the single highest-leverage practice; its follow-up schedule is where calibration is actually improved over time.
- The practices do not replace sprint retrospectives or SRE incident post-mortems; they complement them with recsys-specific focus.
- Chapter 08 is next — the mentorship + promotion rubric for the L25 – L30 engineers whose artefacts show up in all three practices.
