# Cross-Audience Briefings — Product, Infra, Legal, Governance Board, Exec

## Motivation

A staff-scope recsys engineer briefs the same underlying technical reality to five distinct audiences in a quarter: the product partner (business impact), the infra counterpart (resource asks), legal / regulator (regulatory posture), the governance board (portfolio risk), and the exec (roadmap and ROI). Each audience has a vocabulary, a decision authority, and a mental model of risk that is different from the others. A briefing that works for infra reads as "too technical" to product and as "too hand-wavy" to legal. A briefing that works for the exec reads as "missing the detail" to infra. The staff engineer is the translator.

This chapter is a template — five audience-specific sections, each with its own structure, failure modes, and example artefact. The underlying material is the roadmap (chapter 02), the build-vs-adopt memo (chapter 03), the responsible-recsys artefacts from mod-112, and the risk register (chapter 06). What changes is the framing.

## The general shape of a briefing

Three rules that apply regardless of audience:

1. **Lead with the decision you need.** Every briefing is a call for something — a budget, a sign-off, a schedule change, a risk acceptance. Name it in the first slide / first paragraph. If you cannot, you are reporting, not briefing.
2. **Match the time horizon.** Product talks quarters, infra talks milestones (weeks to months), legal talks enforcement windows (calendar deadlines), governance talks review cadence (quarterly / annual), exec talks years. Mismatch the horizon and the audience disengages.
3. **End with what happens if the decision is deferred.** The hardest briefings fail not because the audience disagreed but because they punted. Name the cost of punting.

Every audience template below instantiates these three rules.

## Audience 1 — the product partner

**Who.** The product-management counterpart for the recsys surface — the PM or group PM who owns the KPI and the user-facing experience.

**What they want to know.**

- What is the business-metric impact of the current change, in the metric contract they signed up for (mod-101 chapter 05's business-metric contract).
- What the next quarter's roadmap buys them in that metric.
- What the trade-offs look like — specifically, the engagement / fairness / diversity / revenue frontier the current proposal sits on.

**Vocabulary.** Primary metrics by their business name (CTR, dwell, session depth, retention, revenue per session) with offline / A/B deltas in product-readable units. Avoid NDCG-as-primary unless you have already translated it to the business metric. Avoid acronyms that have not been defined in previous briefings.

**Briefing template (one page, 5 – 10 minutes of walk-through):**

```
# Recsys Update — <Quarter> — <Product Partner>

## 1. Decision we need from you
"Approve <launch / roadmap trade-off / headcount ask> by <date>."

## 2. What shipped this period
- <Feature>: <business-metric delta, A/B window, significance>
- <Feature>: ...

## 3. Next quarter's proposal
- <Milestone>: <business-metric goal, confidence, dependency> (chapter 02 milestones)

## 4. Trade-offs visible to you
- <Engagement vs diversity>: the proposed <reranker / feature> moves X by
  <Y> and may move <Z> by <W>; we recommend <action>.

## 5. Risks visible to you
- <Risk that would affect the KPI>

## 6. If this slips
- What user-visible or metric-visible thing happens if the decision slips a quarter.
```

**Failure modes.**

- **Metric envy.** Showing NDCG and expecting the PM to internalise it. Translate to the business metric or do not show it.
- **Over-caveating.** "95 % confidence interval of..." without "bottom line, we are 95 % sure this is a win of 0.3 – 0.5% CTR" buries the call.
- **Under-naming risk.** The PM owns the launch call; underweighting risk is a trust failure after the first bad launch.
- **Running it in engineering language.** "We are moving the reranker to a submodular DPP" — the PM does not know what that means and will not say so in the meeting.

**Example artefact.** A one-page quarterly product update, co-signed by the staff engineer and the engineering director, emailed to the PM and the group PM. Keeps the communication record in the channel that hiring committees and performance reviews read.

## Audience 2 — the infrastructure counterpart

**Who.** The engineering counterpart on serving, ML platform, feature store, or training infra — typically a peer-level engineering manager (`ai-infra-team-lead` at level 40) or a level-40 staff infra engineer (`ai-infra-senior-architect`, `ai-infra-performance`).

**What they want to know.**

- What specific resource ask the recsys team has on infra: embedding-table size, serving-QPS, retrieval-latency budget, training-cluster hours, feature-store storage, continuous-training pipeline capacity.
- The timeline — when the resource is needed and when it can be deprovisioned if the pilot fails.
- The failure mode if the resource is not provisioned.

**Vocabulary.** Engineering-native. QPS, p50 / p95 / p99 latency, GPU-hours, nodes, storage-TB, index-size, concurrent-connections, SLO numbers. No business-metric abstraction unless the trade-off requires it.

**Briefing template (a technical-design-review-adjacent document, typically 2 – 3 pages):**

```
# Recsys Infra Ask — <Milestone> — <Owner>

## 1. Decision we need
"Provision <resource> by <date> for <milestone>."

## 2. Current state
- <Serving QPS current / peak>
- <Retrieval latency p50 / p95 / p99>
- <Embedding table size>
- <Training cluster hours / month>

## 3. Requested state
- <Target state after the change, with margins for variability>

## 4. Why
Concrete engineering reason — this is where you link to chapter 03's
build-vs-adopt memo if the ask stems from it.

## 5. Failure mode
What breaks if we do not get this.

## 6. Reversibility
How we deprovision if the pilot fails.
```

**Failure modes.**

- **Padding the ask.** Infra engineers pattern-match quickly on inflated asks. Overstated budgets erode trust for the next quarter.
- **Soft deadlines.** "Sometime next quarter" burns the ask. Pick a date; give the infra team the dependency on *their* roadmap.
- **Hiding the failure mode.** "We just need X" without "if X does not arrive, Y does not ship, and Z surface regresses" is unactionable.

**Example artefact.** The infra ask sits alongside the quarterly roadmap (chapter 02) as a linked attachment. Both the ML-platform team and the recsys team keep a shared spreadsheet of pending asks, cross-referenced to milestones.

## Audience 3 — legal and regulator

**Who.** Legal counsel (always), compliance officer (always in regulated verticals), external auditor (annually for NYC LL 144 and equivalents), and on rare occasions, a regulator directly (DSA data-access request, FTC inquiry, etc.).

**What they want to know.**

- Which regulations bind which surface in which jurisdiction (counsel owns the interpretation; engineering supplies the facts).
- How each obligation maps to a *specific engineering artefact* (mod-112 chapter 09 was the inventory; the briefing is the current-state read).
- What the gaps are, with dates for closure.
- What the audit log and evidence base look like.

**Vocabulary.** Regulation-native, with precise references to Articles, Rules, and Sections. No acronyms without first-use spell-out. Avoid "AI safety" — it means different things to different regulators; "the Article 14 human-oversight requirement" is specific.

**Briefing template (3 – 5 pages, formal tone):**

```
# Recsys Regulatory Posture — <Vertical / Surface> — <Date>

## 1. Decision we need
"Confirm the regulatory posture for <vertical> is sufficient to ship
<milestone> on <date>, OR identify gaps requiring closure."

## 2. In-scope regulations
Named by Article / Section / Rule.
- EU DSA Articles 27, 38 (if VLOP / VLOSE designation applies)
- EU AI Act Annex III category, if applicable
- NYC LL 144, if employment-matching
- COPPA, if children-surface
- GDPR Article 22, if automated-decision-making on an individual
- FCRA, if financial offers
- Sector-specific as applicable

## 3. Obligation-to-artefact map (from mod-112 chapter 09)
| Obligation | Engineering artefact | Current state | Owner |

## 4. Gaps
Each gap with a specific closure date and a named owner.

## 5. Audit trail
Where the evidence lives. Retention policy.

## 6. Open regulatory questions
Items where counsel's interpretation is still outstanding.
```

**Failure modes.**

- **Engineering tone.** Legal audiences read for precision in the regulation's own vocabulary. "Our ranker is fair" does not land; "the exposure-parity ratio across the two populations we are required to measure under § X of Y is Z, measured over the period A – B, methodology M" does.
- **Omitting scope.** Which surfaces are in scope and which are not is as important as the metric values. Omitting scope reads as sloppiness to counsel.
- **Over-claiming.** A statement that "we are compliant" is a legal statement, not an engineering one. Engineering states the facts; counsel states compliance.
- **Changing the artefact without telling counsel.** Any change to the obligation-to-artefact map (new reranker, changed audit log, modified consent flow) needs counsel's sign-off before it ships. This briefing is also the forcing function for that handshake.

**Example artefact.** A regulatory posture memo per vertical, updated quarterly for the vertical's compliance officer, annually for external auditors, and on-demand for enforcement inquiries.

## Audience 4 — the governance board

**Who.** The internal AI-governance or risk committee. Often chaired by the chief risk officer, general counsel, or chief privacy officer; usually includes representatives from engineering, product, legal, risk, and sometimes an external advisor. In some orgs this is the same as the "AI risk committee"; in others it is distinct from the regulatory-compliance committee.

**What they want to know.**

- The current state of the **portfolio recsys risk register** (chapter 06 of this module).
- Movement since last briefing — which risks moved up, which moved down, which were closed, which were newly identified.
- The one or two items requiring a committee decision — typically a residual-risk acceptance, a risk-item escalation, or a policy change recommendation.

**Vocabulary.** The register's own — inherent risk, residual risk, control-defeated risk (chapter 06 defines the terms). Alignment to the organisation's chosen risk framework (NIST AI RMF, ISO/IEC 42001, internal policy) is table stakes.

**Briefing template (10 – 15 slides, 30 – 45 minutes of walkthrough):**

```
# Portfolio Recsys Risk Review — <Quarter>

## Slide 1 — Decision we need
"Accept residual risk on <item>, OR approve <control change>,
OR note the register as of <date>."

## Slide 2 — The register, at a glance
Count of items by inherent-risk bucket, by residual-risk bucket, by surface.

## Slides 3 – 5 — Movement since last briefing
- Items moved up (why)
- Items moved down (why)
- Items closed (what evidence closed them)
- New items (source)

## Slides 6 – 10 — Deep dive on the 2–3 items requiring a decision
One slide per item: description, inherent / residual / control-defeated
score, recommendation, alternatives.

## Slide 11 — Portfolio heat map
Visual: inherent vs residual, items plotted.

## Slide 12 — Portfolio trajectory
How the register has changed over the last four quarters.

## Slide 13 — Peer-track alignment
`ai-risk-engineer-learning` framing; `ai-privacy-engineer-learning` items;
legal items.

## Slide 14 — Asks of the board
The one or two decisions, repeated.
```

**Failure modes.**

- **Presenting the register as a list.** The register is a tool, not the briefing. The briefing walks the two or three items that moved and names what the board must decide.
- **No trajectory.** A point-in-time read without last-quarter comparison does not land. The board wants to see the direction.
- **No peer alignment.** The board reads several tracks' briefings a quarter. If the recsys brief uses different scoring from the privacy brief or the security brief, the board loses the comparison.

**Example artefact.** A deck archived in the governance SharePoint / wiki with the register's state attached. Each entry references chapter 06's template.

## Audience 5 — the exec

**Who.** The engineering VP, CTO, CPO, and occasionally the CEO. For public companies, the audit committee.

**What they want to know.**

- Where the recsys roadmap is headed over the next year to three years.
- What the ROI is on the current and committed investments.
- What the strategic bets are (classical vs. generative — chapter 03's trajectory call).
- What the blockers are from leadership — budget, headcount, regulatory risk-acceptance, strategic conflicts.

**Vocabulary.** Business-outcome-native. Revenue attributable to the recsys stack, cost-per-engagement, infrastructure cost as a fraction of revenue, headcount efficiency, strategic positioning. Mix with just enough technical substance to be credible but not more.

**Briefing template (5 – 8 slides, 15 – 20 minutes):**

```
# Recsys — <Year> Recap + <Horizon> Outlook

## Slide 1 — The decision
Named asks from the exec: budget, headcount, strategic alignment, risk acceptance.

## Slide 2 — The year's shipped business impact
Revenue / engagement / retention attributable to the recsys stack
(in A/B-attested units; chapter 07's learning-review rigor applies).

## Slide 3 — The current state of the strategic bet
Chapter 03's generative-vs-classical trajectory, stated plainly.
Where we are, where competitors appear to be.

## Slide 4 — The next 12 months
The committed milestones from chapter 02, grouped by product line.

## Slide 5 — The 2–3 year horizon
The platform and architectural bets (chapter 03 build-vs-adopt commitments).

## Slide 6 — The blockers from leadership
Specific, actionable.

## Slide 7 — The portfolio-risk snapshot
One slide. Links to the governance board brief.

## Slide 8 — The asks again
Repeated. One per line.
```

**Failure modes.**

- **Too much detail.** The exec will not read the TorchRec vs. TFRS trade-off table. They want the chapter-03 *outcome* and the ROI.
- **No ask.** Exec briefings that are reports waste the audience and set up the next quarter's questions to go unanswered. Pick one or two asks. If there is nothing to ask, consider whether this briefing is needed at all.
- **Over-selling.** Attribution of every win to the recsys stack erodes trust when the attribution is challenged later. Use A/B-attested numbers and name the attribution method.
- **No competitor framing.** Execs read vendor pitches between your briefings. If you do not frame the competitive landscape, the vendor pitch will.

**Example artefact.** A short exec deck, archived on the recsys team's shared drive, with the business-metric and A/B numbers linked to the underlying evidence.

## Cross-audience consistency

The five briefings describe the same recsys stack. The consistency rules:

- Metrics computed once; translated per-audience. CTR is CTR; the exec sees "+0.4 % CTR, +$X attributable revenue"; the PM sees "+0.4 % CTR at 95 % CI over a 14-day A/B"; infra sees the same A/B readout; legal sees the metric if it is relevant to an obligation. One source of truth, five framings.
- The roadmap (chapter 02) is one document; each briefing references it, none restates it in a new form.
- The risk register (chapter 06) is one artefact; the governance board sees it in full, the exec sees the summary, the product partner sees the items that could affect their KPI, legal sees the items that map to regulations, infra sees the items that depend on their platform.
- The build-vs-adopt memo (chapter 03) is one document; the exec sees the outcome, infra sees the detail, legal sees the regulatory dimension.

If the same fact appears in two briefings with two different numbers, the trust loss is disproportionate. The staff engineer owns the single source.

## Practising the briefing

Three ways to get better at this specifically:

- **Shadow briefings.** Sit in on a peer staff engineer's exec or governance-board briefing before you give your own. Vocabulary absorption is faster in context.
- **Pre-read with a trusted peer.** Before the first time you brief a new audience, walk the deck with the peer-level contact in that audience (the PM's chief of staff, the engineering director, a lawyer you have worked with). Catch the vocabulary mismatches.
- **Post-brief debrief.** Five minutes after each briefing, write what worked and what did not. Attach to the decision journal (chapter 07). Over a year this compounds faster than any public-speaking training.

## Exercise

Exercise 04 of this module asks you to draft the five audience templates for a real stack you know (or a hypothesised one), with the same underlying event — a quarter's worth of recsys activity — translated five times.

## Summary

- Five audiences, five briefing templates: product partner (one page, business metric), infra (2 – 3 pages, engineering-native, specific ask), legal / regulator (3 – 5 pages, regulation-precise), governance board (10 – 15 slides, register-aligned), exec (5 – 8 slides, ROI-framed, 2 – 3 year horizon).
- The general rules apply regardless of audience: lead with the decision, match the time horizon, name the cost of deferral.
- Cross-audience consistency comes from single-source artefacts (roadmap, risk register, build-vs-adopt memo) and per-audience framings.
- Chapter 06 is next — the portfolio risk register the governance-board briefing walks.
