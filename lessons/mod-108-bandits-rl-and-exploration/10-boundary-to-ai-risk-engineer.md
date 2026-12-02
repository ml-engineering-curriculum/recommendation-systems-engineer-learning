# Boundary to `ai-risk-engineer-learning`

## Motivation

Chapters 02 – 09 built the exploration stack on the assumption that users and item sources behave in good faith. In production that assumption is frequently false. A contextual bandit that pays `ε` of its impressions on arm selection is also paying a small, visible subsidy to any adversary who can detect the exploration signal and arrange for their item to be the beneficiary. A slate-RL agent that increases per-item attention for underexposed items creates a *mechanism* for promotion-pumping: whoever can trick the system into thinking an item is under-explored gets a subsidy of traffic they did not earn.

This is not a theoretical concern. Every mature recsys-adjacent organisation has an **adversarial-ML / content-abuse** team whose job is to detect, defeat, and recover from these attacks. In this curriculum that peer track is `ai-risk-engineer-learning` (level 25). This chapter names the boundary — what the recsys engineer **monitors** as part of the mod-108 standard, and what they **escalate** to the risk peer. The chapter deliberately does not try to teach adversarial ML or red-team methodology; it names the handoff.

## The attack surface exploration creates

Three failure modes a mature recsys engineer should be able to name on cue.

### 1. Promotion pumping

An adversary (a seller, a content producer, a marketing-automation account, a coordinated inauthentic network) wants their item to receive more impressions than its intrinsic quality would earn. Under a supervised ranker this is attacked via **click fraud** — manufacture clicks on the item to inflate its trained CTR. Under a bandit the attack extends: the exploration mechanism is itself a subsidy, so an attacker who can **recognise that the system is currently exploring** can arrange for their item to be the beneficiary (e.g., by seeding the catalogue at the right moment, by waiting for exploration cycles, or by exploiting the uniform-exploration slot from ch. 09's two-slot pattern).

The attacker's optimal play depends on the exploration algorithm:

- **ε-greedy** — attack the exploration bucket. 1 % of traffic is being handed out uniformly; a single injected item in a sparsely-populated catalogue slot can harvest that 1 % cheaply.
- **UCB / LinUCB** — the system boosts items with high uncertainty. Attack vector: create an item with no history (maximum uncertainty bonus) and pair it with context features that make the linear prediction `θ^T x` plausible but not suspicious.
- **Thompson sampling** — the posterior is boosted for sparsely-observed items. Attack vector: seed activity under the posterior update threshold, then present "new" context.
- **Slate-RL / Full-RL** — the long-horizon reward objective creates richer attack surfaces: an item whose click leads to favourable state transitions (e.g., unlocks further recommendations from the same creator) can be boosted via a multi-step manipulation.

### 2. Reward-signal manipulation

The reward signal itself can be corrupted. If the reward is "watch time", automated playback can inflate it; if the reward is "purchase", a seller can purchase from themselves; if the reward is "subscribe", a coordinated sign-up campaign can inflate it. The reward model then learns to reward the manipulated action, and the exploration policy spends more subsidy there — a positive feedback loop that converges to the attacker's optimum.

### 3. Information leakage via logged propensities

The propensity log that makes OPE work is also an information leak. If an adversary can read (or infer) the propensity structure of the logging policy — e.g., from the public API's returned ranking distribution, or by probing with controlled test accounts — they can tailor their attack to the slot where exploration regret is cheapest for the organisation to pay.

## What the recsys engineer monitors

The mod-108 safety-guard layer from chapter 09 includes **Guard 4 — adversarial exploitation**. Concretely the recsys engineer is responsible for monitoring:

- **Reward-signal anomaly detection per item.** Z-score or distribution-shift test on each item's observed reward relative to similar items. Flag items whose rewards are statistically unusual, especially combined with low-diversity engagement (clicks from narrow age/geo bands, from newly-created accounts, from a small cluster of IPs).
- **Impression-source concentration.** For items whose exposure share increased sharply, decompose the drive: how much came from the exploit-policy's argmax (legitimate), from the exploration-policy's exploration choice (expected), and from logs / traffic from narrow subpopulations (suspicious).
- **Propensity-vs-reward correlation.** For logged observations, check whether low-propensity actions (exploration-bucket actions) are disproportionately rewarded. Legitimate exploration gives a random mix of good and bad rewards; manipulation gives a mostly-good pattern.
- **Policy-shift traceability.** When the live policy shifts to favour a new item or set of items, trace the shift to its data source: which logged observations caused the shift? Are they concentrated in time / source / user cohort?

The recsys engineer owns the **plumbing**: the monitoring is wired into the Decision Service (chapter 05), the logs expose the needed signals, the alert thresholds are tuned to minimise false positives. The recsys engineer does **not** own the adversarial model, the detector, or the response decision — those escalate.

## What the AI-risk engineer owns

The level-25 `ai-risk-engineer-learning` peer track covers (at engineer depth):

- **Adversarial threat modelling.** Who the likely adversaries are, what they want, what their cost structure is, and therefore what attack vectors they will actually use. Recsys promotion pumping is one subset; prompt-injection and data-poisoning for LLM-adjacent systems are others.
- **Detection methodology.** Statistical / ML detection of coordinated inauthentic behaviour (CIB), anomaly detection on signals the recsys engineer surfaces, red-team simulators that attack the exploration policy and measure what gets through.
- **Response patterns.** Policy mitigations (remove items, deboost accounts, add trust penalties to specific signal sources), platform mitigations (CAPTCHAs, behavioural challenges), legal / enforcement handoff.
- **Red-team exercises.** The risk peer runs attacks against the exploration policy in controlled conditions; the recsys engineer helps to instrument the test and to implement the fixes the exercise surfaces.
- **The defender-vs-attacker game-theoretic literature.** Papers like *Adversarial Attacks on Recommender Systems* (Christakopoulou & Banerjee RecSys 2019) and the broader ML-security canon are owned by this peer.

The recsys engineer **uses** the detection signals (via monitoring, via policy-level penalties on flagged items / accounts); the risk peer **owns** the detection and response infrastructure.

## The handoff, step by step

When a Guard-4 alert fires or a suspicious pattern is surfaced, the organisation's response flows as:

1. **Recsys engineer confirms the plumbing.** Is the monitoring wired correctly? Is the alert a true positive on the available signals? Is the affected item / cohort still receiving disproportionate exposure right now?
2. **Risk peer takes the case.** The risk peer investigates the adversarial hypothesis, correlates with other signals the risk peer owns (bot-detection, account-reputation, external threat intel), and decides on a response.
3. **Recsys engineer implements the policy response.** If the risk peer decides to deboost the flagged items, the recsys engineer plumbs that into the serving stack — either as a hard filter or as a soft penalty on the model's output.
4. **Joint post-mortem.** For incidents large enough to require it (scale, duration, visibility), both teams author a post-mortem naming the attack, the detection gap, and the fix. The mod-108 standard (ch. 09) is updated if the incident revealed a monitoring gap.

## What the recsys engineer should know but not teach

A level-40 Recommendation Systems Engineer should be able to speak intelligently to the risk peer about:

- The exploration algorithm's specific mechanics — what makes an action "explored" (low propensity), how fast the posterior updates, what the uniform-exploration floor is. The risk peer needs this to model attack cost.
- The propensity-logging structure — what fields are in the log, what their resolution is, how an adversary who could read the log would interpret it.
- The reward model's structure and known failure modes — the signal mix, known-weak signals, latency between action and reward observation.
- The Decision Service's deployment pattern — how canaries work, which users see which policy, how shadow mode works.

What the recsys engineer should *not* re-derive: the adversarial model itself, the detection ML, the response policy. Those live at the peer.

## Where this module deliberately does not go

- **The adversarial ML literature as a whole.** Goodfellow et al.'s adversarial-examples work, poisoning and backdoor attacks, membership inference. These are peer territory.
- **Platform-trust engineering** (bot detection, account trust scoring, CAPTCHA). Peer-owned.
- **Legal / policy framework** for responding to abuse. Peer-owned with legal / policy collaboration.
- **LLM-specific adversarial concerns** (prompt injection, jailbreaking of generative recsys). This is mod-109's territory on the "generative recsys" side, and the risk peer's territory on the adversarial side; mod-108 doesn't own it.

## The co-owned artefacts

Two deliverables straddle the boundary and benefit from joint ownership:

- **The red-team playbook for the exploration policy.** The risk peer runs the attack simulator; the recsys engineer provides the exploration-policy specification and the response implementation. Jointly owned.
- **The post-mortem on exploration-abuse incidents.** Both teams author; the risk peer leads on attack characterisation, the recsys engineer leads on monitoring / response plumbing and on the mod-108 standard update.

These artefacts are the glue the handoff produces; a mature organisation refreshes them annually.

## Summary

- Exploration policies (bandits, slate-RL, full-RL) create attack surfaces the equivalent supervised ranker would not: the exploration subsidy is a legible target, and the propensity log is an information leak.
- Three canonical failure modes: **promotion pumping** (adversary rides the exploration subsidy), **reward-signal manipulation** (adversary corrupts the training signal), **propensity-information leakage** (adversary reads the log and optimises their attack).
- The recsys engineer monitors — reward anomalies, impression-source concentration, propensity-reward correlation, policy-shift traceability — and plumbs the responses. The **level-25 `ai-risk-engineer-learning` peer** owns the adversarial model, the detection ML, the response decision.
- Handoff pattern: alert fires → recsys confirms plumbing → risk peer investigates and decides response → recsys implements the policy response → joint post-mortem if warranted.
- Co-owned artefacts: the red-team playbook for the exploration policy, and the post-mortem template for exploration-abuse incidents.

## Module close

mod-108 built the exploration stack from the simplest multi-armed bandit to full RL, named the production sweet spots (contextual bandit + slate-RL), wrote the organisation-wide exploration-exploitation standard, and drew the boundary to the AI-risk peer. The next module — **mod-109 (LLM and generative recsys)** — composes exploration with generative models; **mod-110 (online experimentation)** owns the A/B + CUPED discipline this module's standard composes with; **mod-111 (serving / MLOps / continuous training)** operationalises the Decision Service pattern at surface-maturity scale.
