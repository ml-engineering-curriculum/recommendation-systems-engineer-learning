# Privacy-Preserving Personalization

## Motivation

Every previous chapter in this module assumed the ranker got to see the user's engagement history, their features, and whatever contextual signal the request carried. That assumption is increasingly wrong in two directions:

- **Platform-level constraints**. Apple's AppTrackingTransparency (ATT, iOS 14.5 April 2021) lets users opt out of cross-app identifiers; Safari ITP and Firefox TCP block third-party cookies. The cross-app behavioural signal the ranker was implicitly relying on is now absent or partial for a large fraction of users.
- **Legal constraints**. GDPR (EU, 2018) and CCPA / CPRA (California, 2020 / 2023) give users specific rights over the processing of their data: GDPR Article 22 on automated decisions, Article 17 on erasure, CCPA on opt-out-of-sale and on sensitive-personal-information handling. COPPA (US, children under 13) adds a separate regime for children's surfaces. All of them have engineering plumbing consequences for a recommender.

The level-40 engineering response is not "ship DP-SGD everywhere." It is four discrete workstreams:

1. **A differential-privacy training recipe**, applied where the model class and the privacy budget make it practical.
2. **Platform-signal plumbing** that gracefully degrades the ranker when the signal (e.g., IDFA under ATT) is absent.
3. **User-rights plumbing** that composes opt-out, erasure, and automated-decision-objection flags into the ranker's input pipeline.
4. **A children-surface policy** that applies the stricter rules uniformly.

This chapter walks each at the depth a level-40 engineer needs to defend the design to the privacy-engineering peer. Full depth on the mathematics of differential privacy, federated-learning protocols, PETs vendor selection, and privacy-impact-assessment authorship lives at `ai-privacy-engineer-learning` level 25; chapter 10 draws that handoff.

## Differential privacy for recsys training — the minimum operating knowledge

Differential privacy (Dwork, McSherry, Nissim, Smith TCC 2006; see `ai-privacy-engineer-learning` for the full derivation) gives a mathematical guarantee that an attacker observing the trained model cannot distinguish whether any single user's data was in the training set, up to a privacy-budget parameter `(ε, δ)`.

DP-SGD (Abadi et al. CCS 2016) is the canonical training recipe:

- **Per-example gradient clipping.** Cap each individual example's gradient norm at a threshold C. This bounds the sensitivity of the parameter update to any single example.
- **Gaussian noise addition.** After averaging the per-example clipped gradients, add Gaussian noise `N(0, σ²C²)` to the batch gradient. The noise's standard deviation is tuned to the target privacy budget.
- **Composition accounting.** Each training step consumes some privacy budget; the budget composes across steps via the moments accountant (Abadi 2016) or Renyi DP (Mironov 2017) or more recent (Gaussian DP, Bu-Dong-Long-Su 2020) accountants. Training terminates when the budget is exhausted.

For recsys specifically, DP-SGD has two application points:

- **Training a dedicated embedding table under DP.** The user-embedding table is the most direct per-user leak vector in a recommender. Training that table under DP-SGD caps the information any single user's history contributes to any other user's recommendations. Google (McMahan et al. ICLR 2018 *Learning Differentially Private Recurrent Language Models*, applied to on-device next-word in Gboard, and conceptually similar for recsys) and Meta (Ippolito et al. 2022 and later) have published DP recsys recipes.
- **Training the downstream ranker head under DP** while treating the embedding table as public. This is cheaper and gives weaker guarantees — it protects the ranker's learned parameters without directly protecting the embedding table.

Operationally, DP-SGD is a **training recipe**, not a serving-time intervention. The trained model under DP is served the same way as any other model; the privacy property is about the training.

Three things an engineer must own before shipping DP-SGD:

1. **The privacy budget decision.** `ε` is the knob. Small ε (ε ≤ 1) gives strong privacy guarantees but materially degrades model quality on recsys-sized problems; large ε (ε ≥ 10) gives weak guarantees but preserves model quality. Industry consensus for recsys is ε in the 1 – 5 range for tabular / embedding-table training. Picking ε is a joint engineering / privacy / product call, not a solo engineering decision.
2. **The accounting choice.** Moments accountant / Renyi DP / Gaussian DP give different (tighter / looser) bounds under the same per-step noise; the right choice depends on the training recipe. See `ai-privacy-engineer-learning` for the comparison.
3. **The model-utility verification.** The DP-trained model's offline metrics must be measured against a non-DP baseline, and the degradation accepted explicitly. "We shipped DP" with a 20% NDCG regression is not a win.

The depth of the DP mathematics stays with `ai-privacy-engineer-learning`. This module composes the result and names the production handoff.

## Platform-signal degradation — Apple ATT and the equivalents

Apple's AppTrackingTransparency (ATT; iOS 14.5, April 2021) requires any app that wants to access the IDFA (identifier-for-advertisers) or track the user across apps to show a system permission prompt. Opt-in rates in practice are low (under 25% in most published surveys, often under 10% for non-utility apps). For the majority of iOS users, the recommender is operating without the cross-app signal.

Operational consequence: a recommender that was relying on IDFA-linked attribution — "this user clicked an ad for this item in another app, so we have strong next-click signal on that item" — loses that signal for most users. Three plumbing responses:

1. **Degradation to in-app signal only.** The in-app engagement history is still available with user consent. The ranker's input pipeline degrades gracefully: if the IDFA / cross-app signal is absent, the ranker trains and serves from in-app-only signals. This is a feature-flag at the feature-store level (mod-103 of this track).
2. **Aggregated conversion reporting** via Apple's SKAdNetwork (SKAN) or similar privacy-preserving APIs. The attribution signal is still accessible, but as aggregated counts after a delay, not as per-user events. Operationally, this reshapes the training pipeline from per-user per-event to windowed aggregates.
3. **First-party relationships emphasised.** The signed-in user is a first-party relationship that ATT does not constrain. Investment in sign-in / authenticated-experience design offsets the signal loss.

Equivalent regimes apply on other platforms: Safari ITP blocks third-party cookies; Firefox TCP partitions storage by top-level site; Chrome's Privacy Sandbox (Topics API, Protected Audience / FLEDGE, Attribution Reporting API) is the current Chrome equivalent. The engineering shape across all of them is the same: cross-site / cross-app signal is partial or absent; the ranker degrades to first-party signal.

## User-rights plumbing — GDPR, CCPA, GDPR Article 22

Four user rights that must be plumbed into the recommender's input / training / serving pipeline. Each is specific; each has an engineering artefact.

### GDPR Article 22 (and CCPA's automated-decisionmaking analogue)

Right to not be subject to a solely-automated decision with legal or similarly significant effect. For recsys, this bites mainly on regulated-vertical rankers (employment matching, credit offers, insurance offers) where the ranker's output *is* a consequential decision. On non-consequential surfaces (feed ranking, product recommendation) the applicability is debated and counsel-dependent.

Engineering plumbing: an opt-out flag `article_22_objection` on the user record. When set, the recommender either (a) falls back to a non-profiling ranking (chronological, popularity-only, or the DSA Article 38 "non-profiling option" from chapter 09) or (b) routes the user to a human review step. Which of (a) or (b) is required depends on the vertical and the specific decision; chapter 09 maps the obligation.

### GDPR Article 17 (right to erasure)

When a user requests erasure, their data must be deleted. For recsys this is specifically load-bearing on:

- The **feature store** (mod-103): per-user features must be deletable within the regulation's timeline (30 days is the typical operational target).
- The **training-data pipeline**: logged interactions attributable to the user must be excluded from future training batches.
- The **embedding tables**: the user's row in the user-embedding table must be deletable. This is non-trivial for large sharded embedding tables and often forces a periodic full retrain (rather than online retrain) as the compliance-feasible path.
- The **cached model artefacts**: a user whose data has been used to train a model persists in that model's parameters in some information-theoretic sense. GDPR Article 17 does *not* generally require model retraining on erasure — the regulator's stance is that aggregated statistical parameters that cannot practically re-identify an individual are not "personal data" in the Article 17 sense — but counsel-and-privacy-engineering should confirm this for your specific vertical.

### CCPA / CPRA opt-out-of-sale and sensitive-personal-information handling

California's "do not sell" opt-out (CCPA § 1798.120) and CPRA's sensitive-personal-information controls add specific flags to the user record. Engineering plumbing: the ranker's input pipeline respects these flags (e.g., does not use geolocation-at-sub-zip-code precision for a user who has restricted sensitive-PI), and the feature store schema versions these.

### COPPA (children under 13)

The Children's Online Privacy Protection Act requires verifiable parental consent for collecting personal information from children under 13, with a dedicated regime around data minimisation and no-behavioural-advertising. Operational consequences:

- A **children-surface** is a separate variant of the ranker with no behavioural targeting and a restricted feature set (no cross-device identifier, no location below some granularity, no inferred demographic).
- The **detection of a child user** can be explicit (self-declared age in sign-up, or parent-attested) or inferred (platforms with COPPA-triggering content automatically apply the regime). Legal counsel owns the detection rule; engineering carries the plumbing.
- The **separation from the main ranker** is enforced by an explicit COPPA-flag on the user record and a routing decision in the ranker's front-door service.

## The privacy-preserving reranker

A smaller engineering stream, often missed: the *reranker* has privacy implications even when the ranker is trained under DP. Specifically, the reranker's state across a user's session (diversity history, calibration history from chapter 05) can carry private information. Three mitigations:

- **Session-scoped state**: diversity / calibration history is per-session, discarded at session end. No long-term personal data stored.
- **In-request state**: the reranker's state exists only for the current request; the previous slot's diversity history is recomputed each request from the user's engagement history.
- **Aggregated state**: the reranker's state is maintained as aggregates (histograms, k-means cluster counts) that are not themselves per-user-identifiable.

Chapter 09's DSA Article 38 non-profiling option is in the same family: a reranker variant that operates *without* the per-user signal at all.

## The level-40 engineering artefacts

For a production privacy-preserving personalization system:

1. **Feature-store access-control policy**: who (which service account, which training job) can read which per-user features, versioned and audit-logged. Chapter 03's firewall between audit attributes and training features extends to this.
2. **User-rights flags** (`article_22_objection`, `erasure_requested`, `coppa_subject`, `sensitive_pi_restricted`, `platform_ad_tracking_opt_out`) in the user record, respected by the ranker's input pipeline.
3. **DP-trained model artefacts** for the embedding tables or the ranker head, with `(ε, δ)` documented alongside the model card.
4. **Degradation paths** from cross-platform / cross-app signal to in-app-only signal, tested in the offline evaluation (does the ranker degrade gracefully, or catastrophically, when cross-app signal is absent?).
5. **Erasure machinery** — a scheduled job that, within the 30-day GDPR timeline, removes a user's row from the embedding table, their historical interactions from the training data, and their derived features from the feature store.

## Boundary — what this chapter does not cover

- **DP mathematics depth** (moments accountant derivation, Gaussian DP, zCDP, central vs local DP) is `ai-privacy-engineer-learning` level 25.
- **Federated-learning protocols** (secure aggregation, FedAvg variants, the Flower / FedML / Tensorflow Federated libraries) are `ai-privacy-engineer-learning`.
- **PET vendor selection** (homomorphic encryption providers, confidential-compute-enclave vendors, MPC frameworks) is `ai-privacy-engineer-learning`.
- **Legal opinion on the user-rights flags** — which rights apply in which vertical — stays with counsel. Engineering carries the plumbing; counsel carries the basis.

## Summary

- Privacy-preserving personalization is four workstreams: DP training recipe, platform-signal degradation, user-rights plumbing, children-surface policy.
- DP-SGD is the canonical training recipe; applied to user-embedding tables or ranker heads with `(ε, δ)` in the 1 – 5 / 10⁻⁶ range typical for recsys. Depth on the DP mathematics lives at the privacy-engineering peer track.
- Apple ATT and equivalents (ITP, TCP, Privacy Sandbox) remove cross-platform / cross-app signal for most users; the ranker degrades gracefully to first-party signal.
- GDPR Article 22 opt-out, GDPR Article 17 erasure, CCPA / CPRA opt-out-of-sale and SPI flags, and COPPA detection are all plumbing problems on the feature store, embedding table, and ranker front door.
- The reranker carries privacy implications of its own; session-scoped / in-request state is the safe default.
- Engineering carries the artefacts; counsel carries the legal basis. Chapter 09 maps regulations to artefacts; chapter 10 draws the peer-track boundary.

Chapter 09 — the capstone — maps the regulatory obligations to the engineering artefacts.
