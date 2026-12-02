# The Paper- and Blog-Reading Cadence

## Motivation

The recommendation-systems literature is one of the most active in applied ML. In a given year the major venues (RecSys, KDD, WWW, SIGIR, CIKM, NeurIPS, ICML) publish on the order of hundreds of recsys-relevant papers, and the deployed-ranker engineering blogs (Netflix, Spotify, LinkedIn, Pinterest, Meta, Google, ByteDance, Airbnb, Instacart, DoorDash) publish dozens more. At staff altitude you cannot read it all; what you can do is **set a cadence** that keeps the team's build-vs-adopt calls informed and that surfaces new ideas without derailing the roadmap.

This chapter sets the cadence this curriculum operationalises in mod-113. If the team you join has no cadence of its own, start here and tune.

## The venue map

Not every venue is equally load-bearing for recsys. The useful shortlist:

| Venue | Why read it | Typical recsys content |
|---|---|---|
| **ACM RecSys** | Conference with the highest density of recsys-specific work | Full stack — retrieval, ranking, reranking, evaluation, fairness, bandits, sequence modelling, LLM-era recsys |
| **ACM SIGKDD (KDD)** | Industry-track papers are most of the "deployed ranker" primary literature | Production-scale rankers (Airbnb, Pinterest, LinkedIn, Alibaba, ByteDance) |
| **ACM WWW** | Retrieval, embedding, and large-scale learning work | Dense retrieval, graph retrieval, large-scale ranking |
| **ACM SIGIR** | Information-retrieval depth adjacent to recsys | Learning-to-rank, position-bias, counterfactual LTR |
| **ACM CIKM** | Session / sequential / knowledge-graph recsys | BERT4Rec, S3-Rec, sequential modelling |
| **NeurIPS / ICML** | Foundational methods that filter into recsys later | Transformers, generative retrieval, RL / bandits, calibration |

The engineering-blog counterpart is as important as the peer-reviewed track. The high-signal set:

- [Netflix TechBlog](https://netflixtechblog.com/) and [Netflix Research](https://research.netflix.com/)
- [Spotify Research](https://research.atspotify.com/) and [Spotify Engineering](https://engineering.atspotify.com/)
- [LinkedIn Engineering](https://engineering.linkedin.com/blog)
- [Pinterest Engineering](https://medium.com/pinterest-engineering)
- [Meta AI Research](https://ai.meta.com/research/) and [Engineering at Meta](https://engineering.fb.com/)
- [Google Research blog](https://research.google/blog/) and [Google DeepMind](https://deepmind.google/discover/blog/)
- [ByteDance Research](https://research.bytedance.com/)
- [Airbnb Engineering & Data Science](https://medium.com/airbnb-engineering)
- [Instacart Tech Blog](https://tech.instacart.com/)
- [DoorDash Engineering](https://doordash.engineering/)

Not all of these publish on a predictable cadence. The point of the reading cadence is to **catch the signal when it lands**, not to check every blog every day.

## A weekly cadence that works

A workable staff-altitude cadence for one person is ~2 hours a week, split:

1. **Scan (20 min).** Run a saved search or RSS feed across the engineering blogs above and the arXiv categories `cs.IR`, `cs.LG`, `cs.CL`. Harvest titles only. Flag anything whose title plausibly touches the current roadmap or the next quarter's build-vs-adopt call.
2. **Triage (20 min).** Read abstracts + conclusions of the flagged items. Drop anything whose claim does not survive a sceptical read of the abstract (new architecture but no production or comparative baseline, "SOTA on MovieLens-1M", single-paper reproducibility critique territory — see Dacrema, Cremonesi, Jannach, *Are We Really Making Much Progress?*, RecSys 2019).
3. **Deep read (60 min).** Fully read one paper or one long-form engineering post per week. Take notes in a shared team doc keyed to the canonical cascade (see `03-canonical-industry-references.md`) — which stage, what delta from the baseline, what claim is new, what would it take to replicate internally.
4. **Share (20 min).** Post a one-paragraph summary to the team channel: title, canonical cascade stage, claim, strongest evidence, strongest objection, build-vs-adopt call.

Four weeks a month × one paper a week × one engineer = 48 papers / blog posts / year surveyed deeply, with ~200 scanned. For a team of five that scales to a couple hundred deep reads / year, which is enough to keep build-vs-adopt calls grounded.

## A quarterly cadence for the staff engineer

On top of the weekly cadence, a level-40 Recommendation Systems Engineer owns a **quarterly reading retrospective**:

- Pick the five to seven most load-bearing new papers or engineering posts of the quarter.
- Map them to the canonical cascade.
- Mark each as **ignore** (not relevant to our roadmap), **monitor** (watch for a second independent reference before investing), **investigate** (prototype or deep-read with intent to decide), or **adopt** (fold into the roadmap).
- Share the result at a team meeting; make the mapping decisions explicit so the team can argue them.

This cadence feeds directly into mod-113 (staff-scope recsys program leadership), where the quarterly review becomes an input to roadmap and build-vs-adopt decisions.

## Avoiding the common failure modes

A few failure modes are universal enough to call out:

- **Reading everything, doing nothing.** Bounded time; picking one deep read per week beats ten shallow scans.
- **Chasing SOTA on sampled metrics.** Krichene & Rendle, *On Sampled Metrics for Item Recommendation* (KDD 2020 Best Paper), is the required reference for why many "+3 % NDCG" headline numbers are measurement artefacts.
- **Confusing a single paper with a trend.** A single architecture win from one lab is not a trend. Two independent references with similar deltas are. A level-40 engineer requires the second reference before investing team time.
- **Ignoring the engineering blogs.** The deployed-ranker blogs (especially Airbnb, LinkedIn, Pinterest, Netflix, DoorDash, Instacart) describe production trade-offs peer-reviewed papers often skip — negative results, deprecated architectures, serving-latency realities. They are first-class reading, not supplementary.
- **Missing the regulatory track.** EU DSA Art. 27 / 38, EU AI Act Annex III, NYC LL 144, COPPA (and its 2024 FTC revisions), GDPR Art. 22, CCPA + CPRA, and sector-specific rules like FCRA update on their own cadence. A staff recsys engineer tracks the regulatory corpus in parallel to the paper corpus — usually through counsel or `ai-risk-engineer`, but with enough fluency to translate a new rule into a ranker / logging / evaluation requirement. Depth in mod-112.

## Why the cadence matters at level 40

At level 30 the question is "does the current model work." At level 40 the question is "is the current architecture still the right one, and what are the next two moves." That question cannot be answered without a cadence of reading that is faster than the roadmap. A staff recsys engineer who has read one new paper or deployed-ranker blog post a week for a year is simply *better calibrated* than one who reads whatever shows up in the design review.

This also feeds the team's pipeline: a weekly reading cadence is one of the easiest ways to develop senior engineers into the level-40 role, which is in scope for mod-113 (mentorship + promotion rubric).

## Summary

- Weekly cadence: 20 min scan, 20 min triage, 60 min deep read, 20 min share.
- Quarterly cadence: pick 5–7 load-bearing items, map to the canonical cascade, assign ignore / monitor / investigate / adopt.
- Venues: RecSys, KDD, WWW, SIGIR, CIKM, NeurIPS / ICML for the peer-reviewed track; Netflix / Spotify / LinkedIn / Pinterest / Meta / Google / ByteDance / Airbnb / Instacart / DoorDash for the engineering-blog track.
- Common failure modes: SOTA-on-sampled-metrics (Krichene & Rendle), single-reference-as-trend, ignoring the engineering blogs, missing the regulatory track.
- Exercise 05 turns this into a six-week rotation you execute now.
- The cadence feeds mod-113 (staff-scope recsys program leadership).
