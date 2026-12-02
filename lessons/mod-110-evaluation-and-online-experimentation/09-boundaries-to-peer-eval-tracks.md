# Boundaries to Peer Evaluation Tracks

## Motivation

The recsys-evaluation discipline covered in this module (and the counterfactual-offline discipline in mod-107) is not the only evaluation discipline in the broader ML and AI organisation. Two peer tracks at level 30 — **model-evaluation-engineer-learning** and **ai-eval-engineer-learning** — own specific depth that this module *deliberately consumes rather than re-derives*. The level-40 recsys engineer should know where those boundaries lie so that (a) they can hand off questions that are not their depth, (b) they can build effective working relationships with those peer engineers, and (c) they don't accidentally re-own territory that is better-served elsewhere in the organisation.

This chapter names the two boundaries explicitly. It is a scope document: what lives on this side, what lives on the other side, what the handoff protocol looks like.

## Peer 1: `model-evaluation-engineer-learning` (level 30)

### What that track owns

The model-evaluation-engineer-learning track is the **methodology-of-methodology** track. It covers the deep statistical foundations that this module and mod-107 use operationally. Specifically that track's level-30 engineer is expected to own:

- **Causal inference foundations.** Potential outcomes, Rubin causal model, ignorability, SUTVA. The theoretical framework underlying both the mod-107 counterfactual estimators and this module's A/B designs.
- **Debiased / double machine learning.** Chernozhukov et al. ECTA 2018's framework for using ML to estimate treatment effects while maintaining asymptotic normality and efficiency. Underlies modern HTE estimation (causal forests, R-learners, X-learners, DR-learners).
- **Semi-parametric efficiency bounds.** Hahn 1998 and subsequent — the theoretical lower bound on the variance of an ATE estimator; what "efficient" means formally and which estimators achieve it.
- **Advanced sequential testing theory.** Alpha-spending, Pocock boundaries, O'Brien-Fleming, mSPRT, always-valid inference formal derivation, e-values and e-processes (Shafer-Vovk, Ramdas, Grünwald, Howard, de Heide).
- **Experimental design theory.** Optimal experimental design, factorial designs, response-surface methodology, stratified / blocked randomisation theory.
- **Causal discovery.** Structure learning (PC, FCI, GES), do-calculus, instrument variables, regression-discontinuity.
- **Observational-study methodology.** Propensity-score matching, inverse-probability weighting formal theory, g-methods, marginal structural models.
- **Bayesian experimentation.** Bayesian optimal design, Bayesian A/B testing, posterior probability of improvement, decision-theoretic framings.

### What this module consumes vs. re-derives

This module uses several of those depth items operationally but does not re-derive them:

- **CUPED** (chapter 06) is applied as a specific regression-adjustment technique. The theoretical generalisation — "regression adjustment of outcomes on pre-treatment covariates" — is a semi-parametric efficiency topic owned by the peer track. If a team asks "is CUPED the right adjustment or should we use a more flexible g-estimation?", that is a peer-track consultation.
- **Sequential testing** (chapter 05) is applied via one of three named strategies. The derivation of always-valid p-values, the e-process framework, the subtle distinction between anytime-valid and fixed-horizon tests — peer track.
- **HTE decomposition** (chapter 05) is applied via slice tables with Bonferroni correction. Formal HTE estimation — causal forests, meta-learners, flexible nonparametric estimators of CATE — is a peer-track depth.
- **Graph-cluster designs** (chapter 07) are applied by picking a design. The variance estimator's formal derivation, the exposure-mapping assumption, the design-based vs. model-based trade-off — peer track.
- **Off-policy evaluation estimators** (mod-107 chapter 08) are applied as named recipes. The IPS / SNIPS / DR variance analysis, the semi-parametric-efficiency viewpoint on DR, the formal bias/variance trade — peer track.

### When to consult the peer engineer

Trigger moments for reaching out to the model-evaluation-engineer:

- A reviewer or stakeholder challenges the statistical validity of an A/B read ("is this the right test given the stopping rule?").
- A gate check or A/B result is close to the threshold and the launch decision rides on the methodological details.
- The team is adopting a new experimentation methodology (switching to always-valid p-values, adopting a new HTE method, bringing in a new causal estimator).
- A regulatory or legal context requires formal statistical documentation (FDA-style, finance compliance, GDPR-adjacent).
- The team is designing a non-standard experiment (adaptive design, factorial with interactions, regression-discontinuity on a product policy).

### How to hand off

A well-formed handoff to the peer engineer carries:

- The *decision question*: "should we ship this candidate?" or "how should we design this experiment?"
- The *context*: what the surface is, what the metric is, what the stakes are.
- The *current practice*: which methodology the team is currently using and why.
- The *specific technical question*: not "is this right?" but "given stopping rule X, is p-value Y interpretable as evidence of effect Z?"

The peer engineer returns a methodologically-grounded answer. The recsys engineer translates it back into operational practice for the team.

### What NOT to delegate

The recsys engineer owns:

- The business-metric definition (what does "engagement" mean on this surface?).
- The surface-specific slicing (which sub-groups matter?).
- The offline-metric slate (chapter 01).
- The pre-A/B gate thresholds in the launch-gate context (mod-107 ch. 10, calibrated to this surface's A/B outcomes).
- The ship / no-ship decision, informed by methodological guidance but owned by the launch team.

The division is: **methodology-of-methodology lives at the peer track; methodology-in-practice-for-recsys lives at this role**.

## Peer 2: `ai-eval-engineer-learning` (level 30)

### What that track owns

The ai-eval-engineer-learning track is the **application-layer / agent-loop evaluation** track. It covers the discipline of evaluating LLM-powered systems, especially those that execute multi-step agentic workflows. Specifically that track's level-30 engineer is expected to own:

- **LLM output evaluation.** Groundedness, factuality, faithfulness, toxicity, bias scoring, red-teaming taxonomies, LLM-as-judge methodology.
- **Agent-loop evaluation.** Tool-use correctness, plan validity, task-completion, multi-step reasoning assessment, trajectory-level scoring.
- **RAG / retrieval-augmented-generation evaluation.** Answer-relevance, context-relevance, citation correctness, hallucination detection, Ragas / DeepEval / Promptfoo-style frameworks.
- **Prompt and chain regression testing.** Snapshot-based testing, prompt-version comparison, LLM-grader calibration.
- **Human-in-the-loop evaluation.** Annotation guidelines, inter-annotator agreement, cost/quality trade-offs, calibration of human vs. model judgments.
- **LLM safety evaluation.** Red-teaming methodologies, adversarial-prompt banks, harm taxonomies.

### What this module does and doesn't cover

This module covers the evaluation of **classical and deep recommender models** — retrieval, ranking, calibration — where the output is a ranked list of items from a known catalogue and the metrics (NDCG, HR, recall, logloss) are well-defined.

When the recsys team adopts LLM-based approaches (mod-109 covers the generative-recsys territory), evaluation enters a hybrid regime. Specifically:

- **If the LLM is used as a feature-engineer** (generating embeddings, generating summaries, generating candidate IDs) and the final ranker is classical, **this module's discipline applies.** The LLM is a feature; the end-to-end metric is NDCG@K on the surface.
- **If the LLM is the ranker** (prompt-based list ranking, scoring via chain-of-thought) and outputs are still ranked items from a catalogue, **this module's discipline applies.** The LLM's internal reasoning is opaque; the surface metric is still NDCG@K.
- **If the LLM generates free-form responses** on top of the recsys output (conversational shopping, question answering with product recommendations, agentic shopping assistants), **the ai-eval-engineer-learning track's discipline also applies** on the generative side. Groundedness, factuality, policy-violation checks on the generated text — that track owns.
- **If the system is agentic** — the recsys LLM calls tools, hits APIs, executes multi-step plans — **the ai-eval-engineer-learning track's trajectory-evaluation discipline is primary.** Recsys metrics are a sub-component.

### Composition at the system boundary

The recsys engineer at level 40 should recognise the *composition point*: the LLM-generated response reads from the recsys-ranked list. There are two evaluations:

1. **Recsys-side.** Does the list the LLM reads from contain relevant items? NDCG@K, HR@K, Recall@K — this module's domain.
2. **Generation-side.** Does the LLM's response correctly refer to the items, cite them accurately, respect policy, not hallucinate items not in the list? — ai-eval-engineer-learning's domain.

Both must be measured. A perfect ranker feeding a hallucinating LLM is a bad product; a perfect LLM reading from an irrelevant ranker is also a bad product. The level-40 recsys engineer reports on (1) and consumes evaluation for (2); the level-30 ai-eval engineer does the reverse.

### When to consult the peer engineer

Trigger moments for reaching out to the ai-eval-engineer:

- The team is launching a conversational / agentic recsys feature (e.g., "ask the shopping assistant for a recommendation").
- A generated response contains text that the recsys team can't evaluate (free-form explanations, generated reviews, policy-sensitive descriptions).
- LLM-as-judge is being considered as an evaluation mechanism (common post-2023 for subjective quality assessment).
- The system uses an LLM to execute multi-step actions (place an order, modify a cart, book a stay).

### How to hand off

A well-formed handoff names:

- The *evaluation question*: "is the generated recommendation response safe, grounded, and useful?"
- The *context*: which recsys surface feeds this LLM, what the output format is, what the stakes are (consumer-facing? audit-sensitive?).
- The *interface*: what format the LLM input is (ranked list from this module), what format the LLM output is (text / structured JSON / tool calls).
- The *current eval harness*: what tests exist already, which gaps.

The ai-eval peer brings their eval framework (Ragas, DeepEval, Promptfoo, or in-house equivalents) to the system; the recsys engineer integrates it with the pre-A/B gate for the composite surface.

## The three evaluation-engineering tracks — a map

To place the three tracks (level 40 recsys-eval / level 30 model-eval / level 30 ai-eval) on a single map:

| Depth axis | model-eval (peer, L30) | recsys-eval (this role, L40) | ai-eval (peer, L30) |
|---|---|---|---|
| **What** | statistical methodology of evaluation | recsys end-to-end evaluation discipline | LLM / agent system evaluation |
| **Format** | theorems, estimators, confidence bounds | metric slate, offline gate, A/B standard | eval harness, red-team banks, trajectory tests |
| **Deliverable** | "the method is valid when X" | "ship / no-ship on recsys surface Y" | "the LLM response is grounded and safe on surface Z" |
| **Primary surfaces** | any ML task | retrieval, ranking, CTR, revenue | LLM outputs, RAG, agents |
| **Reference text** | Imbens-Rubin *Causal Inference*; Howard et al. anytime-valid papers | Kohavi-Tang-Xu + Dacrema-Cremonesi-Jannach | TBD (emerging field; no canonical text yet) |
| **Primary libraries / tools** | statsmodels, DoWhy, EconML, specific sequential-testing libraries | RecBole / Cornac / Elliot / Open Bandit Pipeline | Ragas, DeepEval, Promptfoo, LangSmith |
| **Cadence of deliverables** | ad-hoc methodology consult | per-launch | per-prompt / per-agent |

### Overlapping territories

Some topics genuinely overlap and require coordination:

- **HTE (heterogeneous treatment effects).** Both tracks care. Model-eval owns the formal estimators; recsys-eval owns the slice-table operationalisation; ai-eval owns HTE in LLM-user interactions.
- **CUPED-ML.** The specific application is recsys; the choice of ML model for the covariate is a model-eval question.
- **Sequential testing.** Recsys applies named recipes; model-eval owns the derivation.
- **LLM-as-judge in recsys eval.** The judge calibration is an ai-eval concern; the use in recsys ranker comparison is a recsys concern.

Handled correctly, the three tracks compose cleanly. Handled badly (one track trying to own everything), the organisation gets either shallow depth or redundant effort.

## The staff-scope view (mod-113 preview)

At staff and above, the level-40 engineer's role shifts to *composing* these tracks across the organisation. Mod-113 covers that explicitly. For this chapter, the key handoff is: the staff engineer is the one who negotiates the boundary between these three tracks at the organisational level — deciding, say, that the recsys-eval and ai-eval teams jointly own the conversational-shopping surface, with specific split of ownership, or that an in-house causal-inference team (model-eval peers) is embedded with the recsys team for a specific experiment program.

## Pitfalls specific to this chapter

- **Reinventing the methodology-of-methodology.** A recsys engineer who tries to derive their own always-valid p-value or their own HTE estimator is doing the peer track's job inefficiently. Reach out instead.
- **Ignoring the LLM composition at the surface.** An LLM-driven feature on top of recsys with no ai-eval discipline is a launch waiting to go wrong. Consult.
- **Wrapping model-eval methodology in internal lingo.** If the team invents "our propensity score correction" as a term and uses it without reference to the Rosenbaum-Rubin lineage, cross-team conversations become confused. Use canonical terms.
- **Assuming the peer track knows the surface.** The peer-track engineers don't know your surface's metric, your product priorities, or your user base. The handoff must include that context.

## Summary

- Two peer tracks at level 30 — `model-evaluation-engineer-learning` and `ai-eval-engineer-learning` — own depth this module deliberately consumes rather than re-owns.
- `model-evaluation-engineer-learning` owns methodology-of-methodology: causal inference theory, debiased ML, semi-parametric efficiency, sequential-testing derivations, experimental design theory, HTE formal estimators. Consult for methodological validity questions, borderline launches, non-standard designs.
- `ai-eval-engineer-learning` owns app-layer / agent-loop evaluation: LLM-output evaluation, RAG evaluation, trajectory evaluation, red-teaming. Consult when recsys is composed with LLMs for user-facing text, when the system becomes agentic, or when LLM-as-judge enters the eval loop.
- The recsys engineer at level 40 owns the recsys surface's end-to-end evaluation discipline — metric slate, offline gate, A/B design, ship/no-ship. Methodological depth is delegated; surface depth is owned.
- At staff scope (mod-113), the engineer composes the three tracks' outputs across the organisation.

This closes the module. The chapters have covered: offline slate (01), sampled-metric drift (02), reproducibility standard (03), benchmarking frameworks (04), trustworthy A/B (05), CUPED + interleaving (06), network / spillover / marketplace designs (07), the composite experimentation standard (08), and these peer-track boundaries (09). The exercises test each piece in isolation; the labs (planned for later cycles) compose them end-to-end on a realistic surface.
