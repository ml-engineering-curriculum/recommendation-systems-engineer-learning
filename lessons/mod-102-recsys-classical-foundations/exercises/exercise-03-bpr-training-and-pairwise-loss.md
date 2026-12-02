# exercise-03: BPR Training and Pairwise Loss

**Estimated effort:** 2 hours

## Objective

Implement a from-scratch Bayesian Personalized Ranking matrix factoriser in PyTorch, with pluggable negative-sampling strategies (uniform, popularity-weighted, in-batch hard-negative mining), and compare it against `implicit.bpr.BayesianPersonalizedRanking`, the implicit-ALS model from exercise 02, and the item-KNN baseline from exercise 01 — all on the **same train / test split**.

The learning goal is to feel, in code, that the ranking loss is scorer-agnostic and that the negative-sampling distribution dominates convergence quality more than any other knob. By the end you should be able to state — with a plot — which sampling strategy beat which, and why that matches (or contradicts) the discussion in chapter 04.

## Prerequisites

- Chapter 04 of this module.
- Exercises 01 and 02 completed (the baselines table reuses their results).
- PyTorch installed.
- `implicit` installed for the cross-check.

## Steps

1. **Reuse the MovieLens-25M split from exercises 01 / 02.** No new split — the comparison across models must use identical ground truth.
2. **Implement BPR-MF in PyTorch** following chapter 04's scaffold. Keep the scorer and the loss separate so you can swap scorers (plain MF, biased MF, FM in exercise 04) without touching the loss.
3. **Implement three negative-sampling strategies.**
   - **Uniform random.** `j = random.randint(0, |I|-1)`; resample if `j ∈ I_u^+`.
   - **Popularity-weighted.** Precompute `p(j) ∝ count(j)^β` for `β ∈ {0.5, 0.75, 1.0}`; draw `j` from that distribution.
   - **In-batch hard-negative.** For each positive `(u, i)` in a batch of size `B`, draw `K` candidate negatives, score them all with the current model, and keep the top-scoring one that is not in `I_u^+` as the hard negative.
4. **Train three models**, one per sampling strategy. Fix everything else: factors=128, lr=0.01, reg=0.001, 100 epochs, batch_size=1024. Record training loss and validation NDCG@10 per epoch.
5. **Compare against the baselines table.** Add rows to the table from exercise 02: BPR-MF-uniform, BPR-MF-popularity, BPR-MF-hard-negative, `implicit.bpr.BayesianPersonalizedRanking` default. Columns: Recall@10, NDCG@10, MAP@10, MRR, training time, model size.
6. **Produce two convergence plots.**
   - Validation NDCG@10 vs epoch for each of the three sampling strategies on one axis.
   - Training loss vs epoch for each of the three on another axis. Compare the convergence shape.
7. **Write the one-page interpretation.** Did hard-negative mining beat uniform? By how much? At what training-time cost? How did the result depend on `β` for popularity-weighted? Did `implicit.bpr`'s default land in the same neighbourhood as your uniform PyTorch implementation?

## Starter guidance

- The one-screen PyTorch BPR-MF in chapter 04 is a correct starting point. Use `nn.Embedding` for the user and item tables.
- Use `torch.optim.Adam` with `lr=0.01` by default. SGD at `lr=0.05` is an alternative; both appear in the literature.
- For hard-negative mining: batch size `B` positives, draw `K = 10` candidate negatives each; score as `u ⋅ j_k`; take the arg-max as the hard negative. Watch GPU memory — `B * K` dot products per step.
- Full-catalog validation is expensive at every epoch; evaluate on a 10 % user sub-sample for the per-epoch plot and on the full validation set at the end of training.
- Seed every stochastic step (negative sampling, batch shuffling, embedding init). Reproducibility is part of the exercise.

## Acceptance criteria

- One reproducible training script that reads the saved MovieLens split, trains all three sampling variants, and writes the comparison rows to the exercise-02 table.
- Four rows added to the comparison table: three PyTorch BPR-MF variants + `implicit.bpr` default.
- Two convergence plots saved as PNG / SVG.
- Full-catalog final evaluation; no sampled negatives.
- A README paragraph summarising which sampling strategy won, at what training-time cost, and whether this matches the chapter-04 claim.

## Stretch goals

- Swap the scorer from MF to a shallow FM (chapter 05 scaffold) **without changing the loss**. Show that the BPR loss is scorer-agnostic.
- Add a WARP-style loss (Weston et al., IJCAI 2011) implementation and compare. (This is what LightFM's default does.)
- Measure sample efficiency: NDCG@10 as a function of *number of triples seen*, not epochs. Hard-negative mining typically dominates here.
- Reproduce on Yelp and Amazon Reviews 2023 (one category). Does the best sampling strategy flip across datasets? Interpret the result in terms of catalog density.
- Try the `BPR` implementation in Cornac as a fourth cross-check. Three independent implementations landing in the same numerical neighbourhood is the strongest reproducibility signal.
