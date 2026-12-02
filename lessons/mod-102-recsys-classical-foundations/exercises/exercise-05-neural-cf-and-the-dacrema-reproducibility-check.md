# exercise-05: Neural CF and the Dacrema Reproducibility Check

**Estimated effort:** 2 hours

## Objective

Implement NCF (GMF + MLP + NeuMF, per He et al., WWW 2017), reproduce the published training recipe faithfully, and then **run the Dacrema-Cremonesi-Jannach reproducibility check** against three well-tuned classical baselines on the same split and the same full-catalog evaluation protocol. The goal is to feel — with your own numbers — whether NCF beats a tuned MF / BPR / item-KNN baseline on MovieLens-25M. Most published runs do not; your run probably will not either. That outcome, backed by your table, is the point of the exercise.

## Prerequisites

- Chapter 06 of this module.
- Exercises 01, 02, 03 completed (classical-baselines table).
- Optional: exercise 04 FM table.
- PyTorch installed.
- Cornac installed for the cross-check (`pip install cornac`).

## Steps

1. **Reuse the MovieLens-25M split from exercises 01–03.** Same train / test / validation triples.
2. **Implement NCF.** Three models in one file:
   - **GMF.** Embedding tables of dim `k_gmf=16`, element-wise product, linear projection, sigmoid.
   - **MLP.** Separate embedding tables of dim `k_mlp=16`, concatenation, MLP `[64 → 32 → 16]` with ReLU, sigmoid.
   - **NeuMF.** Separate GMF and MLP embedding tables, concatenate branch outputs, linear projection.
   Follow chapter 06's reference implementation. Match the paper's recipe: pretrain GMF and MLP individually; initialise NeuMF with their embeddings; fine-tune.
3. **Train with uniform random negative sampling** (4 negatives per positive, as in the paper). Adam at lr=0.001, 20 epochs, batch_size=256.
4. **Set up the fair-comparison table.** Run Cornac's `Experiment` on MovieLens-25M with **equal hyperparameter tuning budget** (say, 50 Optuna trials each) for:
   - `MostPop` (sanity).
   - `ItemKNN` (cosine and adjusted cosine).
   - `MF` / `BPR` / `WMF` (your tuned best from exercises 02 / 03).
   - Your NCF (GMF / MLP / NeuMF).
   - Cornac's `NCF` as a reference cross-check.
5. **Evaluate every model under full-catalog evaluation.** Recall@10, NDCG@10, MAP@10, MRR. **Do not sample negatives for evaluation.**
6. **Report the Dacrema table.** One row per model. Highlight which of NCF variants beats which baseline, and by how much. Include the per-model tuning budget and the search spaces.
7. **Report under *also* a 99-sampled-negative evaluation.** Produce a second table using 99 random negatives per held-out positive (the original NCF-paper protocol). Compare the two tables side by side. Did the ranking of models change?
8. **Write the one-page interpretation** addressing:
   - Did your NeuMF beat tuned MF / BPR on full-catalog evaluation? By how much?
   - Did the model ranking change between the sampled and full-catalog protocols? (This is the Krichene-Rendle critique, chapter 08.)
   - What is your own build-vs-adopt conclusion for NCF on this data?

## Starter guidance

- The NCF paper's recommended hyperparameters (`k=16`, `[64, 32, 16]` MLP) are a starting point; feel free to tune, but tune every baseline with equal budget.
- Cornac's `BaseMethod` has a `rating_threshold` arg for binarising; pick a threshold consistent with your other exercises.
- Cornac's `NCF` and RecBole's `NeuMF` are both available cross-checks. Running Cornac is enough for this exercise; add RecBole as a stretch goal.
- The 99-sampled-negative protocol is what the original paper used. Implementing it is a matter of, for each held-out positive, drawing 99 random non-interacted items, scoring 100 items total, and computing Recall@10 / NDCG@10 on that 100-item ranking. Compare per-user averages.
- Seed the negative sampler for both training and evaluation.

## Acceptance criteria

- Reproducible training + evaluation script.
- Two tables: (a) full-catalog evaluation, (b) 99-sampled-negatives evaluation. Both include MostPop, ItemKNN, BPR / ALS, MF, NCF-GMF, NCF-MLP, NCF-NeuMF, and Cornac's `NCF` cross-check.
- Documented hyperparameter budgets per model (same 50 trials each).
- A README paragraph that states whether NeuMF beat the tuned classical baselines on your run, and whether the model ranking flipped between sampled and full-catalog evaluation.
- Pinned dependency versions.

## Stretch goals

- Rerun under RecBole as a third cross-check. If RecBole and Cornac disagree by more than noise, that is a reproducibility story worth writing up.
- Retune everything on Amazon Reviews 2023 (one category) and Yelp. Does the "classical baselines beat NCF" result hold? On what datasets does NCF start to win?
- Implement the Krichene-Rendle sampled-metric bias correction (closed form in the paper). Apply it to the sampled-protocol table and confirm the corrected numbers are closer to the full-catalog numbers.
- Add Rendle-Krichene-Zhang-Anderson 2020's "dot-product MF with proper tuning" result to your table. Reproduce their claim that a well-tuned dot-product MF matches or beats NeuMF.
