# exercise-04: BERT4Rec Bidirectional MLM Pretraining

**Estimated effort:** 3 hours

## Objective

Build **BERT4Rec** from chapter 06 on the same benchmark you used for exercise 03 (SASRec), apply the **Petrov & Macdonald (RecSys 2022) replication protocol**, and measure whether BERT4Rec actually beats SASRec given a matched training budget. Report **HR@10** and **NDCG@10**; produce the headline number this module demands — *the delta between BERT4Rec and SASRec on your data, under both default and well-tuned training budgets*.

The emphasis is on the **replication caveat**. The naive comparison against SASRec usually favours SASRec (because the paper's reported BERT4Rec numbers require tuning beyond the defaults). Your job is to run the experiment honestly and produce the comparison that chapter 06 says is the right one to care about.

## Prerequisites

- Chapters 05 and 06 of this module.
- Exercise 03 (SASRec baseline — you compare against its HR@10 / NDCG@10 here).
- Python 3.10+, PyTorch 2.x, GPU.
- The same dataset you used in exercise 03 (MovieLens-1M or Amazon-Beauty).

## Problem statement

Train BERT4Rec on your chosen dataset; compare directly to the SASRec from exercise 03. Run two training regimes:

1. **Default budget.** Match the epoch count and hyperparameter settings from exercise 03's SASRec. This is the "fair at matched compute" comparison.
2. **Tuned budget.** Run the Petrov & Macdonald protocol: train BERT4Rec for substantially more epochs (3 – 10× the SASRec budget), search the mask-fraction ρ ∈ {0.1, 0.15, 0.2, 0.3}, and report the best-found numbers.

Produce a comparison table with HR@10 / NDCG@10 for each cell, plus training cost per cell.

## Requirements

### Part A — data preparation

1. Reuse exercise 03's data preparation. The split protocol (leave-one-out: last item test, second-to-last valid, rest train) is identical.
2. Add a special **mask token** id: item ids now range `[1, N_items]`, mask token is `N_items + 1`, padding is 0. The item embedding table has `N_items + 2` rows.

### Part B — model

1. BERT4Rec per chapter 06: item + positional embedding → B self-attention blocks (full attention, **no causal mask**) → tied-weight prediction head.
2. Hyperparameters (paper defaults):
   - Hidden dim `d = 64`, blocks `B = 2`, heads `n_heads = 2`, dropout 0.1.
   - Max sequence length `L = 50`.
3. **Masking strategy.** At each training example:
   - With probability `ρ`, replace each position's item with the mask token.
   - Record a loss mask that is True at masked positions, False otherwise.
   - *Last-position masking*: in some fraction of examples (10 – 20 %), always mask the last position — this matches the serving pattern and reduces train/serve skew.
4. The loss is sampled-BCE or sampled cross-entropy over masked positions only.

### Part C — training

Run **two regimes**:

1. **Default-budget BERT4Rec.** Match the SASRec epoch count from exercise 03. Use ρ = 0.2 (paper default). One hyperparameter choice, one training run.
2. **Petrov-Macdonald BERT4Rec.** Train for 3 – 10× the epoch count. Sweep ρ ∈ {0.1, 0.15, 0.2, 0.3} — run four jobs, select the best-validation one for the reported number.

Log per-epoch training loss and validation HR@10 / NDCG@10 for both regimes.

### Part D — evaluation

1. Compute HR@10 / NDCG@10 on the test set using the **standard protocol** (positive vs. 100 sampled negatives). To predict at test time, append the mask token at position L+1 and read the model's score at that position.
2. **Serving-skew check.** Also evaluate the model by masking the *second-to-last* position (as if predicting the last-observed item). Compare HR@10 / NDCG@10 at the last vs. second-to-last position. A well-trained model should perform similarly at both; a large gap signals train-serve skew.
3. Produce a **replication-study-style table**:

   | Model                               | Train epochs | HR@10 | NDCG@10 | Δ vs. SASRec |
   |-------------------------------------|--------------|-------|---------|--------------|
   | SASRec (exercise 03)                |              |       |         | 0            |
   | BERT4Rec (default budget, ρ=0.2)    |              |       |         |              |
   | BERT4Rec (tuned, best ρ)            |              |       |         |              |

### Part E — deliverables

Under `lessons/mod-106-sequential-and-session-recsys/exercises/exercise-04/your-work/`:

1. `data.py` (with masking), `model.py` (BERT4Rec), `train.py`, `eval.py`.
2. `results.md`:
   - Replication-study table.
   - 3 – 5 sentences on whether bidirectional pretraining was worth it for you.
   - Reference to Petrov & Macdonald RecSys 2022 (`resources.md`).

## Starter guidance

- **Reuse the SASRec code where possible.** The transformer block is identical; only the mask (causal → no mask) and the loss (next-item → masked-item) change. Resist the temptation to rewrite from scratch.
- **Watch for a classic failure.** Full attention with no causal mask + a "predict-the-next-item" loss where the next item is in the input → the model trivially solves the task. The mask token is what makes the task non-trivial. Double-check that masked positions have their item id replaced with the mask token before the forward pass, not after.
- **Mask-fraction matters a lot.** ρ = 0.2 vs. ρ = 0.1 can shift HR@10 by several percentage points. This is the single most sensitive hyperparameter; the Petrov & Macdonald paper's point is partly that the original BERT4Rec paper under-explored it.
- **Train long.** BERT4Rec is a *slower learner* than SASRec at matched epochs. The whole point of the tuned-budget comparison is that it needs more epochs, not fewer. Resist early-stopping it as aggressively.
- **Don't expect BERT4Rec to always win.** Honestly, it may lose or tie on your dataset. That is the module's lesson, not a bug.

## Acceptance criteria

- All deliverables present.
- Replication-study table complete across the three required rows.
- Serving-skew check reported (HR@10 at last vs. second-to-last position).
- The `results.md` narrative explicitly addresses the question "does bidirectional pretraining pay on this data" with a yes/no/mixed answer and the evidence.
- At minimum, the **tuned BERT4Rec** reaches HR@10 ≈ SASRec's HR@10 ± 10 %. A large gap in either direction indicates a bug (if BERT4Rec is far below) or a data-size artefact (if far above — small datasets can be noisy).

## Stretch goals

- Add **S³-Rec pretraining** on top of BERT4Rec: run MIP + AAP + MAP + SP pretext tasks (chapter 07), then fine-tune on the standard masked-item loss. Measure the HR@10 delta vs. plain BERT4Rec. Requires an attribute-rich dataset (MovieLens genres suffice).
- Measure **BERT4Rec with causal mask restored** — a BERT4Rec-shape architecture with SASRec-style causal attention. This is "SASRec with masked-item loss"; compare to all three above.
- Scale to **MovieLens-25M** or **Amazon-Books** and repeat. The replication-study paper argues that bigger datasets are where BERT4Rec more consistently beats SASRec — test the claim.
- Add a **production-realism serving test**: simulate 10 serving requests per second with the model loaded on CPU, measure p99 latency, and compare to SASRec. Should be nearly identical — one transformer forward pass either way.
