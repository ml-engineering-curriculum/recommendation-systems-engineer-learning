# exercise-03: SASRec Self-Attentive Sequential Recsys

**Estimated effort:** 3 hours

## Objective

Build **SASRec** from chapter 05 on a public sequential-recsys benchmark (MovieLens-1M or Amazon-Beauty — the datasets the original paper uses) and compare against the GRU4Rec baseline from exercise 01. Report **HR@10** and **NDCG@10** per the standard leave-one-out protocol (Kang & McAuley, ICDM 2018). Measure training-time and quality deltas vs. GRU4Rec.

The emphasis is on four things:

1. The causal attention mask — correctly implemented so the model cannot peek at the future.
2. Sampled-softmax / BCE loss — not full softmax over the item catalogue.
3. The **candidate-independent** nature of the output — the user vector can be ANN-indexed (verify by running an ANN search against item embeddings).
4. Parallel training — confirm training throughput does **not** scale with sequence length the way GRU4Rec's does.

## Prerequisites

- Chapters 01, 02, and 05 of this module.
- Exercise 01 (GRU4Rec baseline you will compare against).
- `nlp-engineer-learning` peer: enough familiarity with transformer-encoder blocks that `nn.TransformerEncoderLayer` is not a black box. (You do not re-implement attention; chapter 11 of this module names this boundary.)
- Python 3.10+, PyTorch 2.x, a GPU (strongly preferred — attention parallelises across batch × sequence).
- MovieLens-1M (1 M ratings, 6 K users, 4 K movies) and/or Amazon-Beauty (200 K reviews, 22 K users, 12 K items). Both are standard SASRec benchmarks.

## Problem statement

Train SASRec on one of the two datasets following the paper's leave-one-out evaluation protocol and compare against GRU4Rec. The headline comparison: HR@10 / NDCG@10, training wall-clock, and the ratio of the two models' training time as the sequence length L grows (L = 50 vs. L = 200).

## Requirements

### Part A — data preparation

1. Download the dataset. For each user, sort interactions chronologically.
2. Build the SASRec-protocol splits: for each user, the **last** item is the test set, the **second-to-last** is the validation set, everything before is training.
3. Filter users with fewer than 5 interactions and items with fewer than 5 interactions. Reindex items to `[1, N_items]` (reserve 0 for padding).
4. Build fixed-length training sequences: for each user, left-pad / truncate to length L = 50 (paper default); the input is `[s_1, …, s_{L-1}]` and the targets (for the causal next-item loss) are `[s_2, …, s_L]` with a padding-aware loss mask.

### Part B — model

1. Implement SASRec per chapter 05: item embedding + learned positional embedding + stack of B causal self-attention blocks + tied-weight prediction head. Use `nn.TransformerEncoderLayer(norm_first=True, activation='gelu', batch_first=True)` for the block — do not re-implement attention (this is the `nlp-engineer-learning` peer's territory).
2. Hyperparameters (paper defaults):
   - Embedding / hidden dim `d = 64`.
   - Number of blocks `B = 2`.
   - Number of heads `n_heads = 1` (paper default; try 2 as a stretch).
   - Max sequence length `L = 50` for MovieLens-1M, 200 for ML-1M-long stretch.
   - Dropout 0.2.
3. Implement the **causal mask** as an upper-triangular `-inf` matrix passed to `encoder(x, mask=causal_mask)`. Verify by printing the mask and confirming positions ≥ 2 attend to 1 but position 1 does not attend to 2.

### Part C — training

1. Loss: **sampled BCE** — at each position t, score the target `s_{t+1}` and K sampled negatives; `L = -log σ(score_pos) - Σ_k log(1 - σ(score_neg_k))`. K = 100 is a reasonable start; mix in-batch + popularity-corrected uniform negatives.
2. Optimiser: Adam, LR 1e-3, β = (0.9, 0.98), weight decay 0.0. Batch size 128.
3. Train for enough epochs that validation NDCG@10 plateaus (usually 100 – 300 epochs on ML-1M; much faster on small Beauty).
4. **Early stopping** on validation NDCG@10 with patience 20 epochs.

### Part D — evaluation

1. Compute **HR@10** and **NDCG@10** on the test set. Standard SASRec protocol: for each test user, rank the held-out positive item against 100 randomly sampled negatives (items the user has not interacted with); report HR@10 (positive in top-10) and NDCG@10.
2. **Sanity check the ANN property.** Build a FAISS flat index on the item embeddings `E`. For 10 random test users, compute the user vector `f_L` (last-position hidden state), query the FAISS index for top-10 nearest items, and confirm the held-out positive is in the top-10 for a reasonable fraction (should match or exceed HR@10).
3. **Training-throughput comparison vs. GRU4Rec** (from exercise 01):
   - Fix sequence length L = 50; measure step throughput (samples/sec) for both. SASRec should be comparable or slightly faster.
   - Repeat with L = 200. SASRec should be *much* faster than GRU4Rec (3 – 10×) because of parallel training.
   - Report both numbers in `results.md`.

### Part E — deliverables

Under `lessons/mod-106-sequential-and-session-recsys/exercises/exercise-03/your-work/`:

1. `data.py` (SASRec-protocol splits + leave-one-out), `model.py`, `train.py`, `eval.py`.
2. `ann_check.py` — the FAISS-based retrieval sanity check.
3. `results.md`:
   - HR@10 / NDCG@10 for SASRec and GRU4Rec on the same dataset.
   - Training-throughput table at L = 50 and L = 200.
   - Short narrative on whether SASRec beat GRU4Rec on quality, throughput, or both.

## Starter guidance

- **Verify the causal mask early.** Overfit a single sequence of length 10 for a few steps with and without the mask. Without the mask, the model perfectly predicts the next item (because it sees it). With the mask, it does not. If both work, the mask is broken.
- **Pad-aware loss.** Positions where the input is padding (or the target is padding) must not contribute loss. Zero them out with a mask.
- **Shared / tied item embeddings.** The input embedding and the output projection use the *same* table. If you accidentally allocate two, the model is twice as big and quality may drop (the reduction in effective-samples-per-row hurts).
- **Positional embedding, not positional *encoding*.** Paper uses a learned `nn.Embedding(max_len, d)`, not sinusoidal. Use the learned one for the baseline.
- **Beauty converges in minutes.** ML-1M takes an hour on a modern GPU; Beauty takes minutes. Use Beauty to iterate on code, ML-1M for the final numbers.
- **Negatives.** The paper samples one negative per positive per step. Modern re-implementations often use K = 100 — which gives much more stable training. Pick K, state it.

## Acceptance criteria

- All deliverables present.
- HR@10 and NDCG@10 at or above the published SASRec paper numbers on the chosen dataset: **ML-1M: HR@10 ≈ 0.7 – 0.8, NDCG@10 ≈ 0.5 – 0.6**; **Beauty: HR@10 ≈ 0.48, NDCG@10 ≈ 0.34**. Approximate — well-tuned reproductions hit these ballparks; a clear miss (e.g., HR@10 < 0.3 on ML-1M) means something is wrong.
- SASRec HR@10 ≥ GRU4Rec HR@10 on the same dataset (SASRec beats the RNN baseline per paper; if not, debug).
- The **ANN sanity check** demonstrates that the SASRec user vector is meaningfully retrieved against item embeddings: a FAISS top-10 contains the held-out positive at the same rate as the standard-evaluation HR@10. This confirms the candidate-independent property.
- The **training-throughput comparison** shows the expected pattern: SASRec throughput is roughly constant in L (within 2×); GRU4Rec throughput degrades noticeably at L = 200 vs. L = 50.

## Stretch goals

- Swap the learned positional embedding for **rotary positional embedding (RoPE)**. Extend `max_len` from 50 to 500 at serve time. Measure whether quality degrades. (This is the `nlp-engineer-learning` boundary exercise — use the peer track's RoPE implementation, do not re-derive.)
- Replace sampled BCE with **full categorical cross-entropy** over the item vocabulary. Measure quality and wall-clock. For small datasets (Beauty), full softmax is feasible and can slightly improve quality.
- Add **S³-Rec's Associated Attribute Prediction** auxiliary loss on top of SASRec's next-item loss (requires item attribute metadata — MovieLens genres work). Measure HR@10 / NDCG@10 delta. This previews exercise 04's cousin.
- Extract the final user embedding `f_L` for every user in the test set, write to Parquet, and show this is the format a PinnerFormer-style serving layer (exercise 05) will consume.
- Train on sequences of length 200 and plot HR@10 vs. position-in-sequence. Do predictions improve as the model sees more context?
