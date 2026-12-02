# exercise-01: Item-KNN and User-KNN From Scratch on MovieLens

**Estimated effort:** 2 hours

## Objective

Implement item-KNN and user-KNN **from scratch** on MovieLens-25M, with pluggable similarity metrics (cosine, Pearson, adjusted cosine, Jaccard), and produce an honest side-by-side evaluation table. This is the canonical baseline every subsequent exercise compares against.

The outcome is a small Python module (one file is fine) that:

- Loads MovieLens-25M into a sparse user-item matrix.
- Computes item-item (and user-user) similarity matrices with each of the four metrics.
- Serves top-N recommendations with both item-KNN and user-KNN.
- Evaluates Recall@10, NDCG@10, and MAP@10 on a held-out split.
- Reports timing and memory alongside quality.

## Prerequisites

- Chapter 01 of this module (neighborhood CF and the scale-vs-coverage wall).
- Working `numpy`, `scipy.sparse`, `pandas` installation.
- MovieLens-25M downloaded from <https://grouplens.org/datasets/movielens/25m/>. Confirm the SHA-256 against the GroupLens page before using.

## Steps

1. **Load and preprocess.** Read `ratings.csv`. Filter out users with fewer than 5 ratings and items with fewer than 5 ratings (apply the filter **once**, in that order, not iteratively — document whichever choice you make). Save the filtered table so the rest of the exercise is reproducible.
2. **Train / test split.** Use a time-based split: for each user, hold out their last 20 % of interactions (by `timestamp`) as the test set. Save the exact (user, movie, timestamp) triples in both sets to a file, so the evaluation is reproducible by anyone receiving your repo.
3. **Build the sparse interaction matrix.** Construct `R: csr_matrix` of shape `(|U|, |I|)` with values = ratings. Make the user/item code mapping reproducible (`pandas.Categorical` with a saved mapping).
4. **Implement the four similarity metrics.**
   - `cosine_similarity(R)` — L2-normalise columns (for item-item) or rows (for user-user), then matrix-multiply.
   - `pearson_similarity(R)` — mean-centre by user or item, then cosine on the centred matrix.
   - `adjusted_cosine_similarity(R)` — subtract **user** means from each entry, then cosine on **item** columns.
   - `jaccard_similarity(R)` — on the binarised matrix.
   - Each metric should return a sparse top-k similarity matrix (keep only the top-k neighbours per row). Making the full dense matrix for MovieLens is feasible on a workstation but inefficient; writing the top-k truncation into the similarity computation is part of the exercise.
5. **Serve top-N.**
   - Item-KNN: $\hat r_{ui} = \sum_{j \in N_k(i) \cap I_u} \text{sim}(i, j) r_{uj}$.
   - User-KNN: symmetric. Centre by user mean for Pearson and adjusted-cosine variants.
6. **Evaluate.** For each (user, metric, k) combination, report Recall@10, NDCG@10, MAP@10 against the full catalog (not a sampled subset — chapter 08 explains why). Report mean runtime per user and total memory at peak.
7. **Produce the comparison table.** Rows: {item-KNN, user-KNN} × {cosine, Pearson, adjusted-cosine, Jaccard} × k ∈ {10, 50, 100, 500}. Columns: Recall@10, NDCG@10, MAP@10, mean serve time per user, peak memory.
8. **Write the one-page interpretation.** Which similarity + k combination won on each metric? Where did the scale wall start to bite (memory, time)? What would need to change to run this on a 10×-larger catalog?

## Starter guidance

- The naive dense $|I|^2$ matrix is ~105 GB at MovieLens-25M dimensions in float32. Do **not** go that route. Compute similarity in batches of item columns, truncate each batch to top-k, and discard the rest. `scipy.sparse.csr_matrix` + `numpy.argpartition` is the standard approach.
- For Pearson / adjusted-cosine, subtract means **before** the sparse multiplication — the sparsity structure must be preserved (centred zeros remain zeros in the sparse representation; implicit zeros stay implicit).
- For user-KNN at MovieLens-25M scale, compute similarity on demand per prediction rather than materialising the full user-user matrix (there are more users than items).
- Use a popularity (TopPop) baseline as a sanity check. If any KNN variant is below TopPop, something is wrong with the pipeline.

## Acceptance criteria

- One Python file (or a small package) checked in alongside this prompt.
- Reproducible: `python run.py` end-to-end (downloads the dataset or reads from a documented path, builds the split, trains all 8 variants, writes the result table).
- Comparison table printed to stdout **and** saved to a CSV / markdown file.
- TopPop baseline included in the table.
- Full-catalog evaluation; **no sampled negatives**.
- A `README.md` paragraph explaining which metric + k combination won, and why the result is consistent (or not) with chapter 01's discussion of similarity-metric trade-offs.
- Pin dependencies in a `requirements.txt` or `pyproject.toml` so the result reproduces on a fresh machine.

## Stretch goals

- Add significance weighting (Herlocker et al., SIGIR 1999) to Pearson and measure the impact on low-overlap pairs.
- Add locality-sensitive-hashing-based approximate top-k (Charikar, STOC 2002; `datasketch` is a reasonable library). Report the Recall@10 cost of the approximation at various hash-table sizes.
- Rerun on Amazon Reviews 2023 *Books* and Yelp to see how the similarity-metric ordering changes with catalog density. Note where your single-machine budget first fails; this is where the module hands off to ALS (exercise 02).
- Diagnose where the KNN pipeline *under-covers* the catalog — which items are never recommended, and what fraction of tail items this represents. Set up for the cold-start discussion in exercise 06.
