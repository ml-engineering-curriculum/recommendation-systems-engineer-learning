# exercise-03: Dacrema Reproducibility Check on Two Neural Recsys Claims

**Estimated effort:** 2 hours

## Objective

Apply the Dacrema-Cremonesi-Jannach reproducibility standard (RecSys 2019 Best Paper) to two claimed neural-recsys improvements: one you expect will survive the matched-baseline bar, and one you expect will not. Produce a short reproducibility report for each, structured as the six-item checklist from chapter 03 (matched baselines, matched hyperparameter budgets, matched splits, ablations, multiple-benchmark replication, statistical significance).

This exercise rehearses the engineer's actual job of evaluating *external* claims before adopting them into the production pipeline. By the end, you should have a concrete sense of how long it takes to run a Dacrema check and a template for the write-up.

## Prerequisites

- Chapter 03 of this module (Dacrema Reproducibility Standard).
- Exercise 01 (metric slate module) + Exercise 02 (full-catalogue evaluation).
- Chapter 04 (benchmarking frameworks) read; install one of RecBole, Cornac, or Elliot for your baselines.
- Python 3.10+, `numpy`, `scipy`, `pandas`, one of the benchmark frameworks, `optuna` (or Ray Tune) for matched sweeps.

## Problem statement

### Part 1 — pick two claims

Pick two recent neural-recsys papers from a top venue (RecSys, SIGIR, WWW, CIKM, KDD, WSDM). The criteria:

- Both papers must report improvement over a classical baseline (ItemKNN, SVD, BPR, MF) on at least one public benchmark (MovieLens, Amazon, Yelp, Pinterest, Gowalla, LastFM — something you can replicate at a laptop scale).
- Both must publish their evaluation protocol in enough detail that you can reproduce the split and the baseline comparison.
- Choose one that you expect to survive (candidate suggestions: **Mult-VAE** Liang et al. WWW 2018 — Dacrema already showed this survives; **LightGCN** He et al. SIGIR 2020 — more recent, mixed replication reports).
- Choose one that you suspect may not survive (candidate suggestions: papers Dacrema identified as failing replication in their RecSys 2019 study — SpectralCF, ConvNCF, CMN, MF-based NeuMF; or a newer paper that reports a very large improvement over a single under-tuned baseline).

Document your choices with citations in the write-up: paper title, authors, year, venue, exact claim ("+X% HR@10 vs. ItemKNN on Pinterest").

### Part 2 — run the Dacrema checklist on each

For each paper, run through the six checklist items:

**[1] Matched baselines.** Implement and tune:
- ItemKNN (cosine similarity, shrinkage ∈ {0, 10, 100, 1000}, k ∈ {5, 10, 25, 50, 100, 200}).
- Pure SVD / FunkSVD (d ∈ {16, 32, 64, 128}, λ ∈ {0.001, 0.01, 0.1, 1.0}).
- Popularity baseline (no tuning).
- BPR with proper tuning (d ∈ {16, 32, 64, 128}, lr, wd).

Use your framework of choice (RecBole makes this cheapest).

**[2] Matched hyperparameter budgets.** Use Optuna or the framework's built-in sweeper to run the same budget (recommended: **30 configs per model** including the paper's neural claim) on the same validation set. Report the sweep's best-validation and final-test metrics.

**[3] Matched data splits.** Use the paper's reported split protocol exactly. Filter to the same user / item thresholds. Document any deviation.

**[4] Ablation table.** For each claim's neural model, run at least two ablations (disable one architectural component, swap a loss, etc.) to characterise which part is load-bearing. The ablation doesn't need to be exhaustive — pick 2 – 3 likely-load-bearing components per paper.

**[5] Multiple benchmarks.** Run both claims on at least two datasets (the paper's dataset + one more of your choice). If the paper's improvement does not survive on the second dataset, report that.

**[6] Statistical significance.** All reported numbers carry paired-bootstrap 95 % CIs (from exercise 01's module) over users.

### Part 3 — the reproducibility report

For each paper, produce a 1 – 2 page `report_<paper_slug>.md` with sections:

1. **Claim summary.** What did the paper claim, on which benchmark, vs. which baseline?
2. **Dacrema checklist.** One subsection per item, pass/fail/caveat with raw numbers.
3. **Final table.** Best-tuned baselines vs. reported-and-reproduced neural result, with CIs, on the paper's dataset and on your second dataset.
4. **Verdict.** One of three: `replicated (survives Dacrema)`, `partially replicated (survives on some dimensions, not others)`, `fails to replicate (does not survive matched-baseline tuning)`. Specifically name which checklist items passed vs. failed.
5. **If failed — what would you do with this paper?** If you were a staff recsys engineer whose team wanted to adopt this model, what's your recommendation?

### Part 4 — deliverables

Place all files under `lessons/mod-110-evaluation-and-online-experimentation/exercises/exercise-03/your-work/`:

1. `paper_1_slug/` — one subdirectory per paper:
   - `README.md` — paper, claim, citation.
   - `run.py` — the full reproduction script (data load, baseline sweep, neural reproduction, ablations, report generation).
   - `results.md` — the per-paper report.
2. `paper_2_slug/` — same structure.
3. `summary.md` — top-level 1-paragraph summary of your two findings.

## Starter guidance

- **Scoping to 2 hours is aggressive.** Full reproduction of a neural paper can take days. For this exercise, focus on the matched-baseline bar: a well-tuned ItemKNN and MF comparison on the paper's dataset, with the paper's reported neural result accepted at face value (without re-training the neural model). This is often sufficient to surface the Dacrema failure. If you want a stronger test, re-train the neural model from the paper's reference implementation; budget the extra time.
- **Pick papers with published code.** Most of the papers Dacrema analysed have GitHub repos; the newer papers increasingly do too. Avoid papers without code — reproducing from text alone is a different-shaped exercise.
- **Use RecBole's batch benchmark.** RecBole's `python run_recbole.py --model=... --dataset=...` with a config file that specifies the hyperparameter grid will do most of the matched-baseline work. Verify the splits and metrics in the config match the paper's.
- **Don't moral-grandstand in the report.** A paper failing Dacrema isn't a character flaw of its authors — it reflects the field's standards at the time of publication. Write the report in neutral terms: "under matched-baseline tuning in RecBole, ItemKNN with k=50 reaches HR@10 = 0.167 vs. the paper's reported 0.159, which inverts the paper's claim." The verdict is the verdict; the tone is professional.
- **Expect the "survives" paper to survive.** Mult-VAE on MovieLens-20M, LightGCN on Gowalla with proper tuning — these are post-Dacrema results and should replicate. If yours doesn't, check your ItemKNN tuning (common error: not tuning shrinkage; it matters).
- **Expect the "fails" paper to fail.** If your chosen "fails" candidate actually replicates, that's an interesting finding — either the paper is better than its reputation or your ItemKNN is undertuned. Do another sweep before concluding.

## Acceptance criteria

- Two papers picked, cited, and summarised.
- For each paper, all six Dacrema checklist items addressed with raw numbers.
- At least ItemKNN, SVD (or BPR), and popularity baselines run on the paper's dataset with a matched hyperparameter sweep of ≥ 20 configs per baseline.
- At least one second dataset used as a multi-benchmark check.
- CIs attached to all reported numbers.
- A verdict (replicated / partially / failed) for each paper with specific reasoning.
- A top-level `summary.md` naming the two papers and the two verdicts.

## Stretch goals

- Run the "failed" paper's re-implementation (from its released code), not just the paper's reported numbers. Confirm the re-trained neural model matches the paper's number before pitting it against baselines. If the re-trained number is lower than the paper's, note the delta — it may indicate code-vs-paper divergence.
- Pick a *third* paper from the newer post-2022 literature (post-Dacrema awareness) and run the check. The hypothesis: newer papers survive at a higher rate because authors are aware of the methodology risk.
- Build a "Dacrema check runner" as a reusable CLI: `dacrema-check --paper=<slug> --baselines=ItemKNN,SVD,BPR --sweep-budget=30 --datasets=MovieLens1M,Pinterest`. Encapsulate the discipline so your team can run it on every incoming external claim.
- If your organisation has internal "we read a paper and want to try it" proposals, apply the Dacrema check to one of those before implementation — that's the direct production application of this exercise.
- Compare Dacrema (methodology-focused) with Krichene-Rendle (eval-protocol-focused). For papers that fail both, which is the stronger diagnosis? For papers that fail one and not the other, what does that tell you?
