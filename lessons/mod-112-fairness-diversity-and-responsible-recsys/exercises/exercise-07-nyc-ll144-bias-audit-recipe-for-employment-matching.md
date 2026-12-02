# exercise-07: NYC LL 144 Bias-Audit Recipe for Employment Matching

**Estimated effort:** 2.5 hours

## Objective

Build the engineering pipeline that produces an NYC Local Law 144 (2021) bias-audit report for an employment-matching recommender. The deliverable is a runnable `audit.py` pipeline that computes impact ratios across race/ethnicity and sex groups (and their intersection), produces a dated PDF or Markdown audit report, and documents the BISG imputation methodology when self-reports are incomplete. The pipeline must be re-runnable annually.

This exercise composes chapter 03 (group-fairness measurement) with chapter 09 (LL 144 specifics). It is the audit artefact itself.

## Prerequisites

- Chapters 03 and 09 of this module.
- NYC DCWP's [Local Law 144 Rules](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page) and the [LL 144 Final Rule text](https://rules.cityofnewyork.us/wp-content/uploads/2023/04/DCWP-NOA-for-Use-of-Automated-Employment-Decisionmaking-Tools-2.pdf). Read these directly.
- Python 3.10+, `numpy`, `pandas`, `matplotlib`, `scipy`, `jinja2` (for the report template).
- For the BISG imputation: either a BISG library (e.g., `surgeo`) or a public US Census race/ethnicity-by-surname table.

## Problem statement

An employment-matching recommender has produced selections (top-K candidate selections per job, or top-K job selections per candidate) over the past 12 months. Compute:

1. Selection rates per group (race/ethnicity: Hispanic, White, Black, Asian/Pacific Islander, Native American, Two-or-more; sex: male / female; intersection).
2. Impact ratios for each group relative to the highest-selection-rate group.
3. Flag ratios below 0.80 (the four-fifths rule triggers additional scrutiny).
4. Produce a structured audit report that would be publishable per the law's § 5-304.

The exercise builds the pipeline on a synthetic dataset (so no real candidate data is required); a stretch goal validates on a public dataset.

## Requirements

### Part A — synthetic dataset generation

Under `exercises/exercise-07/your-work/generate_synthetic.py`:

1. Generate a candidate population of 50,000 candidates with:
   - A self-reported race / ethnicity (sampled from realistic distributions with some fraction `self_report_rate` reporting).
   - A self-reported sex (same rate).
   - A synthetic last-name sampled from the US Census surnames list (so BISG is testable).
   - Zip code (5-digit) sampled from a realistic distribution.
   - Candidate features (synthetic).
2. Generate 5,000 job positions.
3. Simulate the recommender's selection decisions: for each job, select the top-100 candidates by a scoring function. The scoring function should have a controllable *bias knob* that adjusts how much the model favours one group — set the bias moderate enough that some impact ratios are below 0.80 and some are above.
4. Save the dataset as `synthetic_candidates.parquet`, `synthetic_jobs.parquet`, `synthetic_selections.parquet`.

### Part B — BISG imputation

Under `exercises/exercise-07/your-work/bisg.py`:

Implement Bayesian Improved Surname Geocoding (Elliott, Fremont, Morrison, Pantoja 2008; also used by the CFPB for fair-lending analysis):

```python
def bisg_impute(surname, zipcode, census_surname_table, census_zip_race_table):
    """
    Returns a probability distribution over race/ethnicity categories
    given the candidate's surname and zip code.

    Bayes rule: P(race | surname, zip) ∝ P(surname | race) * P(race | zip)
    """
    ...
```

Document your choice of census tables (vintage, year) and cite the source.

### Part C — impact-ratio calculation

Under `exercises/exercise-07/your-work/audit.py`:

```python
def selection_rate(df, group_mask):
    """
    df: selections dataframe [candidate_id, job_id, selected (bool)]
    group_mask: Series[bool] over candidate_id

    returns: n_selected_in_group / n_in_group
    """
    ...


def impact_ratios(df, group_labels):
    """
    df: per-candidate dataframe with a 'selected' column and group labels.
    group_labels: dict group_name -> Series[bool]
    returns: dict group_name -> impact_ratio (vs highest-rate group)
    """
    ...
```

Per LL 144, compute:

- Impact ratio by race/ethnicity.
- Impact ratio by sex.
- Impact ratio by race × sex intersection.

Also report sample sizes per group. LL 144 requires that each group used in the calculation has a sufficient sample size; the pipeline should flag groups with fewer than a user-configurable threshold (the law doesn't fix a number but 2% of the audit population or 100 candidates is a common operational threshold).

### Part D — missing-attribute handling

When `self_report_rate < 1.0`, some candidates have no self-reported race or sex. For these:

1. Impute race/ethnicity using BISG (Part B).
2. Impute sex using the first-name-based sex-imputation approach (there are published tables; the law is less specific here but BIFSG — Bayesian Improved First-Name and Surname Geocoding — is a published option).
3. Produce **two versions** of the impact-ratio report: one with self-reports only (the "primary" audit if self-report rate is high) and one with imputed values (the "imputation" audit if the law triggers it).

Document the methodology and which version is the authoritative one for the final report.

### Part E — report generation

Under `exercises/exercise-07/your-work/report_template.md.j2` and `generate_report.py`:

Produce a Markdown report with:

1. Header: date of audit, name of audit, dates of data covered.
2. **Statement of independence** (template; filled in during an actual audit).
3. Methodology section:
   - Data source and vintage.
   - Group definitions and category list.
   - Sample sizes per group.
   - Imputation methodology (BISG vintage and parameters).
4. Results section:
   - Selection rate per group (table).
   - Impact ratio per group pair (table).
   - Flagged ratios below 0.80.
5. Intersectional results (sex × race).
6. Appendix: pseudocode or module path to the audit pipeline.

The report must be re-runnable: `python generate_report.py --input synthetic_selections.parquet --output report-2026-12-02.md` produces a dated artefact.

### Part F — write-up

Short `exercises/exercise-07/your-work/engineering-notes.md`:

1. **Pipeline operational concerns**: what happens when the audit pipeline is re-run next year with new data? What inputs need to change? What might break?
2. **Audit-attribute firewall**: document that the audit pipeline reads from a dedicated audit database that is not the recommender's feature store (chapter 03's firewall rule). How is this enforced?
3. **Known limitations**: BISG is imperfect; what does the audit miss? Are intersections with sufficient sample size? What is the audit's blind spot?

## Starter guidance

- **Read LL 144 text first.** The rules are ~30 pages; the article defining AEDT is a paragraph; the audit calculation is a page. Hand-read it before writing code.
- **BISG sign-off**: The vintage of the census table you use matters; it should be the most recent available (2020 census tables are a reasonable choice). Document the source URL and the download date.
- **Sample-size thresholds**: for very small groups (e.g., Native American candidates in a tech-recruiting pool), the impact ratio has wide confidence intervals. The law does not require reporting ratios below a sample-size threshold, but the engineer *should* report confidence intervals or document the suppression.
- **Treat this as a professional artefact.** The report is the kind of thing a real employer would publish. Errors in a published audit are a serious professional issue; make the report crisp, dated, cited.

## Acceptance criteria

- All code modules under `your-work/` run end-to-end.
- Synthetic dataset generates with a controllable bias knob.
- BISG imputation produces reasonable distributions on sample surnames (spot-check 5 – 10 surnames; the imputed distributions should be interpretable).
- Impact-ratio table generated for race, sex, and intersection.
- Report generated from template, dated, and the audit result clearly reports which ratios are below 0.80.
- `engineering-notes.md` present with the three required sections.

## Stretch goals

- Validate the pipeline on a **public dataset**: UCI Adult (income prediction with race/sex attributes) is a common AI fairness benchmark that can be re-shaped into an audit scenario. Compare your pipeline's impact ratios to published Adult-dataset fairness-audit results.
- Add **bootstrap 95% CIs** to each impact ratio. Report flagged ratios with the CI; flag separately when the CI straddles 0.80.
- Compute the audit under the **BIFSG** (Bayesian Improved First-Name and Surname Geocoding) refinement for sex × race × first name imputation; compare to pure BISG.
- Add **year-over-year comparison plumbing**: given this year's audit and last year's audit, produce a diff report that flags groups whose ratio has shifted by > 0.1 year-over-year.
- Produce a **candidate-notice template** (the 10-business-day notice required by LL 144's § 5-303). Short text, but legally-important wording. Composes with counsel's review.
