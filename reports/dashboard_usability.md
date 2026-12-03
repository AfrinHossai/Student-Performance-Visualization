# Dashboard Usability and Classroom Demonstration Guide

## Interface and navigation

The dashboard uses a warm cream background, pale rounded cards, restrained green/yellow/orange accents, and dark text. The **Navigate** radio sits horizontally above the page header with four destinations: **Overview**, **Exploratory Analysis**, **Model Comparison**, and **Prediction Demo**. It uses Streamlit's native keyboard-accessible radio control; choices wrap when space is limited. There is no sidebar navigation or sidebar availability checklist.

Subject selectors are page-specific and remember their last selection during the session. Applied EDA cohorts are stored separately for each subject. Grade-period selections, metric/model comparison choices, the prediction model, and submitted hypothetical profiles survive navigation. Submit form changes before leaving a page: unsubmitted browser drafts are not a saved cohort or profile. Reloading into a new session resets session state.

The layout uses responsive columns and charts, with reduced padding below 640 pixels. Plotly labels, hover details, counts, and marker shapes supplement color. Native navigation has an explicit label and a visible focus outline. These implementation choices have automated checks; rendered browser appearance, keyboard focus, screen readers, and projector/narrow-window behavior still require a visual rehearsal.

## Overview

- **Subject record cards:** show actually loaded Mathematics and Portuguese records separately. With the validated official files, these are 395 and 649. Expected archive counts are explicitly labeled in captions. If complete validation fails, cards say **Unavailable**, and charts are withheld; expected counts never stand in for loaded records. The files can overlap in students, so counts must not be added to estimate unique students.
- **Overview subject:** changes the full-subject G3 cards, distribution, four attribute donuts, and saved course-comparison section. It does not apply EDA cohort filters.
- **Grade cards:** show mean, median, and sample standard deviation (n−1 denominator) for final grade G3. Grades use a 0–20 scale; SD is in grade points.
- **Final-grade distribution:** shows within-period percentages with actual counts in hover details. The Overview plots G3 only; EDA offers G1/G2/G3.
- **Four attribute donuts:** recorded sex (F/M), school (GP/MS), extra school support (yes/no), and past failures grouped as zero versus one or more. Each shows category labels, counts, percentages, a total, and hover details. Text captions repeat counts/percentages for readability. Recorded sex is the source field, not a measurement of gender identity. These distributions are descriptive and do not explain grade differences.
- **Course comparisons:** a collapsed section displays the existing subject-specific Welch results for previous failures and extra school support. Group n, mean, median, sample SD, mean difference, t, df, and actual p-values come from the original saved table. Display rounding does not alter saved precision. Results refer to the full research subject, regardless of EDA filters. H0/H1, nominal unadjusted α=0.05, multiple-comparison risk across four tests, clustering assumptions, and observational limitations accompany the results. Earlier rank analyses remain supplementary in the research reports.
- **Research boundaries and responsible use:** remain visible, including privacy, fairness, generalization, and timing limits. Use fictional profiles; do not use an estimate as the sole basis for grading, admission, or intervention. Download the existing bias/ethics report if useful.
- **Technical notes and setup:** discreetly explain validation and saved artifacts and provide recovery commands when needed. No success checklist is repeated here.

## Exploratory Analysis

| Control | Behavior |
| --- | --- |
| Subject | Select Mathematics or Portuguese. The source count, available categories, and absence range follow that subject. Returning restores its applied cohort. |
| Filters expander | Contains School, Sex, weekly Study time category, Past failures category, Mother's/Father's education categories, and an inclusive cumulative-absences range. |
| Apply filters | Commits all selections together. Charts use their intersection. Empty category selections deliberately match no records. A confirmation toast appears. |
| Reset filters | Restores all categories and the full absence range for the current subject; leaves the other subject's cohort intact. |
| Records in view | Shows applied-cohort n and the validated source count. Mean/median/sample-SD cards describe this same cohort. |
| Grade periods | Choose G1, G2, and/or G3. Each trace uses its own within-period counts/percentages. An empty selection gives recovery guidance. |
| Five association tabs | Weekly study time, School absences, Past class failures, Mother's education, Father's education. Each chart uses the same applied cohort. |

Association bars show **mean G3**, whiskers show **± one sample SD**, and dark diamond markers show **median G3**. Counts appear on category labels and in hover details; hover also reports mean, median, and SD. SD describes spread, not a confidence interval. A single-record group has no defined sample SD and no SD whisker. The grading scale is 0–20; mean ± SD whiskers are descriptive summaries and can extend beyond that scale.

Ordered categories follow recorded numeric order. Weekly study time and parental education have explanatory category labels. Absence bands remain 0, 1, 2–3, 4–5, 6–10, and 11+. Absences are descriptive here and remain excluded from prediction. The original median/IQR helper values and research tables are preserved; the dashboard's new emphasis uses course-aligned means, medians, and sample SDs.

An empty cohort shows zero with instructions to broaden or reset filters, without substitute charts. Cohorts below 20 receive a prominent instability/disclosure warning. Groups below five retain a sparse-group caution. These are caution thresholds, not power guarantees or privacy protection; small groups are not suppressed. Avoid sharing tiny-cohort screenshots or inferring individual records. No row-level table or raw-data download is offered.

Plotly supplies aggregate hover details and version-dependent zoom, pan, reset, and legend controls. Browser toolbar/keyboard behavior has not been visually verified.

### Without validated raw files

The page clearly labels a **committed snapshot** mode, with no cohort filters. The subject and grade-period selectors control the committed grade-distribution table. The saved course Welch comparisons follow the selected subject and remain explicitly full-subject results. No rank-test table is presented as the primary course analysis. All supplementary files and eleven static research figures remain in `reports/` unchanged. Missing/malformed assets give recovery guidance, without invented observations. Restore the official raw files with `python scripts/download_data.py` to enable filtering.

## Model Comparison

The subject selector uses original saved holdout rows for Dummy baseline, Linear Regression, and Random Forest. **Metric to chart** offers MAE/RMSE (lower is better) and R² (higher is better). **Models to compare** selects any subset; clearing it displays instructions to choose a model. Choices affect the chart only. EDA cohorts never recompute evaluations.

Bars include numerical values, with train/held-out n in hover details. Negative R² remains visible. **All saved evaluation scores** contains the complete table, including MAE difference versus Dummy; a negative difference means lower error. The summary above the controls always describes MAE across the saved fitted models, independently of the chart's selected metric/models.

- **MAE:** average absolute error in grade points, on the same units as G3.
- **RMSE:** square root of mean squared error in grade points; larger misses receive extra weight.
- **R²:** explained variation relative to the held-out target mean; unitless and potentially negative.

Scores remain from the original 80/20 split with `random_state=42`. Mathematics Linear Regression MAE remains 3.340; Portuguese Random Forest MAE remains 1.969. These are holdout scores, not individual prediction intervals. Subject results are separate and may involve overlapping students. Missing metrics produce a warning and setup instructions, with no substitute chart or invented score.

## Prediction Demo

Choose **Prediction subject** and **Saved model** above the form. Only models with matching saved evaluation rows and available subject artifacts are offered. The initial selection is the available model with the lowest saved subject-specific MAE; this does not guarantee future performance. Missing choices receive recovery guidance. **About this saved model** contains artifact details; no model is fitted when opening or using the app.

The form retains all **29** original inputs in three tabs and two columns:

| Tab | Fields |
| --- | --- |
| Student and family (12) | `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `guardian` |
| Study and school support (11) | `traveltime`, `studytime`, `failures`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic` |
| Daily routine and wellbeing (6) | `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` |

Defaults are per-field subject modes, forming a hypothetical composite rather than selecting a real student. Use fictional settings only. Options come from validated subject records, and labels clarify source codes and units. G1, G2, G3, and absences remain excluded. Their exclusion does not establish the timing of every other field. Category, missing-value, finite/integer/range, exact-schema, and fitted-feature-order validation remain in place.

**Estimate final grade** submits all fields together and runs the existing saved artifact. The result identifies subject/model, displays the unmodified G3 estimate to two decimals, and shows that model's original MAE/RMSE/R². An out-of-range regression output is warned about and never clipped. Held-out metrics describe the model, not uncertainty for this profile. The baseline ignores feature values.

After editing, submit again: a displayed estimate belongs to the last submitted values. Changing subject/model or leaving the page removes the result until another submission. Submitted field values and model choices are retained separately per subject/model during the session. The app writes no submitted profile to a file/database. Missing or incompatible artifacts give actionable recovery guidance, without replacement estimates or automatic fitting.

## Verification on 2026-12-03

The full suite passed **146 tests**. Dashboard checks cover horizontal navigation and absent sidebar status messages, source-based cards/donuts, saved Welch values, subject/cohort restoration, all filters and Apply/Reset, empty/tiny cohorts, grade selections, five association views, model subsets/empty selections, both subjects × three metrics, both subjects × three saved model choices, all 29 inputs, submitted-profile restoration, validation, and unavailable/corrupt dependencies. Software fixtures remain separate from research data.

Additional real-input checks validated the official 395/649 files, generated ten Overview charts and twelve EDA chart specifications, exercised subject switching and Apply/Reset/empty recovery, matched six model/metric chart combinations to the saved CSV, and matched all six submitted hypothetical estimates to direct inference from original saved artifacts. Training and outbound HTTP were blocked during these dashboard checks. Overall mean/median/sample SD matched the saved course table. Inference-only figure verification reproduced all six original model evaluations and checked original EDA tables; its eleven figures matched the originals byte for byte. SHA-256 checks confirmed all 43 protected raw/model/research files remained unchanged. No files inside `presentations/` were modified.

A local server started successfully and its health endpoint returned `ok`. **Visual browser review remains unverified:** browser access was unavailable and native computer-use permission was denied. Automated chart/widget checks and HTTP health do not verify rendered pixels, chart interactions, keyboard focus order, screen-reader operation, or narrow-window/projector layout.

```bash
python -m pytest -q
python scripts/render_static_figures.py --output-dir /tmp/student-dashboard-redesign-figures
python -m streamlit run app/streamlit_app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

The figure command above verifies saved research outputs and writes only its separate temporary destination. The existing suite's model-training tests use temporary synthetic fixtures; original research models are never retrained by dashboard checks.

## Classroom demonstration

1. Follow [README setup](../README.md#setup-and-reproduction), validate the local datasets, and ensure trusted saved artifacts and evaluation tables exist. Start the dashboard and rehearse its appearance on the classroom browser/projector.
2. Use the top navigation. On Overview, explain separate subject counts and possible overlap, switch the Overview subject, inspect G3 and attribute distributions, then open the saved course comparisons. Explain the difference between descriptive spread and evidence about population means.
3. In EDA, select Mathematics, set School = MS, and Apply filters: the official file yields 46 of 395 records. Reset restores 395. Portuguese yields 226 of 649 for MS. Clear School and Apply to demonstrate the empty state; Reset recovers it.
4. Select G1/G2/G3 and visit the five association tabs. Explain mean bars, sample-SD whiskers, median diamonds, group n, uneven groups, and small-cohort cautions. Rehearse hover/zoom/reset controls in the browser.
5. In Model Comparison, switch subject, metric, and model subset. Discuss error units, negative R², the baseline, and why filtering the cohort does not change saved holdout scores.
6. In Prediction Demo, use a fictional composite. For the original reproducible example, retain each subject's defaults except age 17 and study-time code 3 with Linear Regression: estimates remain 10.32/20 for Mathematics and 13.59/20 for Portuguese. Identify the saved model and its metrics, and resubmit after changes.
7. Close with the responsible-use limitations. An estimate is neither a grade decision nor an intervention recommendation; changing an input does not demonstrate a causal effect.
