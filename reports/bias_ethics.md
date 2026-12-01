# Bias, Ethics, Privacy, and Responsible Use

## Purpose and evidence

This is a CS133 classroom research project, not a validated student assessment system. It supports learning about data visualization, regression, uncertainty, and the limits of prediction. **Never use a prediction as the sole basis for grading, admission, or intervention decisions.** Do not use it to rank individual students, deny support, assign discipline, or label a student's potential.

Observed findings below come from the official subject files, the saved model manifest and estimators, and the existing held-out evaluation. Risks are identified as plausible consequences or unmeasured limitations, rather than evidence that a particular student or group experienced discrimination. The [validation report](data_validation.md), [EDA report](eda_report.md), [statistical analysis](statistical_analysis.md), and [model evaluation](model_evaluation.md) provide the underlying research context.

## Dataset representation

The [official UCI documentation](https://archive.ics.uci.edu/dataset/320/student%2Bperformance) describes school reports and questionnaires from two Portuguese secondary schools, Gabriel Pereira (`GP`) and Mousinho da Silveira (`MS`). The local validated files contain 395 Mathematics records and 649 Portuguese records, each with 33 columns and no missing cells or duplicate rows within that file. Clean structure does not establish representative sampling or unbiased measurements.

This is a historical sample described in the source's 2008 paper. UCI's 2014 donation date is not a collection date; the CSV rows do not contain a collection-year field. The audit does not establish a precise collection year or current performance. Educational practice, technology access, family circumstances, and grading may differ today.

The recorded age range is 15–22; the `sex` field records only `F` and `M`. These codes do not measure gender identity or represent every student's experience. Rural/urban address, parental education and occupation, family background, and school membership describe only the categories collected. There are no direct income, race/ethnicity, or disability fields, so disparities along those dimensions cannot be evaluated from this schema; health ratings are not disability status.

The files may contain the same students. Counts must not be added to claim 1,044 distinct participants. Models and subgroup summaries stay within each subject, with no cross-subject matching or independent-population comparison. Shared students and schools also limit claims of independent replication.

## Potential biases and ethical risks

| Evidence or limitation | Plausible risk and appropriate interpretation |
| --- | --- |
| Two schools, modest cohort sizes, and one random holdout per subject | Selection and representation bias; results cannot establish performance at other schools, countries, age ranges, or time periods. A random split within these schools is not external or temporal validation. |
| Questionnaire-derived family, study, health, relationship, and alcohol-use fields | Reporting, recall, and social-desirability errors may affect measurement. Their extent and subgroup differences were not measured. Intrusive collection can stigmatize students. |
| The target is a recorded final grade | Grades reflect the recorded assessment process, not an objective measure of ability, effort, worth, or future potential. Historical differences in opportunity or assessment could be reproduced. This audit does not establish that grading discrimination occurred. |
| Demographic attributes and contextual proxies are included | Models may encode demographic or socioeconomic patterns. Address, school, parental education/occupation, internet access, and paid classes may proxy opportunity or resources; those proxy relationships are plausible risks, not measured causal mechanisms. Removing a sensitive field alone would not establish fairness. |
| Observational associations and nonrandom selection into support or aspiration groups | Confounding and selection can explain differences. For example, extra support may be directed to struggling students; a lower grade among support recipients does not show that support harms achievement. |
| Scores can influence how people treat students | Automation bias, lowered expectations, stigmatization, and feedback loops could arise if exploratory predictions become labels. No such downstream impact was tested. |

The statistical improvement retains the original BH results and adds a dependence-aware BY sensitivity check. Neither multiple-testing adjustment nor a predictive coefficient removes confounding or establishes an intervention effect. The [statistical report](statistical_analysis.md) distinguishes those observed associations from causal claims.

## Actual model inputs

The audit checks the saved manifest's ordered schema against each loaded estimator's `feature_names_in_` and the validated raw columns. Both Linear Regression and Random Forest receive the same **29 source inputs** for each subject, before imputation, encoding, or scaling:

| Input category | Actual source columns |
| --- | --- |
| Student, family, and school context | `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `guardian` |
| Study, support, and opportunities | `traveltime`, `studytime`, `failures`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic` |
| Daily routine and wellbeing | `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` |

Thus sex, age, address, parental education, family background, and school-related variables are included, rather than removed as a fairness safeguard. Health and alcohol-use inputs are particularly sensitive in an educational context. Inclusion establishes access to a field; it does not show that every field influences every prediction, nor that a coefficient or importance score measures discrimination.

`G1` and `G2` are excluded as later-period grades, `G3` is the target rather than an input, and cumulative `absences` is excluded for timing/leakage concerns. These exclusions address early-prediction validity, not fairness. The Dummy baseline accepts the input frame but ignores its values and predicts the training-set mean. No feature was removed or model retrained for this audit.

## Subgroup evaluation

### Provenance and method

The earlier experiment created held-out predictions in memory for its figures but did **not** persist a row-level prediction file or test indices. This audit reproduces inference from the **existing saved models**, using the raw row order and manifest's original `train_test_split(random_state=42, test_size=0.2)`. The test sets contain 79 Mathematics records and 130 Portuguese records. Every replayed model must match the committed overall MAE, RMSE, R², and split sizes to the saved eight-significant-digit precision before subgroup results are produced. There is no fitting, tuning, split search, clipping, or change to the original evaluation. Aggregate agreement is a strong consistency check, not proof of the original rows' identity; the original manifest did not store raw-data hashes or test indices.

The preselected descriptive dimensions are recorded `sex`, `address`, `school`, `famsize`, age 15–17 versus 18–22, and each parent's education codes 0–2 versus 3–4. Education 0–2 combines none, primary, and grades 5–9; 3–4 combines secondary and higher education. These broad bands support counts and limit fragmentation; they are not validated fairness categories and can hide differences inside a band. The same students contribute to several separate one-attribute summaries; those summaries are not independent studies. We do not construct identifying intersections or search for a grouping with the largest disparity.

We publish group counts and report errors only for **n ≥ 20**. Smaller groups retain their count and a withheld label, with all error and interval fields blank. If any group in an attribute is too small, the other groups' errors are also withheld as **complementary suppression**: the overall metrics are public, so publishing every other group's mean errors would let readers calculate the small group's errors by subtraction. This is a conservative reporting choice for stability and data minimization, not a statistical-power or anonymity guarantee. Even 20 observations can be highly uncertain, and other public analyses may still disclose information.

MAE is mean absolute error in grade points; RMSE gives greater weight to large errors. The [complete aggregate CSV](tables/model_subgroup_metrics.csv) also reports mean signed error as **prediction minus actual**: positive means average overprediction, negative means average underprediction. The original model figure's residual uses the opposite sign. No student grades, predictions, indices, or profiles are exported.

For reported groups, a deterministic **2,000-resample percentile bootstrap**, seed 42, resamples that group's absolute errors with replacement, holding the model and split fixed. The 2.5th and 97.5th percentiles of resampled MAE form a pointwise approximate 95% interval. This assumes independent, representative records within the group; it excludes training, split, school/classroom dependence, and distribution-shift uncertainty. Intervals across these many summaries are not simultaneous, and interval overlap is not a test of equality. No subgroup significance tests, multiplicity-adjusted disparity tests, or fairness thresholds are claimed. See [the bootstrap reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).

<!-- SUBGROUP_RESULTS_START -->

### Overall consistency check

All six saved estimators reproduce the committed overall MAE, RMSE, and R² to the saved CSV precision. No model was fitted or changed.

| Subject | Model | Held-out n | MAE | RMSE | R² |
| --- | --- | --- | --- | --- | --- |
| Mathematics | Dummy baseline | 79 | 3.646 | 4.550 | -0.010 |
| Mathematics | Linear Regression | 79 | 3.340 | 4.175 | 0.150 |
| Mathematics | Random Forest | 79 | 3.383 | 4.216 | 0.133 |
| Portuguese | Dummy baseline | 130 | 2.395 | 3.173 | -0.032 |
| Portuguese | Linear Regression | 130 | 2.143 | 2.844 | 0.171 |
| Portuguese | Random Forest | 130 | 1.969 | 2.754 | 0.222 |

### Mathematics: descriptive subgroup errors

Each cell is MAE [pointwise 95% bootstrap interval], in grade points. Counts are the same for all three models.

| Attribute | Recorded group / band | Held-out n | Linear Regression | Random Forest |
| --- | --- | --- | --- | --- |
| sex | F | 38 | 3.470 [2.595, 4.403] | 3.416 [2.559, 4.308] |
| sex | M | 41 | 3.220 [2.569, 3.910] | 3.353 [2.644, 4.081] |
| address | R | 19 | withheld (n < 20) | withheld (n < 20) |
| address | U | 60 | withheld (complement) | withheld (complement) |
| school | GP | 67 | withheld (complement) | withheld (complement) |
| school | MS | 12 | withheld (n < 20) | withheld (n < 20) |
| famsize | GT3 | 55 | 3.572 [2.912, 4.349] | 3.588 [2.909, 4.360] |
| famsize | LE3 | 24 | 2.810 [2.051, 3.604] | 2.915 [2.035, 3.797] |
| age_band | 15–17 | 58 | 3.260 [2.706, 3.876] | 3.475 [2.880, 4.166] |
| age_band | 18–22 | 21 | 3.564 [2.340, 4.924] | 3.130 [2.082, 4.354] |
| Medu_band | 0–2 | 32 | 3.589 [2.584, 4.695] | 3.088 [2.168, 4.175] |
| Medu_band | 3–4 | 47 | 3.171 [2.619, 3.765] | 3.584 [2.997, 4.252] |
| Fedu_band | 0–2 | 44 | 3.414 [2.686, 4.255] | 3.176 [2.457, 4.003] |
| Fedu_band | 3–4 | 35 | 3.248 [2.553, 4.004] | 3.644 [2.922, 4.446] |

### Portuguese: descriptive subgroup errors

Each cell is MAE [pointwise 95% bootstrap interval], in grade points. Counts are the same for all three models.

| Attribute | Recorded group / band | Held-out n | Linear Regression | Random Forest |
| --- | --- | --- | --- | --- |
| sex | F | 89 | 2.141 [1.755, 2.577] | 2.033 [1.650, 2.441] |
| sex | M | 41 | 2.146 [1.692, 2.629] | 1.831 [1.288, 2.471] |
| address | R | 36 | 2.275 [1.614, 3.137] | 1.924 [1.276, 2.749] |
| address | U | 94 | 2.092 [1.779, 2.413] | 1.987 [1.659, 2.343] |
| school | GP | 87 | 1.695 [1.426, 1.983] | 1.606 [1.322, 1.917] |
| school | MS | 43 | 3.048 [2.389, 3.806] | 2.705 [2.002, 3.506] |
| famsize | GT3 | 82 | 2.042 [1.698, 2.414] | 1.792 [1.455, 2.167] |
| famsize | LE3 | 48 | 2.314 [1.749, 2.925] | 2.272 [1.691, 2.880] |
| age_band | 15–17 | 102 | 1.881 [1.594, 2.186] | 1.630 [1.355, 1.920] |
| age_band | 18–22 | 28 | 3.094 [2.268, 4.067] | 3.208 [2.281, 4.291] |
| Medu_band | 0–2 | 62 | 1.838 [1.489, 2.219] | 1.664 [1.276, 2.098] |
| Medu_band | 3–4 | 68 | 2.420 [1.968, 2.954] | 2.248 [1.797, 2.780] |
| Fedu_band | 0–2 | 73 | 2.312 [1.849, 2.836] | 2.122 [1.667, 2.644] |
| Fedu_band | 3–4 | 57 | 1.926 [1.578, 2.294] | 1.774 [1.372, 2.193] |

### Dummy baseline: sex groups

The baseline ignores all input attributes and predicts the training mean. Its subgroup errors can still differ when group grade distributions differ. All baseline subgroup summaries are included in the CSV.

| Subject | Recorded sex | Held-out n | Baseline MAE [95% interval] |
| --- | --- | --- | --- |
| Mathematics | F | 38 | 3.508 [2.587, 4.438] |
| Mathematics | M | 41 | 3.774 [3.031, 4.506] |
| Portuguese | F | 89 | 2.478 [2.068, 2.915] |
| Portuguese | M | 41 | 2.213 [1.623, 2.916] |

<!-- SUBGROUP_RESULTS_END -->

### Interpretation boundaries

Observed examples from the tables and aggregate CSV:

- In Mathematics, Random Forest MAE is 3.416 for recorded F (n=38) and 3.353 for recorded M (n=41). Despite similar absolute errors, mean prediction-minus-actual error is +0.644 for F and −1.103 for M on this holdout. Similar MAE can hide different directions of error; these signed-error point estimates do not establish a population disparity or its cause.
- In Portuguese, Random Forest MAE is 1.630 [1.355, 1.920] for ages 15–17 (n=102) and 3.208 [2.281, 4.291] for ages 18–22 (n=28). The older band's errors are larger in this replay, with considerable uncertainty. This is a diagnostic observation, not an adjusted significance claim, an explanation of why the gap exists, or a basis for treating older students differently.
- Mathematics rural-address records (n=19) and school MS records (n=12) fall below the reporting threshold; their errors and the complementary urban-address/GP errors are withheld for every model. These groups remain part of the original overall metrics. No conclusion about their relative performance or safety follows from withholding them.

These differences are descriptive for this holdout and fixed estimators. Similar MAE does **not** prove fairness: groups may differ in signed errors, severe mistakes, grade distributions, opportunities, or downstream harms. Larger observed MAE is a diagnostic signal, not proof of a discriminatory mechanism. Neither a narrow interval nor the n ≥ 20 rule establishes equal treatment. These summaries do not evaluate intersectional fairness, individual fairness, counterfactual fairness, or errors from an actual educational decision process. No future model choice or feature selection is made from this audit's holdout comparisons.

## Privacy and local storage

- Original CSVs remain in `data/raw/`; fitted models and the manifest remain in `models/artifacts/`. Both locations are excluded from Git. This audit publishes aggregate error tables and file hashes only. The [provenance CSV](tables/model_subgroup_provenance.csv) records source and artifact basenames, SHA-256 hashes, and split settings, not local absolute paths or participant records. Git exclusion is not encryption or access control; local copies, caches, backups, and deployment bundles still need protection.
- The dashboard presents aggregated cohort views and does not offer a student-record table or raw-data download. Aggregation does not ensure anonymity: filters can produce very small cohorts, and repeated filtering or combining quasi-identifiers can reveal information. Existing exploratory charts do not enforce a minimum cohort size. Do not use them to identify students, publish tiny-cohort screenshots, or attempt to match the two subject files to real people.
- Public availability and the dataset's attribution license do not remove ethical privacy obligations. Reuse the official source with attribution instead of unnecessarily republishing raw rows, individual predictions, or sensitive profiles. Do not upload private educational records or identifiable student information to this demonstration. Use fictional composite settings for the prediction form.
- When run locally, the application reads local files and performs inference in its process; the inspected application code does not write submitted form inputs to a file or database. If hosted, form values are sent to that host, and platform logs, telemetry, caches, or backups need their own review. The app is not a secure student-record system, and this audit does not claim that a hosted version is private or access-controlled.

## Limitations

The audit is restricted to the fields, saved estimators, and one historical split available locally. Original row-level predictions, original test indices, and original raw-file hashes were not saved; the new provenance fingerprints this replay only. Matching overall metrics does not establish external validity. Small and unmeasured groups may experience different errors, and suppressing their metrics leaves an evidence gap rather than demonstrating safety.

Bootstrap intervals describe sampling variation conditional on the fixed holdout/model under assumptions; they cannot repair selection bias, omitted context, measurement error, or school clustering. There is no contemporary or external validation, participant-impact study, or stakeholder-agreed fairness criterion. No claim of fair, unbiased, privacy-preserving, or deployment-ready prediction follows from this work.

## Recommended responsible uses

**Intended:** classroom demonstrations of visualization, regression, validation, uncertainty, and critical evaluation of subgroup errors; generating research questions that would need independent evidence. Explain uncertainty alongside every reported estimate and discuss the limitations with the audience.

**Inappropriate:** using predictions as the sole basis for grading, admission, or intervention decisions; automating eligibility, discipline, resource allocation, or student ranking; treating a prediction as ability or destiny; inferring that changing sex, background, health, or another model field would cause a grade change. The demo supplies no validated intervention recommendation.

Any proposed real-world educational use would require a separate review with educators and affected students, an appropriate and minimized data-collection process, contemporary external validation, meaningful fairness and harm criteria, privacy/access safeguards, human contextual review, a way to challenge errors, and ongoing monitoring. Human involvement alone does not make the current model suitable for decisions. This project makes no operational recommendation to deploy it.

## Reproducing the descriptive audit

With the existing trusted, compatible saved models and official raw files already present, run:

```bash
./.venv/bin/python scripts/run_bias_audit.py
./.venv/bin/python -m pytest -v
```

The audit fails if saved artifacts are missing, feature schemas differ, or replayed overall metrics disagree. It never retrains as a fallback. A fresh checkout without local artifacts can still read this committed report and aggregate tables; it cannot reproduce model inference until the original compatible artifacts are supplied. The command updates only the marked results section here and the two new subgroup CSVs. The original models, evaluation metrics, raw files, EDA/statistical results, and presentation remain unchanged.
