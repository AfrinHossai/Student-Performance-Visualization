# Dashboard Usability and Classroom Demonstration Guide

## Scope and verification boundary

The dashboard retains its four-page structure and uses the existing official subject files, saved estimators, and committed evaluation tables. This audit changes interaction reliability, labels, small-cohort cautions, and presentation of controls; it does not fit models, alter research methodology, or revise results. Mathematics and Portuguese remain separate because students may overlap.

Inspection covered [the application](../app/streamlit_app.py), [dashboard helpers](../src/student_performance/dashboard_logic.py), tests, README, data preparation/validation, EDA, statistical and model reports, and the existing [responsible-use guidance](bias_ethics.md).

**Verification performed on 2026-12-01:** Streamlit AppTest checks with temporary software fixtures; separate AppTest interactions using the real local official datasets and six existing saved estimators; an actual localhost server startup/health check; inference-only reproduction checks; and file-hash preservation checks. Model fitting and outbound HTTP were blocked during the real-input AppTest checks.

**Browser visual review was not performed.** Browser access was unavailable and native computer-use permission was denied. AppTest verifies application execution, widget states, displayed messages, and chart specifications; it does not verify rendered pixels, actual browser tab clicks, keyboard focus order, chart-toolbar behavior, screen readers, or phone/projector layout. Those checks remain an explicit classroom rehearsal item.

## Navigation and page/control inventory

The sidebar's visible **Navigate** radio has Overview, Exploratory Analysis, Model Comparison, and Prediction Demo. Selecting a page reruns the corresponding view without training. Three text/icon status lines indicate dataset validation, saved metrics, and whether any registered model files exist. File availability alone is not proof that every model is compatible; prediction performs additional checks when submitted.

Subject selectors are page-specific and remember their last selected subject across navigation. A selection on one page does not change another page's subject. Applied EDA filters are stored separately for each subject during the session. Prediction's model selector defaults to the available model with the lowest saved subject-specific MAE; that is a descriptive holdout choice, not a guarantee of best future performance.

### Overview

| Control or information area | Operation and expected response |
| --- | --- |
| Mathematics/Portuguese record cards | Show 395/649 loaded records when both files validate; otherwise explicitly label expected archive counts and unavailable validation. Counts are not unique-student totals. |
| UCI source link | Opens the source documentation when network access is available; following it is optional. |
| Download the bias and ethics report | Downloads the existing Markdown guidance when the report exists. It contains aggregate findings, not raw records. |
| Data and model availability expander | Shows loaded/unavailable states and setup commands. It does not retrieve data or train models automatically. |
| Research boundaries and responsible-use text | Remain visible without an acknowledgement gate or modal. Navigation remains available; no new page was added. |

### Exploratory Analysis with local validated data

| Control | Operation and expected response |
| --- | --- |
| Subject | Select Mathematics or Portuguese; charts, counts, option lists, and full absence range use that file. First use starts with all records. Returning to a subject restores its applied cohort. |
| Filters expander | Opens the cohort form. Submit edits before navigating; unfinished edits are not a saved cohort. |
| School multiselect | GP and/or MS; an empty selection deliberately matches no records. |
| Sex multiselect | Recorded F and/or M codes; an empty selection matches no records. These are the dataset's categories, not a measurement of gender identity. |
| Study time category multiselect | Ordered codes 1–4 displayed with weekly-hour meanings; selects one or more recorded categories. |
| Past failures category multiselect | Recorded codes 0–3; selects one or more categories without recoding them. |
| Mother's/Father's education multiselects | Separate ordered 0–4 selections, displayed from none through higher education. |
| Cumulative absences slider | Inclusive lower/upper count range; full defaults are 0–75 for Mathematics and 0–32 for Portuguese. It filters only exploratory data, not prediction inputs. |
| Apply filters | Commits all six category selections and the absence range together. Record count and charts use their intersection. A confirmation toast appears without interrupting the page. |
| Reset filters | Restores every category and the full absence range for the current subject, then redraws its full cohort. It does not reset grade-period choices, another subject, or model settings. |
| Records in view | Shows the selected count alongside the validated source count; it updates only for the applied cohort. |
| Grade periods multiselect | G1, G2, and/or G3; defaults to G3. Each displayed trace uses its own within-period percentages/counts from the applied cohort. An empty selection explains how to restore a distribution. |
| Five association tabs | Weekly study time, School absences, Past class failures, Mother's education, Father's education. Each contains category medians/IQRs from the same applied cohort, with counts on category labels and in hover details. |

All ordinal categories now follow recorded numeric order rather than first-row appearance. Absences use the existing bands 0, 1, 2–3, 4–5, 6–10, and 11+. Bars are medians and whiskers are Q1–Q3, not confidence intervals or causal effects. Distribution axes retain the grade scale and identify subject/cohort count. No row-level table or raw-data download is added.

An empty cohort shows count zero and recovery instructions, with no charts substituted. A nonempty cohort below 20 gets a prominent instability/disclosure caution; category groups below five retain the existing uncertainty note. These are caution thresholds, not statistical-power guarantees or privacy protection. Small groups are not suppressed, so avoid publishing tiny-cohort screenshots or attempting to infer individual records. The existing ethics report's warning about the absence of enforced minimum cohort sizes still applies.

Plotly supplies chart hover and version-dependent toolbar/legend interactions. Hover exposes aggregate counts and summaries. Where provided, zoom/pan and double-click/reset return the view to its original range; grade legends toggle displayed traces without changing the underlying cohort. Table/toolbar and keyboard behavior need browser rehearsal; they were not visually verified in this audit.

### Exploratory Analysis without usable local raw files

The page explicitly enters a **committed snapshot** mode. The Subject selector and Grade periods in the committed snapshot multiselect affect the plotted committed grade table; the association table also follows the selected subject. Cohort filters are unavailable. The two supporting PNGs include both subject files, which is now stated above them. Snapshot values are not presented as freshly filtered data. Missing or malformed snapshot assets produce setup guidance rather than substitute observations.

### Model Comparison

| Control or output | Operation and expected response |
| --- | --- |
| Subject | Selects the corresponding saved metric rows. EDA cohort filters do not recompute or alter model evaluation. |
| Saved metric table | Lists models, train/held-out n, MAE/RMSE in grade points, unitless R², and MAE difference versus Dummy. Negative MAE difference means lower error. |
| MAE summary | Describes the lowest fitted-model held-out MAE versus the baseline, independently of the chart selector. |
| Metric to chart | MAE or RMSE (lower is better), or R² (higher is better). Updates chart title, axis units, values, and hover labels. Negative R² values remain visible and are not clipped to zero. |
| Metric definitions | Explain each score and its limitations. The data are the existing subject-specific holdouts, not a newly evaluated cohort. |

All three models appear together; this page has no separate model-selection dropdown. Missing metric data gives instructions and no invented score/chart. The original table continues to show Mathematics Linear Regression MAE 3.340 and Portuguese Random Forest MAE 1.969; neither is a prediction interval or a causal result.

### Prediction Demo

| Control | Operation and expected response |
| --- | --- |
| Prediction subject | Determines the validated source schema, observed option values, available model files, and matching saved metric rows. |
| Saved model | Chooses an evaluated Dummy baseline, Linear Regression, or Random Forest artifact available for that subject. The baseline ignores feature values. Missing files are not offered; no available evaluated model produces setup guidance. |
| Three input tabs | Student and family; Study and school support; Daily routine and wellbeing. Each contains labeled, source-constrained selectboxes in two columns. |
| Estimate final grade | Submits all 29 values together, constructs the exact manifest feature order, loads the saved compatible artifact, and calls prediction only. Shows an illustrative G3 estimate to two decimals and matching held-out MAE/RMSE/R². |

The exact source inputs, before model encoding, are:

| Form tab | Source fields |
| --- | --- |
| Student and family (12) | `school`, `sex`, `age`, `address`, `famsize`, `Pstatus`, `Medu`, `Fedu`, `Mjob`, `Fjob`, `reason`, `guardian` |
| Study and school support (11) | `traveltime`, `studytime`, `failures`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic` |
| Daily routine and wellbeing (6) | `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` |

There are 29 field controls plus the two selectors above the form. G1, G2, G3, and absences are never model inputs. Labels now clarify age units, recorded sex, school code, nursery attendance, and school-choice reason; address, household size, cohabitation, travel time, study time, and parental education have explanatory option labels. Other ordinal fields retain recorded codes; consult [data preparation](data_preparation.md) rather than treating them as continuous measurements.

Defaults are per-field modes for the selected subject, forming a hypothetical composite rather than selecting a real student. Inputs can describe a combination rarely or never jointly observed. Use fictional settings only. Known fields receive category, missing-value, finite/integer/range, exact-schema, and fitted-feature-order checks. A damaged or incompatible artifact gives an actionable error without a replacement prediction or automatic fitting.

After editing inputs, submit again: a visible estimate belongs to the last submitted values. Changing subject/model removes the previous result until another submission. Regression outputs are not clipped; if one lies outside 0–20, a warning explains that. Held-out metrics describe the model, not individual uncertainty. Excluding four timing-sensitive fields does not establish that every remaining input was collected before the intended prediction point.

## Defects corrected and accessibility review

- Apply filters raised a Streamlit exception because its toast used an unsupported checkmark icon; the toast now uses plain text.
- There was no reset action, and committed filters/subject choices could be lost after widget cleanup during navigation. Reset and separate session state now give predictable subject-specific behavior.
- Ordinal charts followed file order (for example, failures 0, 3, 2, 1). Display ordering is corrected while category statistics remain unchanged.
- Very small overall cohorts lacked a prominent caution. Counts, tiny-cohort recovery guidance, category n labels, and existing sparse-group notes are now explicit.
- Several form labels were cryptic; R² chart labels and baseline-difference explanations were inconsistent or incomplete. These are clarified without changing metrics.
- Corrupt model files could raise uncaught deserialization exceptions. Common missing/incompatible-file failures now remain inside the app's recovery flow.
- Availability text could imply that both files individually failed when only complete validation was unavailable. The wording now matches what is known. The prediction warning no longer claims that every remaining field's timing is established.

The existing local light theme and sidebar palette are preserved. Sidebar text/background declarations have nominal sRGB contrast ratios of 14.40:1 for main text and 6.39:1 for captions; chart text against white is 16.22:1. These calculations describe configured colors, not rendered accessibility certification. Navigation now has a visible label, and the existing sidebar focus outline remains; chart counts no longer require hover alone. A narrow-screen CSS rule reduces padding below 640 pixels. Browser reflow, focus, clipped text, actual contrast, and assistive-technology operation remain unverified.

## Interaction checks and reproducibility

The complete `python -m pytest -v` suite passed **116 tests**, including 24 new unit/integration cases. Temporary software fixtures check every filter, reset, subject/navigation restoration, unsubmitted edits, grade selection, all five association specifications, both subjects × three metrics, both subjects × three model choices with exactly 29 fields, invalid values, corrupted artifacts, empty/tiny states, and unavailable raw/metrics/manifest/model dependencies. The existing responsible-use test still exercises all four pages with unavailable inputs. AppTest does not simulate browser draft retention or actually click Plotly/factor tabs; it verifies their generated content and state transitions supported by the test interface.

Separate checks used the real official local files and all six original saved estimators, with estimator fitting and outbound HTTP blocked. All three grade periods and five association views generated for both subjects, six metric-chart combinations matched the saved CSV values, and all six submitted hypothetical predictions matched direct inference from the selected saved artifact. Each prediction showed the matching original metric row. A combined filter (MS, F, study codes 2/3, failures 0/1, both parents' education 2/3/4, absences 0–10) yielded **12/395 Mathematics** and **51/649 Portuguese** records, then empty selections and resets recovered correctly. These are interaction checks, not new inferential research findings.

The inference-only command below verified the original EDA tables and all six model evaluations; all eleven exported PNGs matched the existing files byte for byte. It wrote only a separate temporary output directory. Hash checks confirmed that all 41 pre-existing protected raw/model/report/presentation files remained unchanged.

```bash
python -m pytest -v
python scripts/render_static_figures.py --output-dir /tmp/student-dashboard-review
python -m streamlit run app/streamlit_app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

A localhost startup smoke test returned `ok` from Streamlit's health endpoint and the temporary server was stopped. This proves startup/HTTP health, not browser appearance. Missing-input scenarios were simulated in tests rather than removing or editing the actual local research files. No research models were fitted, and no raw rows or submitted profiles were written to a file/database by the app.

## Classroom demonstration workflow

1. Before class, follow [README setup](../README.md#setup-and-reproduction), validate the local datasets, and ensure the trusted saved models/metrics are present. For this audit no models were recreated. Start the localhost app with the command above and rehearse on the actual classroom browser/projector.
2. On **Overview**, explain the two source counts and possible overlap, the four navigation choices, and the responsible-use boundaries. Open Data and model availability; optionally download the existing ethics report.
3. On **Exploratory Analysis**, select Mathematics and open Filters. Keep all defaults except School = MS, then Apply filters; expect 46 of 395 records. Reset filters restores 395. Switch to Portuguese, apply MS, and expect 226 of 649; reset again. Clear School and apply to demonstrate the empty-state message and Reset recovery. Submit before navigating away.
4. Select G1/G2/G3, hover a bar to explain counts/percentages, and visit the five association tabs. Explain medians, IQRs, group n, unequal groups, small-cohort cautions, and why none of these is a causal comparison. Rehearse chart zoom/reset and legend controls in the browser.
5. On **Model Comparison**, select each subject and switch MAE, RMSE, and R². Explain lower/higher directions, negative R², the dummy baseline, and why cohort filters do not change these saved holdout scores.
6. On **Prediction Demo**, explicitly choose a subject/model. Visit all three form tabs, identify the 29 inputs and four exclusions, and use a fictional composite. For a reproducible example, use each subject's defaults except age 17 and study-time code 3. The checked Linear Regression estimates were 10.32/20 for Mathematics and 13.59/20 for Portuguese; these are hypothetical demo outputs, not new performance metrics. Submit again after changes and identify which saved model/subject its MAE/RMSE/R² describe.
7. Close by explaining that a model estimate is neither a grade decision nor an intervention recommendation. Do not enter identifying information, share tiny-cohort views, or interpret changing background inputs as causing a grade change. Keep the committed reports available if local interactive inputs are missing.

Remaining rehearsal gaps are actual browser rendering, keyboard/screen-reader use, narrow-screen/projector behavior, and client-side chart interactions. The existing data, fairness, timing, and generalization limitations still apply. No dashboard rubric score or deployment suitability is guaranteed.
