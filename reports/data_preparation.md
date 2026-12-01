# Data Preparation and Reproducibility

## Scope and preparation flow

This report audits the implemented preparation steps for the CS133 project. It supplements the recorded [validation results](data_validation.md), [EDA](eda_report.md), and [model methodology](model_evaluation.md). Mathematics and Portuguese are always processed separately: the files can describe the same students, and neither concatenation nor cross-subject deduplication is performed.

```text
Official UCI HTTPS archive
  → bounded ZIP/nested-ZIP reading; select the two fixed CSV filenames
  → verify reference SHA-256 identities; preserve existing raw files
  → parse semicolon-separated columns and validate each subject
  ├─ descriptive EDA: original values → aggregate tables, tests, static figures
  ├─ modeling: exclude unavailable predictors → fixed train/test split
  │    → training-only preprocessing and CV → held-out scores + local pipelines
  └─ dashboard: validated local cohorts + saved aggregates/pipelines → views/inference
```

The preparation audit adds integrity checks, a standalone validation command, category/range checks, and an environment snapshot. It changes no research observations, statistical estimates, model fitting method, evaluation scores, figures, ethics findings, or dashboard layout.

## Acquisition and file integrity

The source is the [official UCI Student Performance archive](https://archive.ics.uci.edu/static/public/320/student+performance.zip), attributed to Cortez, P. (2008), [Student Performance](https://doi.org/10.24432/C5TG7T), under CC BY 4.0. The [UCI documentation](https://archive.ics.uci.edu/dataset/320/student+performance) describes school-report/questionnaire data and first-, second-, and final-period grades.

`scripts/download_data.py` uses HTTPS with certificate verification, a 30-second request timeout, and 5 MiB bounds on downloaded/nested archives and each extracted CSV. It accepts the two CSVs either directly or inside `student.zip`, rejects ambiguous duplicate filenames, and writes fixed destination filenames rather than using archive paths. Only the required CSVs are materialized. ZIP CRC checks and the project reference hashes detect corruption/content changes; neither authenticates individual student answers.

| Reference CSV | SHA-256 of original bytes |
| --- | --- |
| `student-mat.csv` | `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80` |
| `student-por.csv` | `a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f` |

These are project reference hashes of the CSVs used in the validated analyses, not publisher-signed checksums. Pinning CSV bytes avoids depending on the outer archive's member order, compression, or timestamps. A reserialized CSV with different line endings fails byte identity even if its parsed values agree; investigate rather than silently accepting it.

The downloader reuses existing matching CSVs without network access or replacement. It refuses to overwrite mismatched existing files. For missing inputs it stages and verifies both downloaded CSVs before exclusively creating missing destination files; existing files remain untouched. Publication of the two filenames is not a filesystem-wide transaction: an I/O failure can leave one verified file present, and a later run can complete the missing file. Use a separate `--data-dir` for investigating a changed upstream release. No checksum bypass is provided by the retrieval/validation commands.

## Validation and invalid-input handling

Run `python scripts/validate_data.py` after retrieval. It reports both file identity and structural/content checks as aggregate JSON, returns exit status 1 for any failure, and writes nothing unless `--output PATH` is supplied. Missing/unreadable files or parsing errors are reported as failures. No student-level records are exported.

`validation.py` checks exact names/order of all 33 columns; 395 Mathematics or 649 Portuguese rows for the official filenames; integer numeric fields; categorical text; missing cells; duplicate rows within a file; duplicate column names; grade ranges; and these reference domains:

| Fields | Accepted reference values |
| --- | --- |
| `school`, `sex`, `address` | GP/MS; F/M; R/U respectively |
| `famsize`, `Pstatus` | LE3/GT3; A/T respectively |
| `Mjob`, `Fjob` | teacher, health, services, at_home, other |
| `reason`, `guardian` | home/reputation/course/other; mother/father/other |
| `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic` | yes/no |
| `age`; `Medu`, `Fedu`; `traveltime`, `studytime` | 15–22; 0–4; 1–4 respectively |
| `failures`; `absences` | Recorded reference codes 0–3; integer counts 0–93 respectively |
| `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health` | Integer codes 1–5 |
| `G1`, `G2`, `G3` | Integer grade points 0–20 |

These domains describe this reference-data workflow, not universal limits on students or future datasets. The UCI prose for `failures` is awkward about its upper code; the validated files actually contain 0, 1, 2, and 3. The project preserves those codes without recoding 3 or inventing observations coded 4. Unknown categories, extra/reordered columns, invalid ranges, or type changes fail validation; values are not stripped, coerced, clipped, or repaired silently.

All research loaders parse with `pd.read_csv(..., sep=";")`; a comma-delimited file fails the expected schema. EDA, modeling, and dashboard loaders call the shared structural/content validator. Byte identity is an additional check in the downloader and standalone CLI, not an implicit guarantee of every in-memory helper. Run validation before analysis; a schema-valid altered file is not thereby the official research snapshot.

## Cleaning performed and unnecessary cleaning

The official files each have 33 columns, with **zero missing cells and zero duplicate rows**; the recorded counts and grade ranges remain those in [data_validation.md](data_validation.md). Preparation consists of correct parsing, validation, subject labeling in memory, selecting analysis columns, and forming descriptive aggregates or model partitions.

**No rows were deleted, deduplicated, joined across subjects, or synthetically added. No raw values were imputed, standardized, recoded, winsorized, or overwritten.** Zero grades remain recorded grades, not missing-value sentinels. Extreme observations are retained: observed absences span 0–75 in Mathematics and 0–32 in Portuguese. A 1.5-IQR flag is a descriptive plotting convention, not proof of a recording error or a reason to remove a row. The static plots show extreme grades and sparse tails; no outlier-removal step precedes evaluation.

Reusable EDA functions can use pairwise complete observations for an individual comparison and explicitly count missing grades, but the official-file loaders reject missing cells. No pairwise deletion was necessary for the official results. Defensive imputers exist inside model pipelines for software robustness; their presence does not mean missing research values were filled.

## Descriptive EDA versus model preprocessing

EDA uses the entire validated subject file to describe that file. It keeps original units/codes, retains all three grade periods and absences, and applies rank-based comparisons to ordered/count variables. Category labels and frequency/median/IQR summaries are display transformations, not changes to source records. Those whole-file EDA summaries are not passed into a learned model preprocessor or used as fitted feature scaling/imputation parameters.

The modeling entry point validates each subject, selects G3 as the target, and removes `G1`, `G2`, `G3`, and `absences` from predictors before an 80/20 shuffled split with `random_state=42`. G1/G2 are earlier-period grades but would be unavailable at the intended early prediction point; cumulative absences also have uncertain timing. Exclusion addresses availability/leakage risk rather than establishing that every remaining questionnaire field was collected before prediction.

| Partition | Mathematics | Portuguese |
| --- | ---: | ---: |
| Training | 316 | 519 |
| Held-out test | 79 | 130 |

The 29 predictors comprise **12 numeric** fields (`age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`) and the **17 categorical** fields listed in the validation report. Numeric/category columns are selected from training-frame dtypes.

| Model | Numeric preparation | Categorical preparation | Fitting boundary |
| --- | --- | --- | --- |
| Dummy baseline | None | None | Training-target mean only |
| Linear Regression | Median imputer, then `StandardScaler` | Most-frequent imputer; one-hot encoder drops the first training category | Entire pipeline fitted on training partition only |
| Random Forest | Median imputer; no scaler | Most-frequent imputer; one-hot encoder retains all training categories | Entire pipeline refitted on each training CV fold, then best pipeline refitted on all training rows |

Both imputers keep empty features. Encoder vocabularies, imputation statistics, scaling means/variances, regression coefficients, trees, and the baseline mean are learned without the held-out test data. Random Forest tuning uses five shuffled training-only folds, eight parameter combinations, 200 trees, and MAE scoring. Held-out data are transformed/predicted with fitted objects and used for reported final metrics and post-fit permutation importance. Permutation importance is descriptive, not a second tuning stage. Fitted pipelines are saved and reused for dashboard inference without refitting.

For valid held-out categories absent from a training fold, `OneHotEncoder(handle_unknown="ignore")` produces an all-zero block for that feature. For Linear Regression this is also the representation of the dropped reference category, so it cannot distinguish the two cases. Raw research files with unrecognized category codes are rejected earlier. Existing models treat numeric ordinal codes as numbers; Linear Regression therefore imposes a spacing/linear-effect assumption. This audit documents that limitation without changing the validated methodology.

## Reproducibility, documentation audit, and limitations

The [README](../README.md#setup-and-reproduction) orders installation, retrieval, validation, EDA, model experiments, optional saved-result verification, tests, and dashboard launch. It describes implemented features instead of future plans, includes separate output directories for review, and distinguishes commands that fit models from inference-only checks. A path-display bug in `run_eda.py` was corrected so a report directory outside the checkout no longer causes a successful run to end with a relative-path exception.

`requirements-reproducible.txt` records runtime/test versions from the verified Python 3.13.7 environment, including NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1, scikit-learn 1.9.1, and Matplotlib 3.11.2. The normal package requirements remain broad; the optional constraints snapshot narrows resolution for reproduction without claiming identical results across interpreters, platforms, BLAS implementations, or future build tools. It contains no local paths, editable-source locations, credentials, raw rows, or model binaries. Local model manifests record split settings, feature order, and key package versions, but do not contain original per-row split IDs; replay assumes unchanged CSV row order. Reference hashes now make that assumption independently checkable.

Training isolation follows the documented [scikit-learn pipeline guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage). Focused tests verify imputation/scaling/category learning on training values, that held-out rows never reach preprocessing fit calls, and that CV fits use subsets of the training partition. Other tests cover checksums, no-overwrite behavior, malformed domains/headers/delimiters, validation exit status, and output-directory handling. Tests use temporary software fixtures, never replacement research records.

### Validation performed

On 2026-12-01, an isolated temporary checkout and a fresh Python 3.13.7 virtual environment on macOS arm64 were used to execute the documented workflow. No raw data or research model binaries were copied into that checkout. Installation with the constraints snapshot succeeded, and `python -m pip check` reported no broken requirements. The official archive was downloaded into the temporary checkout; both CSV hashes matched and all validation checks passed with 395/649 records, 33 columns, zero missing cells, and zero duplicate rows.

The EDA command reproduced all five committed EDA tables exactly. The full default model command was executed only in the temporary checkout and reproduced all four committed model-result tables exactly, including all six model evaluations. All eleven generated PNGs matched the reference bytes. The inference-only figure renderer and subgroup audit also completed successfully there; subgroup counts/statuses matched exactly and error/interval values differed by at most 2.7 × 10⁻¹⁵. New-run provenance refers to the temporary artifacts. All four dashboard pages loaded using the reproduced local inputs, and a briefly started localhost Streamlit server returned a healthy response before being stopped.

`python -m pytest -v` passed **92 tests** in both the working environment and the fresh environment. Eighteen new cases strengthen integrity, validation, path handling, and preprocessing checks; the existing model-training test additionally checks CV/train isolation. Hash comparisons confirmed that all 42 pre-existing protected files other than the validation report were unchanged, covering raw files, saved models, reports/figures/tables, dashboard code, and the presentation. The validation report received only a link paragraph; its recorded measurements were preserved. No working-repository model was refitted and no existing research output was replaced.

The two-school historical sample, possible subject overlap, within-school dependence, observation timing, small groups, and confounding remain limitations; see the unchanged [ethics findings](bias_ethics.md). A seeded row split is not a school-held-out or prospective validation. Structural checks and file hashes establish consistency with the reference files, not universal data accuracy, causal validity, or suitability for high-stakes decisions. Windows/Linux setup and all supported Python/dependency combinations require separate execution before claiming platform-wide reproducibility.
