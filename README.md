# Student Performance Analysis and Prediction

**Author:** Afrin Hossain

A CS133 project exploring associations with academic performance through static figures, statistical comparisons, and an interactive Streamlit dashboard. It analyzes the official UCI Mathematics (395 records) and Portuguese (649 records) files separately. Both come from two Portuguese secondary schools and may describe some of the same students; counts must not be added to estimate unique students.

The implemented features include:

- Schema, category, range, missing-value, duplicate, and reference-file integrity checks.
- Five complementary EDA views covering grades, study time/past failures, absences, parental education, and rank associations; two supporting categorical figures and four model diagnostics.
- Main CS133 statistics: means, medians, sample standard deviations, and four predefined two-sided Welch's two-sample t-tests with hypotheses and actual p-values.
- Supplementary Spearman and Mann–Whitney comparisons with effect sizes, BH adjustment, and a BY sensitivity check across the original 34 comparisons.
- Separate subject-specific dummy baseline, Linear Regression, and tuned Random Forest experiments, evaluated with MAE, RMSE, and R².
- Four dashboard pages in horizontal top navigation: **Overview**, **Exploratory Analysis**, **Model Comparison**, and **Prediction Demo**. A cream theme, rounded summary cards, interactive Plotly charts, and subject-specific controls support classroom exploration. Filters and illustrative predictions use local data and existing fitted models; the app does not train models on startup.

## Setup and reproduction

Run commands from the repository root. Python **3.13.7** is the verified research interpreter; CI uses Python 3.13. `pyproject.toml` allows Python ≥3.10, but other interpreters and dependency versions are not guaranteed to reproduce the recorded numbers or pixels exactly.

### 1. Install the project and test dependencies

On macOS/Linux, use Python 3.13 to create an isolated environment:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]" -c requirements-reproducible.txt
python -m pip check
```

On Windows PowerShell, use `py -3.13 -m venv .venv`, then `.venv\Scripts\Activate.ps1`; the remaining `python` commands are the same. `requirements-reproducible.txt` pins the recorded runtime/test environment for Python 3.13; it is a constraints snapshot, not a cross-platform or hash-locked installer. For another supported interpreter, omit `-c requirements-reproducible.txt` and record the resolved versions; compare results before replacing any research outputs.

### 2. Retrieve and validate the official datasets

```bash
python scripts/download_data.py
python scripts/validate_data.py
```

Retrieval uses the [official UCI archive](https://archive.ics.uci.edu/static/public/320/student+performance.zip), handles its nested ZIP, and verifies both CSVs against the project's recorded SHA-256 hashes before publishing files under `data/raw/`. Existing matching files are reused without downloading or replacing them; a mismatched existing file causes an error. Investigate changes separately rather than overwriting raw data or bypassing integrity checks. `--data-dir PATH` supports an isolated destination.

Validation checks both exact reference bytes and structural/content constraints. It prints an aggregate JSON summary and exits nonzero on failure. To keep a local report, add `--output /tmp/student-validation.json` (use a suitable path on Windows). Raw records, fitted binaries, virtual environments, and local secrets are excluded from Git.

### 3. Reproduce descriptive analysis and static EDA figures

```bash
python scripts/run_eda.py
```

This writes the EDA/supplementary statistical reports, five summary/result tables, and seven EDA PNGs under `reports/`. It validates the original files, retains zero grades and extreme observations, and performs no row removal, imputation, or model fitting. To review separate outputs, use `--report-dir /tmp/student-eda`.

### 4. Reproduce the selected course statistical analysis

```bash
python scripts/run_course_statistics.py
```

This validates the original files independently and writes [the course report](reports/course_statistical_analysis.md), `reports/tables/course_grade_descriptives.csv`, and `reports/tables/course_welch_tests.csv`. Use `--data-dir PATH` and `--report-dir PATH` for separate locations. It reports G3 counts, means, medians, and sample standard deviations, then compares zero versus one or more previous failures and extra school support versus no extra school support within each subject. Group 1 minus group 2 determines each mean difference and t-statistic. Tests with fewer than two records in either group or zero combined sampling variance are not run.

For each two-sided Welch test, **H0: population means are equal; H1: population means differ**. **p < 0.05 is the nominal, unadjusted threshold**; four tests create a multiple-comparison risk. A p-value is not the probability that H0 is true. Independent observations and a suitable sampling-mean approximation are assumptions; school clustering, bounded grades, and confounding limit interpretation. Associations do not establish causation. The report includes assumption diagnostics and presentation wording. Existing rank tests and BH/BY findings remain supplementary, with their numerical results and figure labels preserved. Existing presentation files are retained; this report supplies the current statistical descriptions for classroom use.

### 5. Reproduce model experiments locally

```bash
python scripts/run_model_experiments.py
```

This command **fits models** and writes model reports/tables/four diagnostic PNGs under `reports/`, plus six local estimators and a manifest under `models/artifacts/`. To compare a new run without replacing existing outputs, use:

```bash
python scripts/run_model_experiments.py --report-dir /tmp/student-model-review --artifact-dir /tmp/student-model-artifacts
```

The unchanged defaults use an 80/20 split (`random_state=42`), five training-only CV folds, eight Random Forest parameter combinations with 200 trees, and 20 permutation repeats. `G1`, `G2`, `G3`, and cumulative `absences` are excluded from the 29 predictors for the early-prediction setting. Imputers, encoders, numeric scaling, and estimators are fitted on training data; Random Forest preprocessing is refitted within each CV fold. No missing cells were present in the official files, so defensive imputers did not fill research observations. See [data preparation](reports/data_preparation.md) for exact feature handling and limitations.

The committed [model report](reports/model_evaluation.md) is the reference result, not a claim that every platform/version gives identical scores. Local manifests record key dependency versions and split settings; model artifacts are not distributed. Only load trusted, locally generated model binaries.

### 6. Verify existing results and run the complete tests

After the default-path local models are available, these optional checks use inference without fitting:

```bash
python scripts/render_static_figures.py --output-dir /tmp/student-figures
python scripts/run_bias_audit.py
```

The first verifies the original EDA tables and six held-out model evaluations before drawing all eleven figures in the chosen folder. The second verifies overall metrics and updates only the aggregate subgroup tables/report. Missing or incompatible artifacts cause these checks to stop; neither silently substitutes new results. Review version or result mismatches before publishing outputs. The subgroup reconstruction limitations are in [the ethics report](reports/bias_ethics.md#provenance-and-method).

```bash
python -m pytest -v
```

The complete test suite uses deterministic software fixtures and temporary files. It needs no downloaded datasets, saved research models, credentials, interactive inputs, or network. Fixtures are never substituted into research results. [GitHub Actions](.github/workflows/tests.yml) runs the suite on pushes and pull requests to `main`.

### 7. Launch the dashboard

```bash
python -m streamlit run app/streamlit_app.py
```

Use the default-path local datasets/models from steps 2, 3, and 5 for cohort filtering and predictions. The app checks dataset validity, feature order, and model/manifest compatibility. Without raw data or model artifacts it can display committed static EDA and model comparison snapshots; filters and predictions show setup guidance. Once dependencies and inputs are prepared, the app works offline. It does not require credentials or fit models when opened.

Use the **Navigate** radio at the top; there is no sidebar page navigation or data-status checklist. Overview separates actually loaded subject counts from expected archive counts, adds mean/median/sample-SD G3 cards, and shows four categorical donuts (recorded sex, school, school support, and zero versus one or more failures). Its saved Welch comparisons retain the course research findings. EDA keeps subject-specific Apply/Reset cohorts, G1/G2/G3 distributions, and five comparisons with mean bars, sample-SD whiskers, median markers, and group sizes. Model Comparison supports metric and model-subset selection over the saved scores. Prediction Demo retains all 29 inputs, three saved model choices per subject, validation, and the **Estimate final grade** button. Subject and applied-filter choices persist during the session, as do submitted hypothetical profiles and comparison settings.

For classroom operation and recovery instructions, see the [dashboard usability and demonstration guide](reports/dashboard_usability.md). The full suite passes 146 tests, with additional checks against real validated data and all six saved artifacts. Original predictions, research tables, and all eleven static figures are unchanged. Visual browser, keyboard, and narrow-window/projector review remains unverified because browser/computer access was unavailable. Small-cohort warnings are cautions, not privacy guarantees.

## Data preparation and research documentation

| Report | Purpose |
| --- | --- |
| [Data preparation](reports/data_preparation.md) | Acquisition, checksums, validation, cleaning decisions, train-only preprocessing, and reproduction limits |
| [Data validation](reports/data_validation.md) | Recorded 395/649-row schema, missingness, duplicate, and grade-range checks |
| [EDA](reports/eda_report.md) | Five complementary visual views and student-friendly interpretations |
| [Course statistical analysis](reports/course_statistical_analysis.md) | Selected CS133 G3 descriptives, four Welch t-tests, H0/H1, actual p-values, assumptions, and limitations |
| [Static visualization inventory](reports/static_visualization_audit.md) | All eleven figures, sources, axes, units, encodings, interpretations, and visual review |
| [Model evaluation](reports/model_evaluation.md) | Split/tuning methodology, original scores, and held-out diagnostics |
| [Bias and ethics](reports/bias_ethics.md) | Representation, observed subgroup errors, privacy, uncertainty, and responsible use |
| [Dashboard usability](reports/dashboard_usability.md) | Pages, controls, interaction checks, offline behavior, and classroom demo workflow |

The validated files have 33 columns each, no missing cells, and no duplicate rows within either file. They remain unchanged; validation rejects problems rather than silently fixing records. Descriptive EDA uses original values, whereas model preprocessing learns its transformations only from training partitions. Numeric ordinal codes remain numeric in the existing models, which imposes a spacing assumption for Linear Regression. The preparation report distinguishes this from rank-based EDA and explains unknown-category handling.

## Bias and ethics / responsible use

This project is intended for classroom exploration of visualization, prediction, uncertainty, and model limitations. **Never use predictions as the sole basis for grading, admission, or intervention decisions.** They should not determine rankings, eligibility, discipline, or access to support.

The historical two-school sample, small subgroups, sensitive/proxy inputs, possible subject overlap, and observational confounding limit interpretation. Associations do not establish causation, and comparable subgroup MAE does not establish fairness. See [the full ethics findings](reports/bias_ethics.md).

Keep raw datasets and fitted models local. Do not enter identifiable student information, republish student-level predictions, or share tiny-cohort results; use fictional composite demo inputs. A hosted app requires a separate privacy and access review. Overview includes concise guidance and a download of the full ethics report.

## Dataset attribution

Cortez, P. (2008). [Student Performance](https://doi.org/10.24432/C5TG7T). UCI Machine Learning Repository. The [dataset page](https://archive.ics.uci.edu/dataset/320/student+performance) describes its collection and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. Reference hashes identify the downloaded CSV bytes used here; they are project records, not publisher-signed attestations or proof that each questionnaire answer is accurate.

## Repository layout

```text
data/raw/           Original CSVs; local and ignored
data/processed/     Reserved for derived data; local and ignored
notebooks/          Notebook workspace
src/                Reusable validation, analysis, plotting, and model code
app/                Streamlit dashboard
scripts/            Retrieval, validation, EDA, model, and verification commands
reports/            Tracked reports, aggregate tables, and static figures
models/artifacts/   Local fitted models and manifest; ignored
tests/              Software tests with deterministic fixtures
```
