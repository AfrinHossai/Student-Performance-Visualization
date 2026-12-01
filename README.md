# Student Performance Analysis and Prediction
An interactive data visualization and machine learning project analyzing factors associated with student academic performance.


# Author
Afrin Hossain

## Project Description

This project analyzes student performance and associations with study time, attendance, parental education, and other recorded factors. It uses the official UCI Student Performance files for Mathematics (395 records) and Portuguese (649 records), collected from two secondary schools in Portugal. The subject files remain separate because they may contain some of the same students. Reusable Python analysis and an interactive Streamlit dashboard support exploratory views and comparison of baseline, Linear Regression, and Random Forest predictions of final grades. The research focus is on transparent validation, leakage-aware early prediction, and clear discussion of limitations.

Here is the link of dataset.
https://archive.ics.uci.edu/dataset/320/student+performance


## Project Outline / Plan

### Interface Plan

The Streamlit dashboard provides an overview, filtered exploratory analysis, model comparison, and an illustrative prediction demo. Exploratory charts summarize cohorts and show group counts, grade distributions, and associations with clear labels. Prediction uses existing subject-specific fitted models when available; it does not retrain models when the app starts.


### Data Collection and Storage Plan

The official UCI Student Performance dataset contains academic, demographic, social, and school-related information collected from two secondary schools in Portugal. This project uses both `student-mat.csv` and `student-por.csv` (33 columns each), validates them independently, and keeps the original CSV files unchanged. The validated copies have no missing cells or duplicate rows. Raw files remain local and excluded from version control; the repository includes instructions to download them reproducibly.




### Data Analysis and Visualization Plan

I plan to analyze the Student Performance dataset using Python libraries such as pandas, NumPy, Matplotlib, Seaborn, and Plotly. First, I will perform exploratory data analysis (EDA) to understand the distribution of final grades and investigate relationships between academic performance and factors such as study time, absences, parental education, and previous grades. I will calculate descriptive statistics, examine correlations, and perform at least one appropriate statistical hypothesis test to determine whether meaningful differences exist between student groups.

The [EDA report](reports/eda_report.md#five-complementary-views-and-their-interpretation) provides five complementary static views: integer-grade frequency bars, study-time/past-failure boxplots, count-scaled absence/grade bubbles, parental-education median/IQR plots, and Spearman coefficient plots. Two categorical-panel figures and four held-out model diagnostics provide supporting detail. A coefficient plot avoids assigning arbitrary numeric distances to nominal categories in a mixed-variable heatmap. Each view has an explanation of its findings and limitations.

I will also develop interactive visualizations using Plotly and Streamlit so users can filter student groups and explore patterns dynamically.

For the machine learning component, I plan to use a dummy baseline, Linear Regression, and Random Forest Regression to predict students' final grades (`G3`). The primary setting is early prediction: `G1` and `G2` are excluded from predictors to prevent target leakage. I will divide each subject dataset into training and testing sets and evaluate model performance using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared (R²).

Finally, I will summarize my findings, explain the limitations of the dataset, discuss potential biases, and present the results in a final report and presentation.

### Statistical Analysis

The completed [EDA report](reports/eda_report.md#statistical-analysis-for-a-cs133-presentation) explains multiple statistical comparisons in presentation language. The [statistical analysis companion](reports/statistical_analysis.md) documents the research questions, null hypotheses, assumptions, observed statistics, raw p-values, adjusted p-values, signed effect sizes, and limitations for all 34 subject-by-factor comparisons. Spearman correlations assess ordered or numeric factors; Mann–Whitney U tests compare binary category groups. Mathematics and Portuguese remain separate because students may overlap across files.

The original Benjamini–Hochberg (BH) results are preserved. A supplemental Benjamini–Yekutieli (BY) check examines sensitivity to dependence among tests. These observational associations do not establish causation, and a result above an adjusted threshold does not prove no relationship. The companion explains both findings that meet the threshold and those that do not.

Regenerate the EDA reports and tables after the dataset setup below with `./.venv/bin/python scripts/run_eda.py`. This command reads the official raw files without overwriting them and does not train models.

### Bias and Ethics / Responsible Use

This project is intended for classroom exploration of visualization, prediction, uncertainty, and model limitations. **Never use its predictions as the sole basis for grading, admission, or intervention decisions.** They should not determine student rankings, eligibility, discipline, or access to support.

The [bias and ethics report](reports/bias_ethics.md) documents the historical two-school sample, demographic and socioeconomic inputs actually used by the saved models, descriptive held-out subgroup errors with counts and uncertainty, privacy risks, and responsible-use limits. Mathematics and Portuguese may include the same students. Comparable subgroup MAE does not establish fairness, and observational associations do not establish causation.

Raw datasets and fitted models stay local and excluded from Git. Do not enter identifiable student information, republish student-level predictions, or share tiny-cohort results; use fictional composite demo inputs. A hosted app requires a separate privacy and access review. Overview includes concise guidance and a download of the full report.

To reproduce the subgroup audit using **existing** compatible local models, run `./.venv/bin/python scripts/run_bias_audit.py`. It verifies the original overall metrics, performs inference without fitting, and exports only aggregate summaries and file hashes. Missing or mismatched artifacts cause it to stop. See the report for the reconstruction limits and reporting thresholds.

### Static Visualization Review

The [static visualization inventory and audit](reports/static_visualization_audit.md) documents all eleven PNGs, source data, analytical questions, titles, axes, units, legends, and interpretations. Figures use readable text, subject labels, group counts, consistent scales, and visible extreme observations. Model panels distinguish estimators with labels and marker shapes as well as color. The residual plots include every error; they no longer truncate the largest overpredictions. Subject files may share students and are never presented as independent populations.

To redraw figures using the official local datasets and **existing** compatible saved models, run `./.venv/bin/python scripts/render_static_figures.py`. The command verifies the original EDA tables and held-out model metrics before replacing figures, and does not train models or write student-level predictions. Use `--output-dir /tmp/student-figures` to review a separate output folder. Keep the original metrics and tables alongside images for accessible numeric detail.

## Installation and Dataset Setup

The project requires Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

Download the official UCI Student Performance data files into `data/raw/` by running:

```bash
python scripts/download_data.py
```

The script retrieves the UCI archive and safely writes `student-mat.csv` and `student-por.csv` to `data/raw/`. The downloaded data files are excluded from version control; rerun the command to retrieve them in a fresh checkout. The dataset is licensed under CC BY 4.0; see the [UCI Student Performance dataset page](https://archive.ics.uci.edu/dataset/320/student+performance) for dataset details and attribution information.

## Reproducing the Model Experiments

After downloading the official subject files, run the early-prediction experiments from the repository root:

```bash
./.venv/bin/python scripts/run_model_experiments.py
```

Mathematics and Portuguese are modeled separately. The primary setting excludes `G1`, `G2`, and `G3` from predictors; cumulative `absences` is also excluded because its timing may extend beyond an early prediction point. The run writes its evaluation report, comparison tables, and held-out plots under `reports/`, and stores local fitted pipelines under `models/artifacts/`. Raw data and fitted model artifacts are excluded from Git.

## Running the Dashboard

Start the local Streamlit app from the repository root:

```bash
streamlit run app/streamlit_app.py
```

The dashboard includes **Overview**, **Exploratory Analysis**, **Model Comparison**, and **Prediction Demo** sections. Interactive cohort filters require the validated files in `data/raw/`. The prediction demo also requires locally generated model artifacts and the held-out metrics table. Prepare them before class with:

```bash
python scripts/download_data.py
./.venv/bin/python scripts/run_eda.py
./.venv/bin/python scripts/run_model_experiments.py
```

The app runs locally and does not require an internet connection once dependencies and local data/model files are prepared. For an offline checkout that has no raw data or model artifacts, the dashboard can show the committed static EDA snapshot and model comparison table; interactive cohort filters and prediction remain unavailable until the files are prepared. Missing inputs are shown with setup instructions rather than example predictions or replacement metrics.

## Repository Layout

```text
data/raw/           Original downloaded data (not tracked)
data/processed/     Derived data products (not tracked)
notebooks/          Research notebooks
src/                Reusable analysis code
app/                Streamlit application code
scripts/            Project utility scripts
reports/figures/    Generated figures; EDA and model report assets are tracked
reports/tables/     Generated summary tables; EDA and model report assets are tracked
models/artifacts/   Local fitted model pipelines (not tracked)
tests/              Automated checks
```
 
