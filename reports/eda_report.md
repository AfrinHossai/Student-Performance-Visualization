# Exploratory Data Analysis: UCI Student Performance

## Reproducibility

Run from the repository root after installing the project and development dependencies:

```bash
./.venv/bin/python scripts/run_eda.py
./.venv/bin/python -m pytest -q
```

The analysis reads `student-mat.csv` and `student-por.csv` from `data/raw/` with `sep=";"` and does not modify the raw files. It retains subject identity throughout and never concatenates the two datasets because records may overlap. Summary tables are written under `reports/tables/`; publication-quality figures are written under `reports/figures/`.

## Figures and tables

- [Grade distributions by subject and period](figures/eda_grade_distributions.png)
- [Ordinal factors and G3 distributions](figures/eda_ordinal_g3_associations.png)
- [Absences and G3 by subject](figures/eda_absences_g3_associations.png)
- [Categorical factors and G3 — Mathematics](figures/eda_categorical_g3_mathematics.png)
- [Categorical factors and G3 — Portuguese](figures/eda_categorical_g3_portuguese.png)

The score-level frequency table is `tables/eda_grade_distribution.csv`; descriptive statistics are in `tables/eda_grade_summary.csv`. Association tests and category-level summaries are in `tables/eda_g3_associations.csv` and `tables/eda_categorical_group_summary.csv`.

## Sample sizes and descriptive grade statistics

| Subject | Records |
| --- | ---: |
| Mathematics | 395 |
| Portuguese | 649 |

The table reports sample standard deviation. Grade summaries and score-by-score frequencies for `G1`, `G2`, and `G3` are also available in `reports/tables/eda_grade_summary.csv` and `reports/tables/eda_grade_distribution.csv`.

| Subject | Grade | n | Mean | SD | Median | IQR | Min–max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | G1 | 395 | 10.91 | 3.32 | 11.0 | 8.0–13.0 | 3–19 |
| Mathematics | G2 | 395 | 10.71 | 3.76 | 11.0 | 9.0–13.0 | 0–19 |
| Mathematics | G3 | 395 | 10.42 | 4.58 | 11.0 | 8.0–14.0 | 0–20 |
| Portuguese | G1 | 649 | 11.40 | 2.75 | 11.0 | 10.0–13.0 | 0–19 |
| Portuguese | G2 | 649 | 11.57 | 2.91 | 11.0 | 10.0–13.0 | 0–19 |
| Portuguese | G3 | 649 | 11.91 | 3.23 | 12.0 | 10.0–14.0 | 0–19 |

## Associations with final grade G3

Spearman rank correlations were used for ordinal/numeric factors (`studytime`, `absences`, `failures`, `Medu`, and `Fedu`). The selected categorical factors each had two observed groups and were compared with two-sided Mann–Whitney U tests. The reusable function uses Kruskal–Wallis tests for multi-level categorical inputs. Effect sizes are reported as Spearman rho, rank-biserial r, or epsilon-squared. Benjamini–Hochberg q-values adjust across all 34 subject-by-factor tests; q < 0.05 defines the highlighted results below. These are associations and do not establish causal effects.

| Subject | Factor | Test | n | Effect size | Observed groups | q-value |
| --- | --- | --- | --- | --- | --- | --- |
| Portuguese | Past class failures | Spearman rank correlation | 649 | rho=-0.448 | Ordinal/numeric factor | 6.961e-32 |
| Portuguese | Higher education aspiration | Mann–Whitney U | 649 | rank-biserial r=-0.657 | no median 10.0 (n=69) vs yes median 12.0 (n=580) | 4.161e-18 |
| Mathematics | Past class failures | Spearman rank correlation | 395 | rho=-0.361 | Ordinal/numeric factor | 1.435e-12 |
| Portuguese | Mother's education | Spearman rank correlation | 649 | rho=0.284 | Ordinal/numeric factor | 1.435e-12 |
| Portuguese | School | Mann–Whitney U | 649 | rank-biserial r=0.344 | GP median 13.0 (n=423) vs MS median 11.0 (n=226) | 2.579e-12 |
| Portuguese | Weekly study time | Spearman rank correlation | 649 | rho=0.275 | Ordinal/numeric factor | 6.01e-12 |
| Portuguese | Father's education | Spearman rank correlation | 649 | rho=0.235 | Ordinal/numeric factor | 7.012e-09 |
| Mathematics | Mother's education | Spearman rank correlation | 395 | rho=0.225 | Ordinal/numeric factor | 2.673e-05 |
| Portuguese | Home address | Mann–Whitney U | 649 | rank-biserial r=-0.212 | R median 11.0 (n=197) vs U median 12.0 (n=452) | 5.921e-05 |
| Portuguese | School absences | Spearman rank correlation | 649 | rho=-0.159 | Ordinal/numeric factor | 0.0001697 |
| Portuguese | Internet access | Mann–Whitney U | 649 | rank-biserial r=-0.213 | no median 11.0 (n=151) vs yes median 12.0 (n=498) | 0.0001975 |
| Mathematics | Higher education aspiration | Mann–Whitney U | 395 | rank-biserial r=-0.452 | no median 8.0 (n=20) vs yes median 11.0 (n=375) | 0.001652 |
| Portuguese | Sex | Mann–Whitney U | 649 | rank-biserial r=0.157 | F median 12.0 (n=383) vs M median 11.0 (n=266) | 0.001652 |
| Mathematics | Father's education | Spearman rank correlation | 395 | rho=0.170 | Ordinal/numeric factor | 0.001675 |
| Mathematics | School support | Mann–Whitney U | 395 | rank-biserial r=0.258 | no median 11.0 (n=344) vs yes median 10.0 (n=51) | 0.006352 |
| Mathematics | Home address | Mann–Whitney U | 395 | rank-biserial r=-0.165 | R median 10.0 (n=88) vs U median 11.0 (n=307) | 0.03774 |

All test results and category-level G3 summaries are in `reports/tables/eda_g3_associations.csv` and `reports/tables/eda_categorical_group_summary.csv`.

## Missing data and target leakage

The validated raw files contain no missing cells. The analysis uses pairwise complete observations for each association and does not impute values. Any incomplete inputs passed to the reusable functions are handled by dropping missing values per calculation; each table records the resulting sample size or missing count.

`G1` and `G2` are summarized as grades only; they are not used as predictors, and no predictive model was trained. UCI notes that `G3` is strongly correlated with `G1` and `G2`. Using those later-period grades in an early-stage prediction task would risk target leakage because they would not be available at the intended prediction time.

## Limitations

The dataset covers two Portuguese secondary schools and includes questionnaire-derived fields, which limits generalizability and can introduce measurement or response bias. The categorical comparisons and rank correlations are observational, and the reported q-values account for multiple testing but do not remove confounding. The selected factors and data checks do not establish causal relationships or broader educational effects. See the [UCI dataset description](https://archive.ics.uci.edu/dataset/320/student%2Bperformance) for source details and the original [Cortez (2008) citation](https://doi.org/10.24432/C5TG7T).
