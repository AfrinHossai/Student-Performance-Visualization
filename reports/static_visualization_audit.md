# Static Visualization Inventory and Review

## Scope and sources

The repository originally contained nine PNGs: five EDA figures and four model diagnostics. The revised set contains eleven PNGs, including focused parental-education and rank-association views. The [EDA report](eda_report.md#five-complementary-views-and-their-interpretation) presents five complementary primary figures with text interpretations; the two categorical figures provide supporting comparisons. The [model evaluation](model_evaluation.md) explains the four diagnostic figures.

All EDA views read the validated official `data/raw/student-mat.csv` (395 records) and `student-por.csv` (649 records) separately. Summary values are checked against the committed `eda_grade_distribution.csv`, `eda_grade_summary.csv`, `eda_g3_associations.csv`, and `eda_categorical_group_summary.csv` under `reports/tables/`. No source rows, summary estimates, p-values, effect sizes, or adjusted values were changed. Category summaries use complete pairs for the plotted factor and G3; zero grades remain included.

Model views use inference from the existing saved estimators on the manifest's original `random_state=42`, 20% holdout: 79 Mathematics records and 130 Portuguese records per model. Row-level predictions were not persisted originally, so inference is replayed without fitting and all six overall MAE/RMSE/R² results are checked against the original eight-significant-digit metrics. Reconstruction limitations are documented in [the ethics audit](bias_ethics.md#provenance-and-method). No individual prediction file is published.

Mathematics and Portuguese may describe some of the same students. Every image identifies its subject or subject panels and includes an overlap caution. Panel counts must not be added to infer unique students; no chart tests differences between independent subject populations.

## Figure inventory

### E1 — Grade distributions

- **File/title:** [eda_grade_distributions.png](figures/eda_grade_distributions.png), “Grade distributions by subject and grading period”.
- **Question/source:** Where do G1, G2, and final G3 grades fall? Integer-score counts and within-subject/period percentages from the raw files, checked against `eda_grade_distribution.csv`.
- **Encoding:** six bar-chart panels; x = recorded grade in points, full 0–20 range; y = records within period (%), shared scale starting at zero. Panel titles identify subject, period, and n; no color legend is needed because panels are directly labeled.
- **Finding/limit:** final-grade medians are 11/12 and SDs 4.58/3.23 for Mathematics/Portuguese. This describes different recorded distributions, not an independent-population difference or a longitudinal improvement test. Counts and zero grades are retained.

### E2 — Study time and past failures

- **File/title:** [eda_ordinal_g3_associations.png](figures/eda_ordinal_g3_associations.png), “Final grades across study time and past failures”.
- **Question/source:** How does G3 spread across recorded study/failure categories? Complete raw pairs, with the unchanged Spearman rho/BH q labels from `eda_g3_associations.csv`.
- **Encoding:** four boxplot panels; x = named weekly study-time bands or recorded failure category, with n per level; y = G3 in grade points, full 0–20 range plus marker padding. Boxes span Q1–Q3, black lines are medians, whiskers reach the most extreme points within 1.5 IQR of the box, and hollow circles mark outliers. The note is the glyph key; subjects are directly labeled.
- **Finding/limit:** study-time rho is 0.105/0.275, while failure rho is −0.361/−0.448. Mathematics study time is not below the BH threshold. Categories are ordered rather than equally spaced hours, groups are unequal, and coincident outlier markers may overlap. No causal effect is inferred.

### E3 — Absences and final grades

- **File/title:** [eda_absences_g3_associations.png](figures/eda_absences_g3_associations.png), “Recorded absences and final grade”.
- **Question/source:** How frequently do particular absence/G3 combinations occur? Raw complete pairs, aggregated only at identical coordinates; original association labels are retained.
- **Encoding:** two bubble-scatter panels; x = absences (count), same linear range in both panels; y = G3 (grade points, 0–20 with padding). Bubble area, not radius, is proportional to pair count; size examples are in the legend. Hollow diamonds show a median only where that absence count has n ≥ 5. No connecting line, smoothing, or jitter changes the apparent relationship.
- **Finding/limit:** Mathematics rho is near zero (0.018); Portuguese has a weak negative rho (−0.159). The sparse tail and zero-grade cluster remain visible. Bubble sizes and diamonds summarize frequency/location, not prediction intervals or evidence of an attendance intervention effect.

### E4 — Parental education

- **File/title:** [eda_parental_education.png](figures/eda_parental_education.png), “Final grades across parental education categories”.
- **Question/source:** What are the median and middle 50% of G3 in each maternal/paternal category? Complete raw pairs; existing rank-association labels.
- **Encoding:** four point-and-IQR panels; x = none, primary, grades 5–9, secondary, higher, with counts; y = G3 (grade points, full scale). Points are medians, capped whiskers are Q1–Q3, not confidence intervals. Direct titles identify subject and parent; marker shapes and colors also distinguish columns.
- **Finding/limit:** maternal rho is 0.225/0.284 and paternal rho 0.170/0.235. Category medians are not uniformly monotonic. Mathematics no-schooling categories have only 3 maternal and 2 paternal records; precise-looking points are not reliable population estimates. These results do not rank families or estimate causal educational effects.

### E5 — Existing rank associations

- **File/title:** [eda_rank_correlations.png](figures/eda_rank_correlations.png), “Direction and size of the existing G3 rank associations”.
- **Question/source:** Which of the five existing ordinal/numeric associations with G3 are positive, negative, or near zero? The ten corresponding rows in `eda_g3_associations.csv`; no new tests.
- **Encoding:** two coefficient-dot panels; x = Spearman rho, unitless on the full −1 to 1 scale; y = named factor. Dashed line = zero. Numeric annotations show rho and BH q; filled symbols mean q < 0.05, hollow symbols do not meet that threshold. Direct subject labels and differing shapes supplement color.
- **Finding/limit:** past failures have the largest absolute rho among these factors in each subject; Mathematics absences are near zero. Fill is a threshold indicator, not effect strength or certainty. There are no confidence bars, causal effects, or tests of differences between subjects. The BH family remains all 34 original tests; see [the statistical report](statistical_analysis.md) for BY sensitivity and assumptions.

This is a suitable alternative to a broad correlation heatmap: arbitrary numeric codes for school, address, or other nominal categories would imply unjustified distances, while ordinal codes need rank-aware interpretation. The coefficient view preserves the stated questions and does not create an extra family of pairwise tests.

### E6 and E7 — Categorical comparisons

- **Files/titles:** [eda_categorical_g3_mathematics.png](figures/eda_categorical_g3_mathematics.png), “Final-grade distributions by recorded categories — Mathematics”; [eda_categorical_g3_portuguese.png](figures/eda_categorical_g3_portuguese.png), corresponding title ending “Portuguese”.
- **Question/source:** How does the G3 distribution vary across each of twelve selected binary factors? Complete raw factor/G3 pairs, checked against `eda_categorical_group_summary.csv`; original Mann–Whitney BH labels.
- **Encoding:** twelve boxplots per subject, arranged in six rows/two columns for readable labels. x = recorded levels and n, with rural/urban, household size, and parental-cohabitation labels decoded; y = G3 (grade points, 0–20 plus padding). The box/outlier key matches E2; no separate color legend is needed within a directly labeled subject figure.
- **Finding/limit:** aspiration `no/yes` medians are 8/11 in Mathematics and 10/12 in Portuguese; Portuguese GP/MS medians are 13/11. Many distributions overlap and comparisons above the adjusted threshold remain shown. Medians are descriptive rather than the Mann–Whitney null hypothesis. Mathematics address meets the original BH threshold but not BY; observational group selection and confounding remain. These are supporting detail, not two extra independent replications.

### M1 and M2 — Actual versus predicted final grades

- **Files/titles:** [model_mathematics_actual_vs_predicted.png](figures/model_mathematics_actual_vs_predicted.png), “Mathematics: actual vs. predicted G3”; [model_portuguese_actual_vs_predicted.png](figures/model_portuguese_actual_vs_predicted.png), corresponding Portuguese title.
- **Question/source:** How close are existing held-out predictions to recorded G3? Saved-model inference on the original manifest split, checked against `model_metrics.csv`.
- **Encoding:** three panels per subject, one per model; x = actual G3 and y = predicted G3, both in grade points. Equal x/y scale includes 0–20 and expands if an unmodified prediction lies outside that range. Dashed diagonal = perfect prediction. Direct model titles plus gray squares/blue circles/orange triangles distinguish estimators; the footer explains the reference and repeated holdout counts.
- **Finding/limit:** the baseline is constant; fitted predictions are concentrated toward middle grades and miss some extremes. Existing overall MAE remains 3.340 for Mathematics Linear Regression and 1.969 for Portuguese Random Forest, the lowest within their respective subject comparisons. Coincident points can overlap. The same held-out records repeat across panels; this is not external validation, an uncertainty band, or an independent comparison between subjects.

### M3 and M4 — Held-out residuals

- **Files/titles:** [model_mathematics_residuals.png](figures/model_mathematics_residuals.png), “Mathematics: held-out residuals”; [model_portuguese_residuals.png](figures/model_portuguese_residuals.png), corresponding Portuguese title.
- **Question/source:** Where do existing models overpredict or underpredict? The same saved-model predictions, with residual computed as actual − predicted; scores are unchanged.
- **Encoding:** three directly labeled model panels; x = predicted G3 (grade points); y = residual (grade points), symmetric limits rounded outward from the actual extremes. Current figures both use −15 to 15. Dashed horizontal line = zero; below it means overprediction. Marker/color keys match M1/M2.
- **Finding/limit:** sizeable errors and overprediction of some zero-grade observations remain. The former fixed ±10.5 view hid five Mathematics model–record points (two linear, three forest) and four Portuguese points (two baseline, one linear, one forest). All are now visible; these are plotting corrections, not revised evaluations. A residual pattern does not identify a causal mechanism or certify suitability for decisions.

## Accessibility and review decisions

The old ordinal panel combined four factors into eight small plots; parental education now has its own focused median/IQR figure, leaving four readable study/failure boxplots. The categorical panels were especially dense, with 7–8 point labels, coded categories, and no counts for the ordinal factors. Titles and ticks now use a consistent larger hierarchy, dark text, light gridlines, group counts, and semantic category labels. Boxplots display outlier markers instead of concealing extreme grades. Paired panels use shared relevant scales and retain boundary points with padding.

Blue and dark orange are supplemented by direct labels, shapes, fill styles, or separate panels, so color alone does not convey the comparison. Model plots use three panels instead of superimposing all estimators. Numeric tables remain available as text/CSV, and report images have descriptive alternative text. PNG metadata contains a descriptive title/note and the project name, with no timestamp. Exports are 300 dpi; readability should still be checked at the intended display or print size.

All nine original images and all eleven final rendered images were visually inspected for text clipping, panel/title collisions, legend obstruction, contrast, tick readability, full ranges, and interpretation. Checks also cover plotted coordinate/count agreement, input rejection, deterministic exports in one environment, metadata/labels, and residual visibility. Exact pixels may vary across library/font versions; software checks supplement visual inspection rather than proving accessibility.

Local verification: `python -m pytest -v` passed all 74 tests, including eleven focused visualization cases. Two complete figure-generation runs verified the original EDA tables and six saved-model evaluations, and reproduced all eleven final PNGs byte for byte in the current environment. File hashes confirmed that raw data, saved artifacts, research tables, dashboard code, ethics findings, and the presentation were unchanged. Existing numerical tables in all three updated analysis reports also remained unchanged.

## Reproduction and remaining limits

Run `./.venv/bin/python scripts/render_static_figures.py` to verify the existing tables/metrics and redraw all eleven images without fitting models or altering research tables. An alternate `--output-dir` supports review copies. Missing or incompatible saved artifacts cause the command to stop. The regular EDA entry point uses the same plotting code; the training entry point also delegates its figures to this renderer, without changes to its fitting/split/tuning methodology.

The five primary EDA views cover the quoted static-visualization requirement without padding the count with subject copies. Remaining limitations include small categories, coincident model/outlier points, observational confounding, subject overlap, raster rather than fully structured image accessibility, and lack of user testing with assistive technologies. No score is guaranteed, and the figures should not be treated as fairness or causal evidence. The dashboard logic, ethics findings, original model artifacts, numerical tables, and presentation are unchanged.
