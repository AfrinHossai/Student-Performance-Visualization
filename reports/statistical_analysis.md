# Supplementary Statistical Analysis: Methods, Findings, and Limits

## Scope and audit

This companion to [the EDA report](eda_report.md) retains the earlier rank-based work as **supplementary analysis**. The selected main CS133 analysis uses means, medians, sample standard deviations, and four two-sided Welch t-tests with H0/H1 and actual p-values; see [the course statistical analysis](course_statistical_analysis.md). The audit reproduced all four existing EDA tables from the validated official UCI files, with no substantive numerical discrepancies. Existing observed statistics, raw p-values, BH adjustments, effect sizes, and grade summaries are preserved. Figure styling is documented in the [static visualization audit](static_visualization_audit.md). The statistical improvement adds explicit hypotheses, assumptions, interpretations, and a BY sensitivity check of the same subject-by-factor hypotheses.

Mathematics has 395 records and Portuguese has 649, each with 33 columns, no missing cells, and no duplicate rows within that file; see [data validation](data_validation.md). Records may describe the same students across subjects. We analyze each file separately and neither pool records nor test a difference between subject populations. Matching the two subject sample sizes to unique student counts would be unjustified.

Executed methods: Mann–Whitney U: 24; Spearman rank correlation: 10. These are two test families applied to multiple research questions. The Kruskal–Wallis branch exists for categories with more than two levels, but none of the selected categorical factors requires it in these official files. It is not counted as an additional executed test.

## Research questions and test selection

| Question within each subject | Null hypothesis | Test and reason |
| --- | --- | --- |
| Does G3 tend to increase or decrease as weekly study time, past failures, mother's education, father's education, or recorded absences increase? | Population Spearman rho is zero for that factor and G3. | Two-sided Spearman rank correlation uses ordering without assuming equal spacing between category codes or normally distributed grades. It targets monotonic association. |
| Does the distribution of G3 differ between the two recorded levels of school, sex, address, family size, parental cohabitation, school support, family support, paid classes, activities, higher education aspiration, internet access, or romantic relationship? | The two groups have the same G3 distribution. | Two-sided Mann–Whitney U compares ranked grades between distinct groups within a subject without requiring normality. Group labels define categories, not a numeric scale. |

These null hypotheses apply separately to every corresponding row in the results below. The alternatives allow either direction; directions were not selected after seeing the data. Rank methods suit the bounded 0–20 grades and numerous ties. There is no need to assume equal variance to test equality of distributions with U; interpreting it specifically as a median shift would require similarly shaped distributions, which has not been established. Medians are descriptive context, not the tested null.

## Assumptions and effect sizes

- Each test treats student records within a subject as independent observations. Separate subject analysis avoids double counting across subjects, but shared schools or classrooms may still induce dependence. With only two schools, these data cannot support strong claims about a general population of schools. Independence is a design assumption, not proven by the absence of duplicate rows.
- Spearman rho is the correlation of average ranks, ranges from -1 to 1, and is both the statistic and effect size. Positive values indicate higher ranks occurring together; negative values indicate the reverse. A rho of 0.275 is not a 27.5% increase in grades, and a near-zero rho need not exclude a non-monotonic pattern. The code omits missing pairs and requires at least three pairs and variation in both variables.
- Spearman p-values use SciPy's asymptotic approximation. SciPy cautions that its accuracy is strongest above 500 observations; Mathematics (395) is below that guidance and Portuguese (649) is above it. Mathematics p-values should therefore be treated as approximate; no permutation calibration or confidence intervals are claimed. See the [Spearman documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html).
- For U, group 1 is the first label sorted as text and the reported U belongs to that group. The signed effect is **r = 2U/(n1 × n2) − 1**. Equivalently, r is the probability that a group-1 grade exceeds a group-2 grade minus the reverse probability, counting ties as zero difference. Positive r favors group 1; negative r favors group 2. Its magnitude is not a grade-point gap or an intervention effect. For `higher`, group 1 is `no` and group 2 is `yes`, so negative r favors `yes`.
- All official binary groups have at least 20 observations, and grades contain ties. SciPy's automatic U method therefore uses the asymptotic normal approximation with tie and continuity corrections, verified against an explicit asymptotic call. No exact p-values are claimed. See the [Mann–Whitney documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html).

## Multiple comparisons and dependence

The original family contains all 17 factors × 2 subjects, including unremarkable results. BH adjustment is across the entire family, not separately per method or subject. In these reports, q means an adjusted p-value. The 0.05 cutoff is applied to q, not to an unadjusted p-value. A p-value describes how unusual the statistic is under the null and test assumptions; it is not the probability that the null is true. False discovery rate is an expected fraction of false discoveries among rejected hypotheses, not a 5% chance that each individual finding is wrong.

BH control requires independent tests or a suitable positive dependence structure. The factors are related, G3 is reused, and students may occur in both subject files, so we do not assert independence or prove that positive dependence condition. The added Benjamini–Yekutieli (BY) sensitivity check permits arbitrary dependence among valid test p-values. It adjusts the same family using the harmonic factor H_m = sum(1/i, i=1…m), where m is the number of finite p-values; for the official 34 tests H_m is about 4.11821. BY q = min(1, H_m × BH q). Untestable rows, if any, keep missing q-values and are excluded from m. See [SciPy's FDR methods and assumptions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html).

Of 34 testable comparisons, 16 have BH q < 0.05 and 15 have BY q < 0.05. The BH findings that do not meet the BY threshold are: Mathematics / Home address (BH q=0.03774; BY q=0.1554). The original BH results and figure labels are retained. BY checks sensitivity to dependence among tests; it does not resolve confounding, school clustering, or approximate individual p-values.

## Supplementary findings in presentation language

- **Past class failures.** Mathematics: rho=-0.361, p=1.282e-13, BH q=1.435e-12 (below 0.05); Portuguese: rho=-0.448, p=2.047e-33, BH q=6.961e-32 (below 0.05). A negative rho means more past failures went with lower final grades; it does not mean failures caused the difference.

- **Weekly study time.** Mathematics: rho=0.105, p=0.03667, BH q=0.06279 (not below 0.05); Portuguese: rho=0.275, p=1.061e-12, BH q=6.01e-12 (below 0.05). Positive rho means higher study-time categories went with higher grade ranks in these records. The categories are not exact hours. A result below the threshold in one subject and above it in another is not a test of a difference between subjects.

- **School absences.** Mathematics: rho=0.018, p=0.7254, BH q=0.7473 (not below 0.05); Portuguese: rho=-0.159, p=4.992e-05, BH q=0.0001697 (below 0.05). A rho close to zero means little overall monotonic association; it does not rule out a curved relationship or differences in subgroups. All recorded zero grades remain included.

- **Higher education aspiration.** Mathematics: no median 8.0 (n=20) vs yes median 11.0 (n=375), U=2054.5, rank-biserial r=-0.452, p=0.000623, BH q=0.001652 (below 0.05); Portuguese: no median 10.0 (n=69) vs yes median 12.0 (n=580), U=6856.5, rank-biserial r=-0.657, p=2.447e-19, BH q=4.161e-18 (below 0.05). The medians describe the groups; U compares their grade distributions. Aspiration was not randomly assigned, so this does not show that changing aspiration raises grades.

- **School support.** Mathematics: no median 11.0 (n=344) vs yes median 10.0 (n=51), U=11037, rank-biserial r=0.258, p=0.002802, BH q=0.006352 (below 0.05); Portuguese: no median 12.0 (n=581) vs yes median 11.0 (n=68), U=22988, rank-biserial r=0.164, p=0.02611, BH q=0.05221 (not below 0.05). Support may be directed toward students already struggling. A lower grade in the support group cannot establish that support is harmful.

Smaller p-values do not necessarily mean larger or more educationally useful differences. Results not meeting an adjusted threshold provide insufficient evidence under that rule; they do not prove that a relationship is absent. Similar directions in the two subjects are descriptive consistency, not independent replication, because students may overlap. We have not tested whether the two correlation estimates differ.

## Complete results, including comparisons above the threshold

Rho is both statistic and effect for Spearman. U is the observed statistic for binary comparisons and r is the signed rank-biserial effect. Group order is explicit. Values below are rounded for readability; [the unchanged primary CSV](tables/eda_g3_associations.csv) and [the supplemental sensitivity CSV](tables/eda_g3_dependence_sensitivity.csv) retain full precision. The category medians and quartiles remain in [the group summaries](tables/eda_categorical_group_summary.csv).

### Mathematics

| Factor | Method | n / group sizes | Statistic | Raw p | BH q | BY q | Effect | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weekly study time | Spearman | 395 | rho=0.105 | 0.03667 | 0.06279 | 0.2586 | rho=0.105 | tested |
| School absences | Spearman | 395 | rho=0.018 | 0.7254 | 0.7473 | 1 | rho=0.018 | tested |
| Past class failures | Spearman | 395 | rho=-0.361 | 1.282e-13 | 1.435e-12 | 5.91e-12 | rho=-0.361 | tested |
| Mother's education | Spearman | 395 | rho=0.225 | 6.29e-06 | 2.673e-05 | 0.0001101 | rho=0.225 | tested |
| Father's education | Spearman | 395 | rho=0.170 | 0.0006896 | 0.001675 | 0.006897 | rho=0.170 | tested |
| School | Mann–Whitney | GP: 349; MS: 46 | U=8956 | 0.2002 | 0.2618 | 1 | r=0.116 | tested |
| Sex | Mann–Whitney | F: 208; M: 187 | U=17138 | 0.04065 | 0.06582 | 0.2711 | r=-0.119 | tested |
| Home address | Mann–Whitney | R: 88; U: 307 | U=11278.5 | 0.01776 | 0.03774 | 0.1554 | r=-0.165 | tested |
| Family size | Mann–Whitney | GT3: 281; LE3: 114 | U=14670 | 0.1885 | 0.2563 | 1 | r=-0.084 | tested |
| Parents' cohabitation | Mann–Whitney | A: 41; T: 354 | U=7862.5 | 0.38 | 0.4455 | 1 | r=0.083 | tested |
| School support | Mann–Whitney | no: 344; yes: 51 | U=11037 | 0.002802 | 0.006352 | 0.02616 | r=0.258 | tested |
| Family support | Mann–Whitney | no: 153; yes: 242 | U=19616 | 0.3165 | 0.3844 | 1 | r=0.060 | tested |
| Paid subject classes | Mann–Whitney | no: 214; yes: 181 | U=18005.5 | 0.2267 | 0.2855 | 1 | r=-0.070 | tested |
| Extracurricular activities | Mann–Whitney | no: 194; yes: 201 | U=18912 | 0.6049 | 0.6634 | 1 | r=-0.030 | tested |
| Higher education aspiration | Mann–Whitney | no: 20; yes: 375 | U=2054.5 | 0.000623 | 0.001652 | 0.006803 | r=-0.452 | tested |
| Internet access | Mann–Whitney | no: 66; yes: 329 | U=9053 | 0.0324 | 0.06119 | 0.252 | r=-0.166 | tested |
| Romantic relationship | Mann–Whitney | no: 263; yes: 132 | U=19293 | 0.06953 | 0.1028 | 0.4233 | r=0.111 | tested |

### Portuguese

| Factor | Method | n / group sizes | Statistic | Raw p | BH q | BY q | Effect | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Weekly study time | Spearman | 649 | rho=0.275 | 1.061e-12 | 6.01e-12 | 2.475e-11 | rho=0.275 | tested |
| School absences | Spearman | 649 | rho=-0.159 | 4.992e-05 | 0.0001697 | 0.000699 | rho=-0.159 | tested |
| Past class failures | Spearman | 649 | rho=-0.448 | 2.047e-33 | 6.961e-32 | 2.867e-31 | rho=-0.448 | tested |
| Mother's education | Spearman | 649 | rho=0.284 | 1.688e-13 | 1.435e-12 | 5.91e-12 | rho=0.284 | tested |
| Father's education | Spearman | 649 | rho=0.235 | 1.444e-09 | 7.012e-09 | 2.888e-08 | rho=0.235 | tested |
| School | Mann–Whitney | GP: 423; MS: 226 | U=64220.5 | 3.792e-13 | 2.579e-12 | 1.062e-11 | r=0.344 | tested |
| Sex | Mann–Whitney | F: 383; M: 266 | U=58916.5 | 0.0006317 | 0.001652 | 0.006803 | r=0.157 | tested |
| Home address | Mann–Whitney | R: 197; U: 452 | U=35097 | 1.567e-05 | 5.921e-05 | 0.0002438 | r=-0.212 | tested |
| Family size | Mann–Whitney | GT3: 457; LE3: 192 | U=42818 | 0.6267 | 0.6659 | 1 | r=-0.024 | tested |
| Parents' cohabitation | Mann–Whitney | A: 80; T: 569 | U=22963.5 | 0.8965 | 0.8965 | 1 | r=0.009 | tested |
| School support | Mann–Whitney | no: 581; yes: 68 | U=22988 | 0.02611 | 0.05221 | 0.215 | r=0.164 | tested |
| Family support | Mann–Whitney | no: 251; yes: 398 | U=48221.5 | 0.4549 | 0.5156 | 1 | r=-0.035 | tested |
| Paid subject classes | Mann–Whitney | no: 610; yes: 39 | U=13521.5 | 0.1494 | 0.2117 | 0.8717 | r=0.137 | tested |
| Extracurricular activities | Mann–Whitney | no: 334; yes: 315 | U=47655.5 | 0.03693 | 0.06279 | 0.2586 | r=-0.094 | tested |
| Higher education aspiration | Mann–Whitney | no: 69; yes: 580 | U=6856.5 | 2.447e-19 | 4.161e-18 | 1.713e-17 | r=-0.657 | tested |
| Internet access | Mann–Whitney | no: 151; yes: 498 | U=29581.5 | 6.39e-05 | 0.0001975 | 0.0008133 | r=-0.213 | tested |
| Romantic relationship | Mann–Whitney | no: 410; yes: 239 | U=53185.5 | 0.06719 | 0.1028 | 0.4233 | r=0.086 | tested |

## Limitations and reproducibility

This is exploratory observational analysis of two Portuguese secondary schools. Questionnaire error, selection into support or aspiration groups, and confounding by prior achievement, family circumstances, and school may explain associations. No covariate-adjusted or causal effects are estimated. Tests are not automatically valid for a national student population. Confidence intervals and permutation or cluster-aware inference remain possible extensions, not completed analyses.

The [grade distributions](figures/eda_grade_distributions.png), [ordinal boxplots](figures/eda_ordinal_g3_associations.png), [absence scatterplots](figures/eda_absences_g3_associations.png), and categorical boxplots support interpretation. Boxplots display outlier markers; the tests include all observations, including recorded zero grades. No zeros are reclassified as missing or deleted. These figures report the original BH values and are not relabeled as BY findings.

Run `./.venv/bin/python scripts/run_eda.py` after the documented [dataset setup](../README.md#setup-and-reproduction) to regenerate the EDA tables, figures, and both reports. Research calculations read only the official CSVs; small deterministic fixtures in automated tests exercise software behavior and are never substituted into research reports. Raw files are never overwritten. This analysis does not train models or modify the dashboard, model evaluation results, or presentation.
