# Course Statistical Analysis: Final Grade G3

The selected main CS133 analysis uses the **mean, median, sample standard deviation, four two-sided Welch's two-sample t-tests, null and alternative hypotheses, and p-values**. Earlier Spearman and Mann–Whitney work, its BH/BY adjustments, and existing figures remain [supplementary analysis](statistical_analysis.md). Those rank tests address different hypotheses and are not the selected course tests.

## Data and reproducibility

Run `python scripts/run_course_statistics.py` from the repository root after the [documented setup](../README.md#setup-and-reproduction). Use `--data-dir PATH` for the original CSV directory and `--report-dir PATH` for separate outputs. Both files pass reference SHA-256, full schema/order, 395/649 row-count, category/range, missing-value, and duplicate checks before any report is written. They are loaded with semicolon delimiters and analyzed separately; records may overlap across subjects, so counts do not identify unique students or independent replications. No rows are dropped or imputed. Zero grades and extreme observations remain included.

- `student-mat.csv`: SHA-256 `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80`
- `student-por.csv`: SHA-256 `a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f`

Environment: Python 3.13.7, NumPy 2.5.4, pandas 3.1.0, SciPy 1.18.1. Calculations are deterministic; floating-point values may vary slightly across environments. CSVs retain unrounded floating-point output; displayed results use 17 significant digits.

Outputs: this report, [grade descriptives](tables/course_grade_descriptives.csv), and [Welch tests](tables/course_welch_tests.csv). This command writes only these three outputs. It does not train models or change existing data, figures, metrics, dashboard, or presentation files.

## Hypotheses and method

The four predefined comparisons are failures=0 versus failures≥1 and schoolsup=yes versus schoolsup=no, each within Mathematics and within Portuguese. Group 1 is always zero failures or extra school support; group 2 is one or more failures or no extra school support. The mean difference and t-statistic use group 1 minus group 2.

For **each** comparison, **H0: the two population mean G3 grades are equal (μ1 = μ2)**. **H1: the two population mean G3 grades are different (μ1 ≠ μ2)**. Medians and sample standard deviations describe the distributions; the tested hypothesis concerns means, not medians.

Sample SD uses n−1 in the variance denominator. Welch's method allows unequal variances and group sizes. With v1=s1²/n1 and v2=s2²/n2, t=(mean1−mean2)/sqrt(v1+v2) and the Welch–Satterthwaite df=(v1+v2)²/[v1²/(n1−1)+v2²/(n2−1)]. Two-sided p-values use the theoretical t distribution via SciPy `ttest_ind(equal_var=False, alternative="two-sided")`; see [SciPy's method documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html). These are calculated p-values, not threshold labels, permutation p-values, or claims of exact finite-sample calibration for nonnormal data.

**p < 0.05 is the nominal threshold** for rejecting H0. A p-value describes the probability, under H0 and the assumptions, of a statistic at least as extreme in either direction. It is not the probability that H0 is true. Failure to reject H0 does not prove equal means.

**Four tests create a multiple-comparison risk.** The p-values and decisions here are unadjusted; they do not control a family-wide error rate. At four independent true nulls, the chance of at least one false rejection would be 1−0.95⁴ ≈ 18.55%; independence between these tests is not established. A Bonferroni family-wise threshold would be 0.05/4=0.0125, offered as context rather than an additional selected analysis. The earlier 34-test BH/BY family remains separate and is not applied to these four p-values.

## Descriptives and assumption checks

| Subject | Grouping | Group | n | Mean | Median | Sample SD | Min | Max | Zeros | IQR outliers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | overall | All records | 395 | 10.415189873417722 | 11 | 4.5814426109978434 | 0 | 20 | 38 | 0 |
| Mathematics | failures | Zero previous failures | 312 | 11.253205128205128 | 11 | 4.1696332913283491 | 0 | 20 | 18 | 18 |
| Mathematics | failures | One or more previous failures | 83 | 7.2650602409638552 | 8 | 4.7113882200198072 | 0 | 18 | 20 | 0 |
| Mathematics | schoolsup | Extra school support | 51 | 9.4313725490196081 | 10 | 2.8653439720967833 | 0 | 17 | 1 | 2 |
| Mathematics | schoolsup | No extra school support | 344 | 10.561046511627907 | 11 | 4.7695334203036088 | 0 | 20 | 37 | 37 |
| Portuguese | overall | All records | 649 | 11.906009244992296 | 12 | 3.2306562428048049 | 0 | 19 | 15 | 16 |
| Portuguese | failures | Zero previous failures | 549 | 12.510018214936247 | 12 | 2.8288125554939416 | 0 | 19 | 6 | 10 |
| Portuguese | failures | One or more previous failures | 100 | 8.5899999999999999 | 10 | 3.3001224342148401 | 0 | 16 | 9 | 12 |
| Portuguese | schoolsup | Extra school support | 68 | 11.279411764705882 | 11 | 2.3040884378451634 | 0 | 18 | 1 | 2 |
| Portuguese | schoolsup | No extra school support | 581 | 11.97934595524957 | 12 | 3.3160404700597566 | 0 | 19 | 14 | 15 |

Before testing, the code checks finite integer grades in 0–20, valid group assignments, at least two observations per group, and positive combined sampling variance. A group with n<2 is insufficient: its test is not run and inferential fields stay blank. Both constant groups also prevent testing. A single constant group is flagged and permitted if the other group has positive variance. Two observations is only a computational minimum, not assurance of adequate power or a reliable approximation. Groups below 30 are flagged for caution.

The table checks observed group sizes, spread, range, zero grades, and extreme observations outside Q1−1.5×IQR or Q3+1.5×IQR (linear-interpolated quartiles). Outliers are diagnostic flags, not reasons for deletion. Grades are discrete, bounded, and tied; exact normality is not asserted. With larger groups the sampling-mean approximation is more plausible, but skew, outliers, unequal group sizes, and clustering can still affect calibration. No normality or equal-variance pretest selects the method.

- **Mathematics, failures:** Independent records assumed; school/classroom clustering unverified. Bounded tied grades; zeros and IQR outliers retained; equal variances not required.
- **Mathematics, schoolsup:** Independent records assumed; school/classroom clustering unverified. Bounded tied grades; zeros and IQR outliers retained; equal variances not required.
- **Portuguese, failures:** Independent records assumed; school/classroom clustering unverified. Bounded tied grades; zeros and IQR outliers retained; equal variances not required.
- **Portuguese, schoolsup:** Independent records assumed; school/classroom clustering unverified. Bounded tied grades; zeros and IQR outliers retained; equal variances not required.

Independent observations within and between groups are a design assumption, not established by no duplicate rows. Shared schools/classrooms may cause dependence. The two-school observational sample is not a random sample of all students. These tests do not account for clustering or adjust for confounding.

## Four predefined Welch results

![Mean final grades by previous failure history](figures/course_mean_g3_previous_failures.svg)

*Figure: Students with zero previous failures had higher observed mean G3 than those with one or more failures in both subjects (Mathematics: 11.25 versus 7.27; Portuguese: 12.51 versus 8.59). The differences were 3.99 and 3.92 grade points, respectively. The plot uses the unrounded group means recorded in the course descriptives table; two-sided Welch p-values were below 0.001 for both comparisons. This is an association, not causal evidence.*


| Subject | Comparison (group 1 vs group 2) | Mean difference | t | df | Actual p-value | Nominal decision | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Zero previous failures vs One or more previous failures | 3.9881448872412726 | 7.0155593112780652 | 118.3765817101917 | 1.5313385927684257e-10 | Reject H0 | tested |
| Mathematics | Extra school support vs No extra school support | -1.1296739626082992 | -2.370454876019588 | 97.126020374225206 | 0.019741513383964324 | Reject H0 | tested |
| Portuguese | Zero previous failures vs One or more previous failures | 3.9200182149362472 | 11.155338106225786 | 126.86250202928949 | 1.4725346197605405e-20 | Reject H0 | tested |
| Portuguese | Extra school support vs No extra school support | -0.69993419054368822 | -2.247386399818792 | 102.7248464707662 | 0.026753318027728602 | Reject H0 | tested |

## Presentation wording and limitations

- **Mathematics, Zero previous failures versus One or more previous failures:** n=312/83, means 11.253205128205128/7.2650602409638552, difference 3.9881448872412726 grade points; t=7.0155593112780652, df=118.3765817101917, p=1.5313385927684257e-10; reject H0 at nominal 0.05.
- **Mathematics, Extra school support versus No extra school support:** n=51/344, means 9.4313725490196081/10.561046511627907, difference -1.1296739626082992 grade points; t=-2.370454876019588, df=97.126020374225206, p=0.019741513383964324; reject H0 at nominal 0.05.
- **Portuguese, Zero previous failures versus One or more previous failures:** n=549/100, means 12.510018214936247/8.5899999999999999, difference 3.9200182149362472 grade points; t=11.155338106225786, df=126.86250202928949, p=1.4725346197605405e-20; reject H0 at nominal 0.05.
- **Portuguese, Extra school support versus No extra school support:** n=68/581, means 11.279411764705882/11.97934595524957, difference -0.69993419054368822 grade points; t=-2.247386399818792, df=102.7248464707662, p=0.026753318027728602; reject H0 at nominal 0.05.

Use the overall/group means, medians, and sample SDs above to introduce final-grade distributions, then state H0/H1 and explain each Welch statistic and actual p-value. Distinguish nominal evidence from the risk of four comparisons. **Associations do not establish causation.** Support may be directed toward students already struggling; a lower support-group mean does not show that support harms achievement. Previous achievement, family circumstances, selection, and school differences can explain observed gaps. Similar subject patterns are not independent replication, and no cross-subject difference is tested. Practical importance must be judged from grade-point gaps and spread, not p-values alone. Cluster-aware inference, covariate adjustment, confidence intervals, and external validation remain outside this course analysis.
