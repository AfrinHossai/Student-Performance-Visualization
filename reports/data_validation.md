# UCI Student Performance Data Validation

**Validation run:** 2026-11-02

**Method:** Read the original semicolon-delimited CSV files without modifying them, then run the checks in `src/student_performance/validation.py`.

The recorded measurements below are preserved. The [data preparation and reproducibility audit](data_preparation.md) documents the current checksum, category/range checks, cleaning decisions, and train-only model preprocessing. Run `python scripts/validate_data.py` to check the local reference files without changing them; see the [README setup order](../README.md#setup-and-reproduction).

## Source

The files were downloaded from the official [UCI Student Performance archive](https://archive.ics.uci.edu/static/public/320/student+performance.zip). UCI describes the dataset as student achievement data from two Portuguese secondary schools, collected using school reports and questionnaires. The dataset citation is Cortez, P. (2008), [Student Performance](https://doi.org/10.24432/C5TG7T), UCI Machine Learning Repository. UCI lists the dataset under the [CC BY 4.0 license](https://archive.ics.uci.edu/dataset/320/student%2Bperformance).

## Validation Results

| File | Rows | Columns | Duplicate records | Missing cells | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| `student-mat.csv` | 395 | 33 | 0 | 0 | Passed |
| `student-por.csv` | 649 | 33 | 0 | 0 | Passed |

Both files have the same 33 columns, in this order:

```text
school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob,
reason, guardian, traveltime, studytime, failures, schoolsup, famsup,
paid, activities, nursery, higher, internet, romantic, famrel, freetime,
goout, Dalc, Walc, health, absences, G1, G2, G3
```

The 17 categorical fields were read as text (`str`); the 16 numeric fields were read as integers (`int64`):

- **Text:** `school`, `sex`, `address`, `famsize`, `Pstatus`, `Mjob`, `Fjob`, `reason`, `guardian`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`
- **Integer:** `age`, `Medu`, `Fedu`, `traveltime`, `studytime`, `failures`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`, `absences`, `G1`, `G2`, `G3`

The target grade fields `G1`, `G2`, and `G3` are present in both files. All observed values fall within the expected 0–20 grade range:

| File | G1 | G2 | G3 |
| --- | ---: | ---: | ---: |
| `student-mat.csv` | 3–19 | 0–19 | 0–20 |
| `student-por.csv` | 0–19 | 0–19 | 0–19 |

No duplicate records or missing cells were found. Both raw CSVs remain in `data/raw/` and are excluded from Git by `.gitignore`.

## Limitations

- The data cover two secondary schools in Portugal, so the records do not represent all students, schools, or education systems.
- Some fields come from questionnaires; reported information can carry measurement or response bias.
- UCI notes that final grade `G3` is strongly correlated with earlier grades `G1` and `G2`. Including those fields in a future prediction task may create target leakage or limit usefulness for early intervention.
- These checks confirm file structure and selected data quality properties. They do not establish that all recorded values are accurate or that findings from future analysis would be causal.
