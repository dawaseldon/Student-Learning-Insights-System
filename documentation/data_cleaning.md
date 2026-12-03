# Data Cleaning Report

## Original dataset condition

| Property | Actual value |
|---|---|
| File | `StudentPerformanceFactors.csv` (641.95 KB, UTF-8, comma-delimited with header) |
| Records loaded | 6,607 |
| Columns | 20 |
| Numerical columns | 7 (`Hours_Studied`, `Attendance`, `Sleep_Hours`, `Previous_Scores`, `Tutoring_Sessions`, `Physical_Activity`, `Exam_Score`) |
| Categorical columns | 13 |
| Missing cells | 235 (3.6% of possible values, concentrated in 3 columns) |
| Duplicate records | 0 |

## Missing values (actual counts)

| Column | Missing values | Data type | Treatment |
|---|---|---|---|
| Teacher_Quality | 78 | Categorical | Mode imputation ("Medium", the most frequent value) |
| Parental_Education_Level | 90 | Categorical | Mode imputation ("High School") |
| Distance_from_Home | 67 | Categorical | Mode imputation ("Near") |
| All numerical columns | 0 | Numerical | No imputation needed (median rule still applied for safety) |

After cleaning, the total missing count was verified as 0.

## Duplicate records

`df.duplicated().sum()` returned **0**, so `drop_duplicates()` removed nothing and the dataset kept all 6,607 records. The step was still performed because it is a required hygiene check: had duplicates existed, they would double-count students and distort both statistics and model training.

## Cleaning decisions and their reasons

### 1. Why clean at all?

scikit-learn models cannot accept missing values, and statistics computed on incomplete columns are biased if the missing rows differ systematically from the rest.

### 2. Why median imputation for numerical columns?

The rule `clean_df[col].fillna(clean_df[col].median())` replaces any missing numerical value with the middle value of that column. The median is preferred over the mean when a distribution is skewed, because a few extreme values (such as the exam score of 101) pull the mean upward but leave the median unchanged. Imputing with the median therefore inserts a "typical" value that no outlier can distort.

### 3. Why mode imputation for categorical columns?

A category such as "Medium" or "Near" has no numerical average, so the central value of a categorical column is its mode, the most frequently occurring category. Filling missing Teacher_Quality entries with "Medium" is the least-assumption choice: it says "treat unknown as typical" rather than inventing a new category.

### 4. What would happen without this step?

Any model call would crash on `NaN` values, and even if it did not, the 235 affected rows (about 3.6% of the data) would have to be deleted entirely, throwing away 235 students' worth of otherwise complete information.

## Preprocessing for machine learning (inside the pipeline)

Two further transformations were needed before modelling. Importantly, these are *not* applied to the raw dataframe; they live inside the scikit-learn `Pipeline` so they are fitted on training data only:

| Step | Applied to | Method | Reason |
|---|---|---|---|
| Imputation (again, inside pipeline) | Numerical then categorical features | `SimpleImputer(strategy="median")` / `strategy="most_frequent"` | Defense in depth: the model pipeline is safe even if new data arrives with gaps |
| Scaling | Numerical features | `StandardScaler` (mean 0, SD 1) | Puts hours (1-44), percentages (60-100) and counts (0-8) on one comparable scale |
| Encoding | Categorical features | `OneHotEncoder(handle_unknown="ignore")` | Converts each category into its own 0/1 column; `handle_unknown="ignore"` prevents crashes if an unseen category appears at prediction time |

## Train-test separation

- Split: 80% training (5,285 records) / 20% testing (1,322 records), `random_state=42` for reproducibility.
- Balance check (actual): training mean Exam_Score = 67.22, testing mean = 67.32, confirming a representative split.
- Leakage prevention: because imputation, scaling and encoding are pipeline steps, every statistic they learn (medians, modes, means, standard deviations, category lists) comes exclusively from the 5,285 training records. The 1,322 test records influence nothing until final evaluation.
