# Methodology

This document explains the complete data science methodology used in the project and the reasoning behind every methodological decision.

## Overview of the workflow

```
Data collection -> Data understanding -> Data cleaning -> Exploratory data analysis
-> Statistical analysis -> Preprocessing -> Train-test split -> Model training
-> Model evaluation -> Interactive demonstration -> Interpretation and reporting
```

## 1. Data collection

**Decision:** use the Kaggle dataset *Student Performance Factors* (lainguyn123, CC BY-SA 4.0).

**Why:** the project needed a dataset with many learning-related factors and a numeric exam score to predict. This dataset has 6,607 student records and 20 columns, mixing numerical and categorical variables, which makes it realistic for practising the full data science workflow. A public dataset was also more practical than collecting original survey data within the available time, and it can be independently verified by anyone.

**Trade-off accepted:** because the data is secondary (collected by someone else), its sampling method and representativeness are unknown. This is handled honestly in the limitations document rather than ignored.

## 2. Data understanding

Before any analysis, the notebook inspects:

- Shape: 6,607 rows x 20 columns.
- Data types: 7 numerical columns (integers) and 13 categorical columns (text).
- Missing values: 235 cells in total, concentrated in Teacher_Quality (78), Parental_Education_Level (90) and Distance_from_Home (67).
- Duplicate records: 0.
- Summary statistics for every column.

**Why inspect first:** cleaning decisions depend on knowing *where* the problems are. Imputing a column you have not profiled risks destroying real information.

## 3. Data cleaning and preprocessing

| Decision | Method | Reason |
|---|---|---|
| Duplicates | Checked with `duplicated().sum()`; result was 0, so no rows were lost | Duplicated records would double-count students and bias statistics |
| Numerical missing values | Median imputation | The median is not distorted by extreme values; with a skewed score distribution it is safer than the mean |
| Categorical missing values | Mode imputation (most frequent category) | A category cannot have a numeric average; the mode is the standard central value for categorical data |
| Feature encoding | OneHotEncoder with `handle_unknown="ignore"` inside the pipeline | Models cannot compute with text like "Low"/"Medium"; one-hot encoding turns each category into its own 0/1 column without implying a fake order |
| Feature scaling | StandardScaler on numerical features | Puts all numeric features on a comparable scale (mean 0, SD 1); helpful for distance-sensitive methods and keeps coefficients comparable |
| Train-test separation | `train_test_split(X, y, test_size=0.2, random_state=42)` | 80% of data trains the model, 20% is locked away to test it on unseen records |
| Leakage prevention | Imputers, scaler and encoder live *inside* the preprocessing pipeline and are fitted only on training data | Prevents information from the test set leaking into training (e.g. a mean computed using test rows) |

**Key methodological point:** the notebook builds the model pipelines with the `ColumnTransformer` + `Pipeline` structure, so the imputer, scaler and encoder are fitted automatically on training data only and applied to test data at prediction time. This is the correct way to avoid data leakage.

## 4. Exploratory data analysis

| Visualisation | Purpose |
|---|---|
| Histogram + KDE of Exam_Score | Show the distribution and spread of the target variable |
| Regression scatter: Hours_Studied vs Exam_Score | Test research question 1 visually and with a fitted trend |
| Regression scatter: Attendance vs Exam_Score | Test research question 2 |
| Correlation heatmap | Test research question 6 across all numerical variables at once |
| Regression scatter: Previous_Scores vs Exam_Score | Test research question 3 |
| Box plots: Tutoring, Access_to_Resources, Motivation_Level vs Exam_Score | Test research questions 4 and 5 on categorical influences |

**Selection rule:** every graph added had to answer one of the research questions. No graph was generated just to increase the count.

## 5. Statistical analysis

Measures used, all computed on the cleaned dataset:

- **Mean** exam score (67.24): the arithmetic average, the typical score if all students were equalised.
- **Median** (67): the middle value, robust against outliers.
- **Mode** (67): the single most common score.
- **Standard deviation** (3.89): the typical distance of scores from the mean; a measure of spread.
- **Minimum and maximum** (55 and 101): the observed range; the maximum above 100 signals at least one data entry beyond the theoretical maximum.
- **Quartiles** (Q1 = 65, Q3 = 69): the middle 50% of students score between 65 and 69.
- **Skewness** (+1.645): the distribution has a right tail; a few students score far above the bulk.
- **Pearson correlation coefficients** (r): measure linear association from -1 to +1; used for the heatmap and the numeric rankings.

## 6. Machine learning

**Why regression:** the target, Exam_Score, is a continuous number, so this is supervised *regression*, not classification.

**Why three models:** Linear Regression (a straight-line weighted sum of features), Decision Tree (recursive splits into regions) and Random Forest (an ensemble of many trees on bootstrap samples averaging their outputs). They represent three different learning philosophies, which makes the comparison informative rather than arbitrary.

**Why the same test set:** comparing models on different data would be comparing the data, not the models. All three pipelines were fitted on the identical 5,285-record training set and evaluated on the identical 1,322-record test set.

**Evaluation metrics:**

- **MAE** = the average of absolute prediction errors. Directly interpretable: "on average, off by X marks".
- **RMSE** = the square root of the average squared error. Punishes large errors more heavily.
- **R²** = the fraction of variance in exam scores explained by the model. 0 means no better than predicting the mean; 1 means perfect.

**Baseline check:** a DummyRegressor that always predicts the training-set mean was added to the comparison. Without it, a model could look good while being no better than a naive guess. The baseline scored MAE 2.823 and R² ≈ 0, which confirms every real model added genuine value.

## 7. Interactive demonstration

The widget interface passes user values through the *same* fitted pipeline used for evaluation, guaranteeing identical preprocessing at prediction time. Predictions are labelled as experimental estimates.

## 8. Reproducibility

- `random_state=42` fixes all randomness (split, tree ties, forest bootstrapping).
- All preprocessing lives inside pipelines, so the notebook reruns cleanly end to end.
- Requirements are pinned in `requirements.txt`.
