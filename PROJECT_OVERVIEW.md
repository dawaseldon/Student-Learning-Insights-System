# PROJECT OVERVIEW: Findings and Graph Guide

**Student Learning Insights System**
*Investigating the Relationship Between Learning Habits, Educational Factors and Academic Performance Using Data Science and Machine Learning*

This document is the one-stop summary of the project: what was found, and what every graph in `results/graphs/` shows and means. Read this before the detailed files in `documentation/`, or use it as a quick reference during the presentation.

Every number below comes from the actual project run (see `results/actual_run_output.txt` and `results/model_evaluation/`). As a final quality check, the full pipeline was re-executed independently on the dataset and every reported value reproduced exactly.

---

## 1. Project in one paragraph

The project investigated how learning habits and educational factors relate to students' final examination scores, using the Kaggle *Student Performance Factors* dataset (6,607 records, 20 variables). After cleaning 235 missing cells (with no duplicates found), exploratory analysis and Pearson correlations identified **attendance** (r = 0.58) and **weekly study hours** (r = 0.45) as the strongest correlates of exam scores, while sleep duration showed no linear association (r = -0.02). Three regression models plus a mean baseline were trained on identical 80:20 splits inside leakage-safe preprocessing pipelines; **Linear Regression won on every metric** (MAE = 0.452, R² = 0.770), beating Random Forest (MAE = 1.146, R² = 0.662) and Decision Tree (MAE = 1.592, R² = 0.544). The best model powers an interactive widget that estimates an exam score from user inputs.

## 2. The data at a glance

| Property | Value |
| --- | --- |
| Records × variables | 6,607 × 20 (7 numerical, 13 categorical) |
| Target variable | `Exam_Score` (mean 67.24, median 67, mode 68, SD 3.89, range 55–101) |
| Missing values | 235 cells in 3 columns: `Teacher_Quality` 78, `Parental_Education_Level` 90, `Distance_from_Home` 67 |
| Duplicates | 0 |
| Known anomaly | One recorded score of 101 (above the 100 maximum), kept and flagged |

**Cleaning decisions.** Numerical gaps were filled with the median and categorical gaps with the mode, preserving all 6,607 records while inserting typical rather than outlier-distorted values. For modelling, imputation, scaling (StandardScaler for numeric features) and one-hot encoding (categorical features) live inside `Pipeline`/`ColumnTransformer` objects fitted on training data only, which prevents test-set information from leaking into training.

## 3. Key findings

1. **Attendance is the strongest correlate of exam score** (r = +0.58). The fitted slope is about 0.2 marks per attendance percentage point (r × SD score / SD attendance = 0.581 × 3.89 / 11.55), roughly 8 marks across the full 60–100 range.
2. **Study hours come second** (r = +0.45), worth roughly 0.25–0.3 marks per additional weekly hour.
3. **Previous scores (r = +0.18) and tutoring (r = +0.16) matter modestly.** Group means rise steadily with tutoring sessions, from 66.49 at zero sessions to 71.67 at six.
4. **Resource access and motivation show small, stepwise effects.** Mean scores rise from 66.20 (Low) to 68.09 (High) access to resources, and from 66.75 (Low) to 67.70 (High) motivation.
5. **Sleep shows essentially no linear association** (r = -0.02; means stay within 67.14–67.63 across 4–10 hours). School type (gap 0.08) and gender (gap 0.01) also show no meaningful difference.
6. **The strongest predictors are not correlated with each other** (all |r| ≤ 0.02 among predictors), so their contributions largely add up instead of overlapping.
7. **The simplest model won.** Linear Regression beat both tree models on MAE, RMSE and R². The relationships are approximately linear and additive, which favours a linear model.
8. **Overfitting is visible in the Random Forest** (train R² = 0.908 vs test R² = 0.662) and **underfitting in the shallow Decision Tree** (train 0.547 vs test 0.544). Linear Regression generalised cleanly (train 0.717 vs test 0.770).
9. **Feature importances agree with the correlations.** In the Random Forest, attendance (0.396) and study hours (0.248) jointly carry about 64% of the predictive information.
10. **The model's realistic ceiling is about 76 marks.** Because almost all scores cluster in the high 60s, the model predicts the cluster well (MAE ≈ 0.45) but cannot foresee the rare high outliers (80–101).

**Model comparison (test set, n = 1,322):**

| Model | MAE | RMSE | R² | Train R² |
| --- | --- | --- | --- | --- |
| Baseline (predict the mean) | 2.823 | 3.761 | -0.001 | - |
| **Linear Regression (best)** | **0.452** | **1.804** | **0.770** | 0.717 |
| Decision Tree (depth 5) | 1.592 | 2.538 | 0.544 | 0.547 |
| Random Forest (100 trees, depth 10) | 1.146 | 2.185 | 0.662 | 0.908 |

**Research questions mapped to evidence:** RQ1 → Figure 2; RQ2 → Figure 3; RQ3 → Figure 5; RQ4 → Figures 6 and 7; RQ5 → Figure 4 (heatmap) and section 5 of `results/actual_run_output.txt`; RQ6 → Figure 4; RQ7 → Table above and Figure 9; RQ8 → Table above (Linear Regression) with Figures 9–12.

## 4. Graph-by-graph guide

Each entry states which code produced the graph, what it shows, and how to read it.

### Figure 1 — `01_exam_score_distribution.png` (Histogram + KDE of Exam_Score)
*Code:* `sns.histplot(clean_df["Exam_Score"], bins=20, kde=True)`.
*Axes:* x = examination score (55–101), y = number of records.
*What it shows:* Scores are tightly packed between roughly 63 and 73, peaking just below 70 (the tallest bin holds about 1,570 records), with a long, thin right tail stretching to 101. Skewness is +1.645 (Fisher–Pearson moment skewness, inflated by the rare very high scores).
*What it means:* A typical student scores in the high 60s; high outliers are rare. The right skew explains why the mean (67.24) sits slightly above the median (67), and it foreshadows the model's difficulty with rare high scorers (Figure 10).
*Reading note:* The KDE curve is only a smooth guide; the isolated bumps far right are the handful of extreme scores, not a real second group.

### Figure 2 — `02_hours_vs_exam_score.png` (Regression scatter: Hours_Studied vs Exam_Score)
*Code:* `sns.regplot(data=clean_df, x="Hours_Studied", y="Exam_Score")`.
*Axes:* x = weekly study hours (1–44), y = exam score.
*What it shows:* An upward trend line from about 62 marks at 1 hour to about 74 at 44 hours, with dense vertical bands (hours are whole numbers) and wide scatter at every level.
*What it means:* More study is associated with higher scores (r = 0.445, roughly 0.25–0.3 marks per weekly hour), but the wide scatter shows study hours alone explain only part of the story. The rare scores above 80 sit far above the line, reinforcing the ceiling effect seen in Figure 1.

### Figure 3 — `03_attendance_vs_exam_score.png` (Regression scatter: Attendance vs Exam_Score)
*Code:* `sns.regplot(data=clean_df, x="Attendance", y="Exam_Score")`.
*Axes:* x = attendance percentage (60–100), y = exam score.
*What it shows:* A clear upward trend from about 63 marks at 60% attendance to about 71 at 100%, the steepest and most consistent trend in the project (r = 0.581, fitted slope roughly 0.2 marks per attendance point, about 8 marks across the range).
*What it means:* Attendance is the single strongest linear correlate of exam performance in this dataset. The high-scoring outliers are also concentrated at high attendance, which is consistent with attendance acting as an enabling condition.

### Figure 4 — `04_correlation_heatmap.png` (Correlation matrix of the 7 numerical variables)
*Code:* `clean_df.select_dtypes(include=np.number).corr()` plotted with `sns.heatmap(annot=True, cmap="coolwarm", fmt=".2f")`.
*What it shows:* The `Exam_Score` row reads: Attendance 0.58, Hours_Studied 0.45, Previous_Scores 0.18, Tutoring_Sessions 0.16, Physical_Activity 0.03, Sleep_Hours -0.02. All predictor-vs-predictor cells are near zero (|r| ≤ 0.02).
*What it means:* Answers RQ5 and RQ6 directly: sleep is not linearly related to scores, and the two strongest predictors (attendance, study hours) are essentially independent of each other, so each adds its own information. This underpins the Linear Regression result in section 3.
*Reading note:* Correlation measures only linear, pairwise relationships; the categorical factors (resources, motivation, parental involvement) are captured separately in Figures 6–8.

### Figure 5 — `05_previous_scores_vs_exam_score.png` (Regression scatter: Previous_Scores vs Exam_Score)
*Code:* `sns.regplot(data=clean_df, x="Previous_Scores", y="Exam_Score")`.
*What it shows:* A nearly flat line, rising only from about 66 to 69 across the full 50–100 range of previous scores (r = 0.175).
*What it means:* Past performance is a surprisingly weak guide to this exam, which answers RQ3: prior achievement matters less than current habits (attendance and study) in this dataset.

### Figure 6 — `06_tutoring_vs_exam_score.png` (Box plot: Exam_Score by Tutoring_Sessions)
*Code:* box plot of `Exam_Score` grouped by `Tutoring_Sessions` (0–8 sessions per month).
*What it shows:* Median boxes creep upward from 66.49 (0 sessions) to 71.67 (6 sessions), then fall back at 7 (69.86) and 8 (69.00). All boxes overlap heavily, with many high outliers above 75.
*What it means:* Tutoring shows a modest positive trend (answers part of RQ4), but the drop at 7–8 sessions is driven by very few students (rare categories produce unstable averages, a limitation also noted in the FINAL_REPORT). The heavy overlap means tutoring alone rarely changes a score dramatically.

### Figure 7 — `07_resources_vs_exam_score.png` (Box plot: Exam_Score by Access_to_Resources)
*Code:* box plot of `Exam_Score` grouped by `Access_to_Resources` (Low/Medium/High).
*What it shows:* Group means step upward: 66.20 (Low), 67.13 (Medium), 68.09 (High). Medians shift up with each level.
*What it means:* Access to resources is associated with a small but consistent advantage (about 2 marks from Low to High), completing RQ4. The effect is much smaller than attendance or study hours.

### Figure 8 — `08_motivation_vs_exam_score.png` (Box plot: Exam_Score by Motivation_Level)
*Code:* box plot of `Exam_Score` grouped by `Motivation_Level` (Low/Medium/High).
*What it shows:* Group means of 66.75 (Low), 67.33 (Medium), 67.70 (High) with almost entirely overlapping boxes.
*What it means:* Motivation shows the weakest of the categorical patterns, less than one mark from Low to High. It supports the project's theme: claimed drivers like motivation matter less in this data than attendance and study time.

### Figure 9 — `09_model_comparison_mae.png` (Bar chart of model MAE)
*Code:* `sns.barplot(data=results_df, x="Model", y="MAE")` over the three trained models.
*What it shows:* Linear Regression ≈ 0.45, Random Forest ≈ 1.15, Decision Tree ≈ 1.59.
*What it means:* On the untouched test set the linear model's average error is under half a mark, roughly a third of the Decision Tree's. Lower MAE is better; this is the visual headline for RQ8.

### Figure 10 — `10_predicted_vs_actual.png` (Predicted vs Actual, best model)
*Code:* scatter of test-set predictions against actual scores with a dashed 45-degree reference line.
*What it shows:* Points hug the diagonal tightly between 55 and about 76. Above that, the model under-predicts: actual scores of 80–101 receive predictions near 60–73.
*What it means:* The model is excellent for the common score range but cannot predict rare outliers, because nothing in the features reliably separates them. This is the honest limit of the 0.770 R² and connects directly to the anomaly discussion (score of 101).

### Figure 11 — `11_residuals.png` (Residual distribution, best model)
*Code:* histogram + KDE of actual minus predicted score on the test set.
*What it shows:* A very tall spike at zero (over 1,000 test records within ±1 mark) and a long, thin right tail reaching out to about 28.
*What it means:* For nearly all students the error is under one mark; the tail is the small group of exceptional scores the model misses (same story as Figure 10). The symmetric spike with a one-sided tail is typical of a good model facing rare outliers.

### Figure 12 — `12_feature_importance.png` (Random Forest feature importances, Top 12)
*Code:* `feature_importances_` from the Random Forest, one-hot features grouped, top 12 plotted.
*What it shows:* Attendance 0.396 and Hours_Studied 0.248 dominate; Previous_Scores follows at 0.080, then tutoring, sleep and physical activity around 0.02–0.03, with all categorical one-hot features below 0.02.
*What it means:* An independent, non-linear check on the correlation analysis: both methods rank attendance first and study hours second, jointly about 64% of predictive information. Agreement between two very different methods strengthens confidence in the finding.

## 5. Interactive prediction demonstration

The final notebook section builds an ipywidgets interface: numeric boxes for the 7 numerical features and dropdowns for the 13 categorical features, pre-filled with median/mode values. Pressing **Predict Exam Score** passes the values through the same fitted pipeline and prints the estimated score, labelled as an experimental estimate rather than a real assessment. Example run (20 study hours, 80% attendance, 7 hours sleep, 75 previous score, 1 tutoring session, 3 hours physical activity, modal categories): the Linear Regression model estimated **67.03**.

## 6. Limitations in brief

- **Association, not causation.** All findings are correlations in observational data; controlled studies would be needed to prove causes.
- **Unknown sampling.** The dataset's origin is undocumented, so generalisation to other schools or countries is untested.
- **Measurement limits.** Coarse Low/Medium/High categories and the anomalous 101 score limit precision; rare tutoring categories (7–8 sessions) give unstable averages.
- **Unexplained variance.** About 23% of score variation remains outside the model, presumably reflecting factors the dataset does not contain.
- **Ethical scope.** The model must never be used to rank, stream or evaluate real students; it estimates a dataset average and could inherit socioeconomic bias through features such as family income.

## 7. Where to look next

| Question | File |
| --- | --- |
| Full methods and cleaning rationale | `documentation/methodology.md`, `documentation/data_cleaning.md` |
| Complete EDA write-up | `documentation/exploratory_data_analysis.md` |
| Machine learning details | `documentation/machine_learning.md` |
| Ethics and limits in full | `documentation/limitations_and_ethics.md` |
| Raw proof of every number | `results/actual_run_output.txt`, `results/model_evaluation/` |
| Full narrative report | `FINAL_REPORT.md` |
