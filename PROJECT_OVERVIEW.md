# Student Learning Insights System - Project Overview

**Investigating the Relationship Between Learning Habits, Educational Factors and Academic Performance Using Data Science and Machine Learning**

Grade 11 Technology Final Assessment | Dawa Nangsel Seldon

*This single file summarises the whole project. Detailed write-ups live in the `documentation/` folder: see the file list at the bottom.*

---

## 1. What this project is about

Examination results are usually explained by study hours alone, but students with similar study time get very different scores. This project used data science to find out which factors are actually connected to exam performance, and then tested whether machine learning can estimate a student's score from them.

**Dataset:** *Student Performance Factors* from Kaggle (CC BY-SA 4.0 licence), 6,607 student records, 20 columns (7 numerical, 13 categorical). Target variable: `Exam_Score`.

**Research questions:** (1) study hours vs scores, (2) attendance vs scores, (3) previous scores vs scores, (4) resources and tutoring vs scores, (5) sleep vs scores, (6) strongest correlations overall, (7) how accurately can ML predict scores, (8) which model predicts best.

---

## 2. How I did it (workflow)

1. **Inspect:** loaded the CSV, checked types, missing values, duplicates.
2. **Clean:** filled 235 missing cells (median for numerical, mode for categorical); zero duplicates found.
3. **Explore:** histograms, scatter plots with trend lines, box plots, correlation heatmap.
4. **Model:** 80:20 train-test split (5,285 train / 1,322 test), preprocessing pipelines inside scikit-learn to prevent data leakage, three regression models.
5. **Evaluate:** MAE, RMSE and R² on the untouched test set, plus a baseline model.
6. **Demonstrate:** interactive widget tool that predicts a score from user inputs.

---

## 3. Key numbers at a glance

| Measure | Value |
|---|---|
| Average exam score | 67.24 (median 67, SD 3.89, range 55-101) |
| Missing values handled | 235 cells in 3 columns |
| Training / testing records | 5,285 / 1,322 |
| Best model | Linear Regression |
| Best model's average error | 0.452 marks (MAE) |
| Score variation explained | 77% (R² = 0.770) |

---

## 4. Findings from the data analysis

### Finding 1: Most students score in a narrow band, with a few very high scorers

The histogram shows scores packed tightly between 65 and 69, with a long thin tail on the right (skewness +1.645). One recorded score of 101 is impossible and was flagged as a data anomaly.

![Distribution of examination scores](results/graphs/01_exam_score_distribution.png)

### Finding 2: Attendance is the strongest single factor (r = 0.58)

Scores rise steadily with attendance, about 5-6 marks across the attendance range. Students below 70% attendance cluster around 61-68; students above 95% often reach 75-77.

![Attendance vs exam scores](results/graphs/03_attendance_vs_exam_score.png)

### Finding 3: Study hours matter too, but leave a lot unexplained (r = 0.45)

The trend rises about 11-12 marks from 1 to 44 weekly study hours, roughly a quarter of a mark per extra hour. The wide vertical scatter shows study hours alone never decide a score.

![Study hours vs exam scores](results/graphs/02_hours_vs_exam_score.png)

### Finding 4: The full correlation ranking confirms it

The heatmap ranks every numerical factor at once: Attendance (0.58), Hours Studied (0.45), Previous Scores (0.18), Tutoring (0.16). Sleep hours (-0.02) and physical activity (0.03) have essentially no linear effect.

![Correlation heatmap](results/graphs/04_correlation_heatmap.png)

### Finding 5: Past grades and tutoring give smaller, real gains

Previous scores (r = 0.18) shift scores only slightly upward. Mean scores climb steadily with tutoring sessions, from 66.5 at zero sessions to about 70 at six, though the top groups are small and less reliable.

![Previous scores vs exam scores](results/graphs/05_previous_scores_vs_exam_score.png)

![Exam scores by tutoring sessions](results/graphs/06_tutoring_vs_exam_score.png)

### Finding 6: Resources and motivation help; sleep, school type and gender do not

Mean scores rise with access to resources (Low 66.20 → High 68.09) and with motivation (66.75 → 67.70). But sleep hours (all group means within 67.1-67.6), school type (difference 0.08) and gender (difference 0.01) show no meaningful difference. Negative results matter too: the analysis separates influential factors from irrelevant ones.

![Exam scores by access to resources](results/graphs/07_resources_vs_exam_score.png)

![Exam scores by motivation level](results/graphs/08_motivation_vs_exam_score.png)

---

## 5. Machine learning results

Three regression models were trained on identical data and scored on the same 1,322 unseen test records, alongside a baseline that always guesses the average score.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (predict mean) | 2.823 | 3.761 | -0.001 |
| **Linear Regression (best)** | **0.452** | **1.804** | **0.770** |
| Decision Tree | 1.592 | 2.538 | 0.544 |
| Random Forest | 1.146 | 2.185 | 0.662 |

**Why Linear Regression won:** its relationships in this data are mostly straight-line and additive, so the simplest model fitted best. The Random Forest overfit (train R² 0.908 vs test 0.662: it memorised noise), and the shallow Decision Tree underfit (about 0.54 on both). Every model clearly beat the baseline, so all added real value.

![Model comparison by MAE](results/graphs/09_model_comparison_mae.png)

**Prediction quality:** predicted scores sit close to the perfect-prediction line, and errors are centred on zero (no systematic bias).

![Predicted vs actual scores](results/graphs/10_predicted_vs_actual.png)

![Residual distribution](results/graphs/11_residuals.png)

**Feature importance confirms the EDA:** the Random Forest independently rates attendance (0.40) and study hours (0.25) as carrying about 64% of the predictive information.

![Random Forest feature importances](results/graphs/12_feature_importance.png)

**Interactive demonstration:** the notebook's widget panel estimates a score from any input profile (e.g. 20 study hours, 80% attendance and typical values → estimated 67.03). Every prediction is labelled an experimental estimate.

---

## 6. What this means

- Attendance and study hours dominate exam performance in this dataset; they should be the focus of any improvement effort.
- Widely blamed factors (sleep, school type, gender) made no measurable difference here.
- A simple, transparent model beat complex ones because the data's patterns are simple; complexity is not automatically better.

## 7. Honest limitations

- The dataset's origin and sampling are unknown, so results describe this dataset only, not all students (and not Bhutan specifically).
- Correlation is not causation: no factor is proven to *cause* higher scores.
- About 23% of score variation remains unexplained, and rare categories (7-8 tutoring sessions) rest on very few students.
- The model must never be used to rank or judge real students: it estimates a dataset average, can inherit socioeconomic bias, and a prediction could become self-fulfilling. Full discussion: `documentation/limitations_and_ethics.md`.

---

## 8. Where to find more

| File | Contents |
|---|---|
| `FINAL_REPORT.md` | Complete formal academic report |
| `documentation/research_questions.md` | Each research question answered with actual values |
| `documentation/methodology.md` | Full methodology and reasoning for every decision |
| `documentation/data_dictionary.md` | Every column explained with actual counts |
| `documentation/data_cleaning.md` | Cleaning decisions and missing-value treatment |
| `documentation/exploratory_data_analysis.md` | Detailed discussion of every graph |
| `documentation/machine_learning.md` | Algorithms, metrics explained, model comparison |
| `documentation/limitations_and_ethics.md` | Full limitations and ethics discussion |
| `documentation/development_journal.md` | First-person project diary |
| `notebooks/Student_Learning_Insights_System.ipynb` | The complete working code |
| `results/actual_run_output.txt` | Raw output of the full analysis run |
