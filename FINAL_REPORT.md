# FINAL REPORT

## Investigating the Relationship Between Learning Habits, Educational Factors and Academic Performance Using Data Science and Machine Learning

*Student Learning Insights System - Grade 11 Technology Final Assessment*

---

## Abstract

This project investigated the relationships between learning habits, educational factors and academic performance using the Kaggle *Student Performance Factors* dataset (6,607 student records, 20 variables). After cleaning (median/mode imputation of 235 missing cells; zero duplicates found), exploratory analysis and Pearson correlation established that attendance (r = 0.58) and weekly study hours (r = 0.45) were the strongest correlates of examination scores, while sleep duration showed no linear association (r = -0.02). Three supervised regression models, plus a mean baseline, were trained on identical 80:20 splits inside leakage-safe preprocessing pipelines. Linear Regression performed best on the untouched test set of 1,322 records (MAE = 0.452, RMSE = 1.804, R² = 0.770), outperforming Random Forest (MAE = 1.146, R² = 0.662) and Decision Tree (MAE = 1.592, R² = 0.544). Train-test comparisons identified overfitting in the Random Forest and underfitting in the shallow Decision Tree. The best model was deployed in an interactive widget demonstration. Findings are associations in observational data and must not be used to judge individual students.

## 1. Introduction

### 1.1 Background and motivation

Examination results are routinely explained by study hours alone, yet students with similar study time achieve very different scores. Attendance patterns, sleep schedules, motivation, resource access, tutoring and previous performance all plausibly matter, but school-level discussion of these factors usually runs on assumption. This project applies the data science workflow to real educational data to replace assumption with measured evidence, and then tests whether machine learning can estimate examination scores from the available factors.

### 1.2 Research aim

To investigate the relationships between learning habits, educational factors and academic performance using data science techniques, and to evaluate the ability of machine learning models to estimate examination scores.

### 1.3 Research questions

1. Is there an association between study hours and examination scores?
2. How does attendance relate to academic performance?
3. What relationship exists between previous academic scores and examination scores?
4. How are access to educational resources and tutoring associated with examination performance?
5. Is sleep duration associated with examination scores?
6. Which numerical variables demonstrate the strongest correlations with examination scores?
7. How accurately can machine learning models estimate examination scores using the available dataset?
8. Which machine learning model demonstrates the strongest predictive performance?

## 2. Data

### 2.1 Source

The dataset is *Student Performance Factors* (lainguyn123, Kaggle, CC BY-SA 4.0), containing 6,607 student records and 20 columns: 19 predictor variables and the target `Exam_Score`. It combines academic behaviour (Hours_Studied, Attendance, Previous_Scores, Tutoring_Sessions), lifestyle (Sleep_Hours, Physical_Activity), family context (Parental_Involvement, Family_Income, Parental_Education_Level), school environment (Teacher_Quality, School_Type, Access_to_Resources, Peer_Influence, Distance_from_Home) and personal factors (Motivation_Level, Internet_Access, Learning_Disabilities, Gender, Extracurricular_Activities). A full data dictionary with actual counts and ranges appears in `documentation/data_dictionary.md`.

### 2.2 Data quality

Inspection found 235 missing cells concentrated in three categorical columns (Teacher_Quality 78, Parental_Education_Level 90, Distance_from_Home 67) and zero duplicate records. One recorded exam score (101) exceeds the theoretical maximum of 100 and is treated as a known data anomaly.

## 3. Methodology

### 3.1 Cleaning and preprocessing

Missing numerical values were median-imputed and missing categorical values were mode-imputed, preserving all 6,607 records while inserting typical rather than outlier-distorted values. For modelling, all transformations were placed inside scikit-learn `Pipeline` and `ColumnTransformer` objects: numerical features received median imputation and `StandardScaler` scaling (mean 0, SD 1); categorical features received mode imputation and `OneHotEncoder` encoding with `handle_unknown="ignore"`. Because these transformers are fitted on training data only, no test-set information can leak into training.

### 3.2 Exploratory and statistical analysis

Analysis used descriptive statistics (mean, median, mode, standard deviation, quartiles, skewness), a histogram with kernel density estimate, regression scatter plots, box plots by category, and a Pearson correlation heatmap of the numerical variables.

### 3.3 Machine learning

The data was split 80:20 (5,285 training / 1,322 test records; `random_state=42`; training mean 67.22 vs test mean 67.32 confirmed representativeness). Three algorithms were trained: Linear Regression, Decision Tree (max_depth = 5) and Random Forest (100 trees, max_depth = 10), alongside a DummyRegressor baseline that always predicts the training mean. All models were fitted and evaluated on identical splits. Evaluation used MAE, RMSE and R², and overfitting was checked by comparing train and test R².

## 4. Results

### 4.1 Descriptive statistics

Examination scores averaged 67.24 (median 67, SD 3.89, range 55-101, Q1 65, Q3 69, skewness +1.645). Most students cluster within a four-mark band in the high 60s, with a long right tail of high scorers (Figure 1).

### 4.2 Correlational findings (RQ1-RQ6)

| Variable | Pearson r with Exam_Score |
|---|---|
| Attendance | +0.581 |
| Hours_Studied | +0.445 |
| Previous_Scores | +0.175 |
| Tutoring_Sessions | +0.157 |
| Physical_Activity | +0.028 |
| Sleep_Hours | -0.017 |

The regression scatters (Figures 2, 3, 5) show upward trends for study hours (about 0.25-0.3 marks per weekly hour) and attendance (about 5-6 marks across the range), and a weak trend for previous scores. Group means rose with access to resources (66.20 Low to 68.09 High) and tutoring sessions (66.49 at zero to 71.67 at six sessions), and modestly with motivation (66.75 to 67.70). Sleep hours, school type (difference 0.08) and gender (difference 0.01) showed no meaningful association. Predictor variables were essentially uncorrelated with each other (all |r| <= 0.02), indicating little multicollinearity. All of these are associations, not causal effects.

### 4.3 Model performance (RQ7 and RQ8)

**Table 1. Test-set evaluation (n = 1,322).**

| Model | MAE | RMSE | R² | Train R² |
|---|---|---|---|---|
| Baseline (mean) | 2.823 | 3.761 | -0.001 | - |
| **Linear Regression** | **0.452** | **1.804** | **0.770** | 0.717 |
| Decision Tree | 1.592 | 2.538 | 0.544 | 0.547 |
| Random Forest | 1.146 | 2.185 | 0.662 | 0.908 |

Linear Regression was the strongest model on every metric (Figures 9-11). Its test R² slightly exceeding its train R² indicates clean generalisation. The Random Forest overfit (train 0.908 vs test 0.662) and the shallow Decision Tree underfit (0.547 vs 0.544). The baseline confirms all real models add substantial value over a naive guess. Random Forest feature importances independently agreed with the correlation analysis: attendance (0.396) and study hours (0.248) dominate, jointly carrying about 64% of predictive information (Figure 12).

### 4.4 Interactive demonstration

The widget interface (numeric boxes and category dropdowns pre-filled with median/mode values) passes user input through the same fitted pipeline. A representative example (20 study hours, 80% attendance, 7 hours sleep, 75 previous score, 1 tutoring session, 3 hours activity, modal categories) returned an estimated score of 67.03 from Linear Regression. The output is explicitly labelled an experimental estimate.

## 5. Discussion

### 5.1 Interpretation

The central empirical finding is that attendance and study hours dominate examination performance in this dataset, jointly explaining most of the predictable variance, while widely blamed factors such as sleep show no measurable linear effect. The model comparison finding is equally instructive: the simplest algorithm won because the underlying relationships are approximately linear and additive, and because the complex models either memorised noise (Random Forest) or were constrained too tightly (Decision Tree). The strong R² (0.770) with only a handful of dominant features also explains why a transparent linear model is preferable here both statistically and ethically.

### 5.2 Limitations

The data's origin and sampling are unknown, so generalisation beyond this dataset is untested. The design is observational: no causal claims are possible. The anomalous score of 101 and the coarse Low/Medium/High categories limit measurement precision, and rare categories (7-8 tutoring sessions) produce unstable group averages. About 23% of score variance remains unexplained, presumably reflecting factors absent from the data.

### 5.3 Ethical considerations

The model must not be used to rank, stream or evaluate real students. It estimates a dataset average, can inherit socioeconomic bias through features such as family income, and could produce self-fulfilling expectations if applied to individuals. Its appropriate uses are description, workflow demonstration and prompting further questions about attendance and support structures.

## 6. Conclusion

The project achieved all eight research objectives. Examination performance in this dataset is most strongly associated with attendance (r = 0.58) and study hours (r = 0.45); previous scores and tutoring contribute modestly; sleep, school type and gender contribute essentially nothing. A leakage-safe linear regression model estimates scores to within roughly half a mark on average (MAE 0.452, R² = 0.770) and outperformed both tree-based alternatives on identical test data. Future work should address outlier validation, cross-validated hyperparameter tuning, feature-sensitivity analysis and genuine out-of-sample testing. The most valuable outcome of the project is methodological: complex models are not automatically better, and the evidence, not intuition, must choose the model.

## References

1. lainguyn123. (2024). *Student Performance Factors* [Data set]. Kaggle. https://www.kaggle.com/datasets/lainguyn123/student-performance-factors (CC BY-SA 4.0)
2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
3. McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*.
4. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90-95.
5. Waskom, M. (2021). Seaborn: statistical data visualization. *Journal of Open Source Software*, 6(60), 3021.

*All numerical values in this report were computed from the dataset by the project notebook; the full run output is preserved in `results/actual_run_output.txt`.*
