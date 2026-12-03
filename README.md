# Student Learning Insights System

**Investigating the Relationship Between Learning Habits, Educational Factors and Academic Performance Using Data Science and Machine Learning**

A Grade 11 Technology Final Assessment project by Dawa Nangsel Seldon.

## Project description

This project investigates how learning habits and educational factors relate to students' final examination scores. It combines exploratory data analysis, descriptive statistics and supervised machine learning (regression) on the *Student Performance Factors* dataset (6,607 student records, 20 variables), and finishes with an interactive prediction demonstration built with Python widgets.

## Background and motivation

Examination results are influenced by more than how much a student studies. Students differ in attendance, sleep schedules, motivation, access to educational resources, tutoring opportunities and previous academic performance. I wanted to see how data science could be used to explore these relationships, identify meaningful patterns, and examine whether machine learning could estimate examination scores from available information.

## Research aim

To investigate the relationships between learning habits, educational factors and academic performance using data science techniques, and to evaluate how accurately machine learning models can estimate examination scores.

## Research questions

1. Is there an association between study hours and examination scores?
2. How does attendance relate to academic performance?
3. What relationship exists between previous academic scores and examination scores?
4. How are access to educational resources and tutoring associated with examination performance?
5. Is sleep duration associated with examination scores?
6. Which numerical variables demonstrate the strongest correlations with examination scores?
7. How accurately can machine learning models estimate examination scores using the available dataset?
8. Which machine learning model demonstrates the strongest predictive performance?

## Dataset

| Property | Value |
|---|---|
| Source | Kaggle: [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) |
| Records | 6,607 students |
| Variables | 20 (7 numerical, 13 categorical) |
| Target variable | `Exam_Score` |
| Missing values | 235 cells in 3 columns (Teacher_Quality 78, Parental_Education_Level 90, Distance_from_Home 67) |
| Duplicate records | 0 |
| License | CC BY-SA 4.0 |

The full CSV is **not** included in this repository. Download it from the Kaggle page above (free account required) and place `StudentPerformanceFactors.csv` in the project folder (or in `/content/` when using Google Colab).

## Technologies used

- Python 3
- pandas, NumPy (data handling)
- Matplotlib, Seaborn (visualisation)
- scikit-learn (preprocessing, regression models, evaluation metrics)
- ipywidgets (interactive prediction demonstration)
- Google Colab (development environment)

## Methodology summary

1. **Data collection and understanding** - loaded the CSV, inspected shapes, data types, missing values and duplicates.
2. **Data cleaning** - median imputation for numerical columns, mode imputation for categorical columns; duplicates checked and removed.
3. **Exploratory data analysis** - histogram of exam scores, regression scatter plots for study hours and attendance, correlation heatmap, plus box plots for tutoring, resource access and motivation.
4. **Statistical analysis** - mean, median, mode, standard deviation, min/max, quartiles, skewness and Pearson correlation coefficients.
5. **Machine learning** - 80:20 train-test split, preprocessing pipelines (imputation, scaling, one-hot encoding), three regression models compared on the same test set plus a mean-baseline model.
6. **Evaluation** - MAE, RMSE and R-squared on the untouched test set; overfitting check comparing train and test R-squared.
7. **Interactive demonstration** - widget-based interface that produces an estimated exam score from user inputs.

## Actual results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (predict the mean) | 2.823 | 3.761 | -0.001 |
| **Linear Regression (best)** | **0.452** | **1.804** | **0.770** |
| Decision Tree | 1.592 | 2.538 | 0.544 |
| Random Forest | 1.146 | 2.185 | 0.662 |

Key findings (actual values from the dataset):

- Exam scores average 67.24 (median 67, SD 3.89, range 55-101).
- Attendance has the strongest correlation with exam score (r = 0.58), followed by hours studied (r = 0.45), previous scores (r = 0.18) and tutoring sessions (r = 0.16). Sleep hours show essentially no linear correlation (r = -0.02).
- Linear Regression outperformed both tree-based models on every metric. The Random Forest showed clear overfitting (train R² = 0.908 vs test R² = 0.662).
- The best model estimates scores with a mean absolute error of about 0.45 points, and explains about 77% of the variation in exam scores.

## Visualisation gallery

All graphs are in `results/graphs/` and are embedded in the documentation with captions.

| File | Content |
|---|---|
| `01_exam_score_distribution.png` | Histogram and KDE of exam scores |
| `02_hours_vs_exam_score.png` | Regression scatter: study hours vs score |
| `03_attendance_vs_exam_score.png` | Regression scatter: attendance vs score |
| `04_correlation_heatmap.png` | Correlation matrix of numerical variables |
| `05_previous_scores_vs_exam_score.png` | Regression scatter: previous scores vs score |
| `06_tutoring_vs_exam_score.png` | Box plot: score by tutoring sessions |
| `07_resources_vs_exam_score.png` | Box plot: score by access to resources |
| `08_motivation_vs_exam_score.png` | Box plot: score by motivation level |
| `09_model_comparison_mae.png` | Bar chart: model MAE comparison |
| `10_predicted_vs_actual.png` | Predicted vs actual scores (best model) |
| `11_residuals.png` | Residual distribution (best model) |
| `12_feature_importance.png` | Random Forest feature importances |

## Interactive prediction demonstration

The final notebook section builds an ipywidgets interface: numeric boxes for each numerical feature and dropdown lists for each categorical feature, pre-filled with median/mode values. Pressing **Predict Exam Score** feeds the values into the best-performing pipeline and prints the estimated score. The output is labelled as an experimental estimate, not an actual student assessment. Example run (Hours = 20, Attendance = 80, Sleep = 7, Previous Scores = 75, Tutoring = 1, Physical Activity = 3, all categorical answers at their modal values): the Linear Regression model estimated **67.03**.

## Ethical considerations

The model is a statistical demonstration, not a judgement of any student. It must not be used to rank, label or make decisions about real learners. See `documentation/limitations_and_ethics.md` for the full discussion (correlation vs causation, dataset representativeness, predictive uncertainty and privacy).

## Repository structure

```
Student_Learning_Insights/
    README.md
    PROJECT_PLAN.md
    FINAL_REPORT.md
    requirements.txt
    documentation/
        research_questions.md
        methodology.md
        data_dictionary.md
        data_cleaning.md
        exploratory_data_analysis.md
        machine_learning.md
        limitations_and_ethics.md
        development_journal.md
    notebooks/
        Student_Learning_Insights_System.ipynb
    results/
        graphs/
        model_evaluation/
    presentation/
        presentation_script.pdf
        possible_teacher_questions.pdf
```

## Installation and execution

### Google Colab (recommended)

1. Download `StudentPerformanceFactors.csv` from Kaggle.
2. Upload it to the Colab workspace (`/content/`).
3. Open `notebooks/Student_Learning_Insights_System.ipynb` and run all cells in order.

### Local machine

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Student_Learning_Insights_System.ipynb
```

## Acknowledgements

- Dataset: Lai Ngyn, *Student Performance Factors*, Kaggle (CC BY-SA 4.0).
- Google Colab for free compute; the pandas, NumPy, Matplotlib, Seaborn and scikit-learn open-source communities.
