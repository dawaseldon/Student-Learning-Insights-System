# Project Plan: Student Learning Insights System

## Problem identification

Examination results are usually discussed as if study hours alone decide them, yet students with similar study time get very different scores. The problem I investigated is: which measurable learning habits and educational factors are actually associated with examination performance, and how accurately can a machine learning model estimate a student's score from this information?

## Why I selected this topic

I selected this topic because it connects directly to my own experience as a student. Every factor in the dataset (study hours, attendance, sleep, tutoring, motivation) is something students and teachers talk about constantly, usually based on opinion. A data science project could replace opinion with evidence from real data. It was also a topic where I could find a large, clean, publicly available dataset, which was important given my one-day timeframe.

## Project objectives

1. Obtain, inspect and clean a real educational dataset.
2. Explore the data with descriptive statistics and visualisations.
3. Quantify the relationships between individual factors and exam scores.
4. Train and compare three regression models on identical train/test splits.
5. Evaluate the models honestly using MAE, RMSE and R².
6. Build a small interactive demonstration that turns the best model into a usable tool.
7. Document everything so the work can be reproduced and defended.

## Research questions

1. Is there an association between study hours and examination scores?
2. How does attendance relate to academic performance?
3. What relationship exists between previous academic scores and examination scores?
4. How are access to educational resources and tutoring associated with examination performance?
5. Is sleep duration associated with examination scores?
6. Which numerical variables demonstrate the strongest correlations with examination scores?
7. How accurately can machine learning models estimate examination scores using the available dataset?
8. Which machine learning model demonstrates the strongest predictive performance?

## Expected outcomes

I expected attendance and study hours to show the strongest positive associations with exam scores, and I expected a linear model to perform reasonably well because the score distribution looked fairly regular. I did not know in advance which of the three models would win, so I committed to deciding from the actual evaluation numbers rather than assumption.

## Scope

**Included:** one public dataset, descriptive statistics, correlation analysis, visualisation, three supervised regression models, and a widget-based prediction demo.

**Excluded:** collecting original survey data, causal inference (the data cannot prove what causes scores), deep learning (unnecessary for a tabular dataset of this size), and deployment as a web application.

## Tools and resources

- Google Colab (free, browser-based, no installation)
- Python: pandas, NumPy, Matplotlib, Seaborn, scikit-learn, ipywidgets
- Kaggle for the dataset
- GitHub for publishing the documentation

## Development stages

| Stage | Activity | Status |
|---|---|---|
| 1 | Problem definition and research questions | Complete |
| 2 | Dataset selection and download | Complete |
| 3 | Data inspection (types, missing values, duplicates) | Complete |
| 4 | Data cleaning and imputation | Complete |
| 5 | Descriptive statistics | Complete |
| 6 | Exploratory visualisation | Complete |
| 7 | Correlation analysis | Complete |
| 8 | Preprocessing pipeline and train-test split | Complete |
| 9 | Model training (Linear Regression, Decision Tree, Random Forest) | Complete |
| 10 | Evaluation and model comparison | Complete |
| 11 | Interactive prediction demo | Complete |
| 12 | Documentation, report and presentation preparation | Complete |

## Challenges anticipated

- Missing values in some categorical columns (they did occur: 235 cells in three columns).
- Choosing an appropriate error metric for comparison (solved by using three complementary metrics).
- Risk of accidentally comparing models on different data (solved by training all models on the identical split).
- Limited time (solved by writing the plan first and executing stages in order).

## Time management

The project was planned for a single intensive day: roughly 2 hours for setup and inspection, 3 hours for cleaning and exploratory analysis, 2 hours for machine learning and evaluation, 1 hour for the demo, and the remaining time for documentation and presentation preparation.
