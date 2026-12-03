# Research Questions

## Research aim

To investigate the relationships between learning habits, educational factors and academic performance using data science techniques, and to evaluate the ability of machine learning models to estimate examination scores.

## Questions and how each was answered

| # | Research question | Method used | Answer (from actual results) |
|---|---|---|---|
| 1 | Is there an association between study hours and examination scores? | Regression scatter plot, Pearson correlation | Yes. Positive association, r = 0.445. Scores rise from roughly 62 to 74 across the observed study-hour range. |
| 2 | How does attendance relate to academic performance? | Regression scatter plot, Pearson correlation | The strongest single relationship found: r = 0.581, visible as a clear upward trend. |
| 3 | What relationship exists between previous academic scores and examination scores? | Correlation, regression scatter, feature importance | Weak positive: r = 0.175. Past performance helps but adds far less information than attendance or study hours. |
| 4 | How are access to educational resources and tutoring associated with examination performance? | Group means, box plots | Mean scores rise with resource access (Low 66.20, Medium 67.13, High 68.09) and with tutoring sessions (0 sessions 66.49 up to 6+ sessions ~70). |
| 5 | Is sleep duration associated with examination scores? | Correlation, group means | Essentially no linear association: r = -0.017; mean scores stay near 67 across 4-10 hours of sleep. |
| 6 | Which numerical variables demonstrate the strongest correlations with examination scores? | Correlation heatmap | Attendance (0.581), Hours_Studied (0.445), Previous_Scores (0.175), Tutoring_Sessions (0.157). Sleep_Hours (-0.017) and Physical_Activity (0.028) are negligible. |
| 7 | How accurately can machine learning models estimate examination scores? | MAE, RMSE, R² on a 1,322-record test set | Best model: MAE 0.452, RMSE 1.804, R² = 0.770. |
| 8 | Which machine learning model demonstrates the strongest predictive performance? | Identical test set comparison | Linear Regression. It beat Decision Tree (MAE 1.592) and Random Forest (MAE 1.146) on every metric. |

## Answers to the three strongest questions in detail

### Q2: Attendance

Attendance is the single most informative variable in the dataset. The scatter plot shows a steady upward band: students below 70% attendance cluster around scores of 61-68, while students above 95% attendance frequently reach 75-77. The fitted regression line rises about 5-6 score points across the attendance range. However, the wide vertical spread at every attendance level shows that attendance alone never determines a score.

### Q1: Study hours

The second strongest relationship (r = 0.445). The trend line rises roughly 11-12 points from 1 to 44 weekly study hours, about 0.25-0.3 points per extra hour. Like attendance, the vertical spread is wide: many students study 20+ hours and still score in the 60s, so study time is influential but not decisive.

### Q8: Best model

Linear Regression achieved MAE 0.452, RMSE 1.804 and R² = 0.770 on the untouched test set of 1,322 records. This is notable because the more complex models did worse: the Decision Tree underfit (train R² 0.547, test R² 0.544) and the Random Forest overfit (train R² 0.908, test R² 0.662). The relationships in this data are largely linear and additive, so the simplest model generalised best.
