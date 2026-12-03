# Machine Learning Report

## What regression is and why it is the right tool

Regression is supervised learning that predicts a **continuous number**. The target here, `Exam_Score`, is a mark on a numeric scale (55-101 in this data), so this is a regression problem. Classification would be the wrong tool because it predicts categories, not numeric values.

All three models are **supervised**: they learn from 5,285 training records where both the features and the actual exam score are known, then are judged on 1,322 test records whose scores the model never saw during training.

## The train-test split

`train_test_split(X, y, test_size=0.2, random_state=42)` shuffled the 6,607 records and held back 20% (1,322) for testing. Actual balance check: training mean score 67.22 vs testing mean 67.32, so the split is representative. `random_state=42` fixes the shuffling so anyone rerunning the notebook gets the identical split.

**Why the same test data must be used for every model:** if each model were scored on different records, differences in scores could come from the data, not the models. Identical splits make the comparison fair.

## The preprocessing pipeline

Each model is wrapped in a scikit-learn `Pipeline`:

```
ColumnTransformer
  numeric:    SimpleImputer(median) -> StandardScaler
  categorical: SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown="ignore")
model: LinearRegression / DecisionTreeRegressor / RandomForestRegressor
```

- **Why scaling:** numeric features arrive on wildly different ranges (hours 1-44, percentages 60-100, counts 0-8). StandardScaler puts them all on mean 0 / SD 1 so no feature dominates purely by having bigger numbers.
- **Why one-hot encoding:** the models can only do arithmetic on numbers. One-hot encoding turns each category ("Low", "Medium", "High") into its own 0/1 column without pretending there is a numeric order.
- **Why pipelines prevent leakage:** the imputer's medians/modes, the scaler's means and standard deviations, and the encoder's category lists are all learned from training data only, then merely *applied* to the test set. Test information never influences training.

## The three algorithms

### Linear Regression
Fits the equation `Exam_Score = intercept + w1·Attendance + w2·Hours_Studied + ... + wn·Feature_n` by finding the weights that minimise squared errors. Strengths: fast, interpretable coefficients, no hyperparameters to overfit. Weakness: can only capture straight-line, additive relationships.

### Decision Tree (max_depth = 5)
Recursively splits the data with questions like "Attendance <= 84.5?" until leaves hold small groups, then predicts each leaf's average score. Strengths: captures non-linear patterns, fully interpretable as a flowchart. Weakness: a single deep tree memorises noise; here it is capped at depth 5 to control that, which caused underfitting instead.

### Random Forest (100 trees, max_depth = 10)
An **ensemble**: each tree is trained on a random bootstrap sample of the data (sampling with replacement) and sees a random subset of features at each split; the forest averages all 100 trees' predictions. Averaging reduces the variance that ruins single trees, so it usually beats a lone Decision Tree. Weakness: less interpretable and, as seen below, prone to overfitting when its trees are grown deep enough (max_depth 10).

## Model evaluation metrics

| Metric | Formula | Meaning | Interpretation guide |
|---|---|---|---|
| MAE | (1/n) Σ \|actual − predicted\| | Average error, ignoring sign | "On average the model is off by this many marks" |
| RMSE | √( (1/n) Σ (actual − predicted)² ) | Square-root of mean squared error | Like MAE but large errors are punished harder; always ≥ MAE |
| R² | 1 − (SS_res / SS_tot) | Fraction of score variance the model explains | 0 = no better than predicting the mean; 1 = perfect; can be negative |

## Actual results (test set, n = 1,322)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (predict the training mean) | 2.823 | 3.761 | -0.001 |
| **Linear Regression** | **0.452** | **1.804** | **0.770** |
| Decision Tree | 1.592 | 2.538 | 0.544 |
| Random Forest | 1.146 | 2.185 | 0.662 |

![Comparison of machine learning models](../results/graphs/09_model_comparison_mae.png)

**Figure 9. Mean absolute error by model (lower is better).** Linear Regression's bar is by far the shortest.

![Predicted vs actual exam scores](../results/graphs/10_predicted_vs_actual.png)

**Figure 10. Predicted vs actual scores for Linear Regression.** Points hug the dashed 45-degree line (perfect prediction) closely, with visible spread only for the rare high-scoring students.

![Residual distribution](../results/graphs/11_residuals.png)

**Figure 11. Residuals (actual minus predicted) for Linear Regression.** The errors are centred on zero and roughly symmetric, which indicates the model is not systematically biased upward or downward.

## Which model performed best and why

**Linear Regression, on every metric.** Why this is the *right* answer, not just the observed one:

1. The EDA showed correlations that are approximately linear and additive (each feature shifts the score by a roughly constant amount), which is exactly the structure linear regression models.
2. The train vs test comparison proves it: Linear Regression's test R² (0.770) actually *exceeds* its train R² (0.717), meaning it generalised perfectly without memorising.
3. The Random Forest overfit: train R² 0.908 vs test R² 0.662. Its 100 trees at depth 10 learned training-set noise that did not transfer.
4. The Decision Tree underfit: train R² 0.547 ≈ test R² 0.544, too shallow to capture even the real structure.
5. The baseline (MAE 2.823, R² ≈ 0) confirms all three models beat a naive mean guess, and by how much.

## Feature importance (Random Forest, supporting evidence)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Attendance | 0.396 |
| 2 | Hours_Studied | 0.248 |
| 3 | Previous_Scores | 0.080 |
| 4 | Tutoring_Sessions | 0.029 |
| 5 | Sleep_Hours | 0.023 |
| 6 | Physical_Activity | 0.023 |

![Random Forest feature importances](../results/graphs/12_feature_importance.png)

**Figure 12.** The Random Forest independently agrees with the correlation analysis: attendance and study hours carry ~64% of the predictive information; sleep and physical activity are near-irrelevant.

## Honest weaknesses of the models

- The R² of 0.770 is strong but not 1.0: about 23% of score variation is unexplained, probably factors not in the dataset (teaching quality experienced by the individual student, exam difficulty, personal circumstances).
- The dataset contains an anomalous score of 101, which slightly distorts any error metrics near the top end.
- Random Forest's overfitting shows hyperparameters matter: with unlimited depth it would have overfit more; with the right search, it might close the gap.
- All models are only as representative as the (unknown-origin) dataset. Performance on students from a different school system is untested.
