# Data Science Methodology: From Raw Data to Evaluated Models

*(This version of the methodology document records the actual implementation, so that everything here can be traced to a specific notebook cell.)*

## Pipeline overview

| Stage | Notebook implementation | Key actual values |
|---|---|---|
| Data collection | `pd.read_csv("/content/StudentPerformanceFactors.csv")` | 6,607 rows x 20 columns |
| Data understanding | `dtypes`, `isnull().sum()`, `describe()`, `duplicated().sum()` | 235 missing cells; 0 duplicates |
| Cleaning | `fillna(median)` numeric / `fillna(mode)` categorical; `drop_duplicates()` | 0 missing after cleaning; shape unchanged (no dupes) |
| EDA | `sns.histplot`, `sns.regplot` x2, `sns.heatmap` on `.corr()` | r: Attendance 0.58, Hours 0.45 |
| Extended EDA | box plots + `groupby` means | Resources 66.20→68.09 |
| Splitting | `train_test_split(X, y, test_size=0.2, random_state=42)` | 5,285 / 1,322 |
| Preprocessing | `ColumnTransformer` + two `Pipeline`s (impute→scale, impute→encode) | fitted on train only |
| Training | 3 regressors in pipelines, `random_state=42` | + DummyRegressor baseline |
| Evaluation | `mean_absolute_error`, `mean_squared_error`, `r2_score` | Table in machine_learning.md |
| Demonstration | ipywidgets `FloatText`/`Dropdown` → `best_model.predict(sample)` | demo result 67.03 |

## Stage 1: Data collection

The dataset was downloaded from Kaggle and loaded into Colab's `/content/` workspace. **Reasoning:** a public dataset with a documented licence makes the project verifiable and reproducible by any examiner, and its 6,607 records give the 80:20 split enough data in both halves (thousands for training, over a thousand for stable evaluation).

## Stage 2: Data understanding

Every profiling command ran before any cleaning. **Reasoning:** imputation strategy depends on the column profile; treating a column you have not inspected risks replacing informative gaps with meaningless constants. The inspection established exactly which columns had gaps (three categorical ones) and how many records existed, which determined every later decision.

## Stage 3: Cleaning decisions

1. **Duplicates** were checked (result 0) and dropped conditionally. Duplicates would overweight some students in both statistics and training.
2. **Median imputation** for numerical columns. The median is robust: extreme values (like the 101 score) drag the mean but not the median, so the imputed value stays "typical".
3. **Mode imputation** for categorical columns. Categories have no numeric centre; the mode is the least-assumption fill.
4. Rows were *not* deleted: 235 rows of otherwise-complete data is too costly to discard for a fix that a single fill value handles.

## Stage 4: Preprocessing inside pipelines

The `ColumnTransformer` routes each column type to its own sub-pipeline. This design has three benefits, each with a reason:

- **Consistency:** the exact same fitted transformations apply at training, testing and demo time.
- **Leakage prevention:** transformers learn their statistics from training data only. A scaler fitted on all data would leak test-set means/SDs into training and inflate results artificially.
- **Safety at prediction time:** `OneHotEncoder(handle_unknown="ignore")` means an unseen category in future data produces zeros instead of a crash.

## Stage 5: The train-test split

80:20 is the conventional balance: enough training data for the models to learn 19 features, enough test records (1,322) for stable error estimates. `random_state=42` makes the split reproducible. The split happens *before* any model fitting, and the balance check (train mean 67.22 vs test mean 67.32) confirmed both halves represent the same population.

## Stage 6: Model training

Three algorithms were chosen to span three learning philosophies:

| Model | Learning approach | Hyperparameters set | Why these values |
|---|---|---|---|
| Linear Regression | Weighted linear sum, least squares | none | No hyperparameters; nothing to tune |
| Decision Tree | Recursive axis-aligned splits | max_depth = 5 | Caps complexity to limit overfitting |
| Random Forest | Bootstrap-aggregated (bagged) tree ensemble | n_estimators = 100, max_depth = 10 | 100 trees average out variance; depth 10 allows more detail than the lone tree |

All models trained on the identical pipeline and split, so any performance difference is attributable to the algorithm, not the data.

## Stage 7: Evaluation

- **MAE** for direct interpretability (average marks off).
- **RMSE** to penalise large mistakes, computed as `np.sqrt(mean_squared_error(...))`.
- **R²** for explained variance.
- **A mean baseline** (DummyRegressor) to establish the floor. A model can only be claimed as "good" relative to something; the baseline (MAE 2.823, R² ≈ 0) is that something.
- **Train vs test R²** for overfitting/underfitting diagnosis:
  - Linear Regression: 0.717 train / 0.770 test → generalises cleanly.
  - Decision Tree: 0.547 / 0.544 → underfits (too simple for the data).
  - Random Forest: 0.908 / 0.662 → overfits (memorised training noise).

## Stage 8: Interactive demonstration

The widget builds a one-row DataFrame matching the training schema exactly and calls `best_model.predict(sample)`. Because `best_model` is the full pipeline, the demo performs identical imputation, scaling and encoding before the model sees the values. The prediction is labelled experimental.

## Stage 9: Interpretation

Findings were written to distinguish association from causation, negative results were reported alongside positive ones, and every claim in the reports traces to a number in `results/actual_run_output.txt`.
