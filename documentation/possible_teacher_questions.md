# Possible Teacher Questions: Complete Preparation Guide

*Student Learning Insights System - Grade 11 Technology Final Assessment*

**How to use this guide:** each question has a direct answer, the reasoning behind it, and (where useful) a short spoken version. All project numbers come from the actual notebook run and are quoted exactly.

---

## A. Project overview and motivation

**A1. Why did you choose this project?**
*Answer:* Because exam performance is usually discussed using opinions, and I wanted to test common beliefs against real data using the full data science workflow.
*Reasoning:* it connects a topic I experience daily with genuine analytical methods.
*Short version:* "I wanted to replace opinions about study habits with evidence from real data."

**A2. What problem are you investigating?**
*Answer:* Which measurable learning habits and educational factors are associated with exam scores, and how accurately machine learning can estimate those scores.
*Short version:* "Which factors actually move exam scores, and can a model predict them?"

**A3. What is the significance of this project?**
*Answer:* It shows which factors matter (attendance and study hours dominate) and which do not (sleep, school type, gender showed no measurable effect), and it demonstrates a complete, reproducible data science workflow.
*Common misconception:* thinking the model can diagnose or rank students; it cannot and should not.

**A4. What makes this a data science project?**
*Answer:* It combines the three core pillars: statistics (means, correlations), programming (Python, pandas, scikit-learn), and domain understanding (education), ending in a predictive model and a working demo.

**A5. What did you personally contribute?**
*Answer:* I selected the research questions, wrote all the notebook code, made the cleaning decisions (median/mode imputation), chose and configured the three models, interpreted every graph and metric, and built the widget demo.

## B. Dataset and data collection

**B1. Why did you choose this dataset?**
*Answer:* 6,607 records gives both training and test halves enough data; it mixes 7 numerical and 13 categorical variables, which forces realistic preprocessing; it has a clean numeric target; and its licence (CC BY-SA 4.0) allows reuse.

**B2. What is Kaggle?**
*Answer:* A public platform hosting datasets and data-science competitions, widely used for learning and benchmarking.
*Short version:* "A website that hosts thousands of free datasets."

**B3. What is secondary data?**
*Answer:* Data collected by someone else for another purpose, which I analyse rather than collect myself. The opposite is primary data, which I would gather through my own survey.
*Limitation to admit:* its sampling method is unknown.

**B4. What is an observation?**
*Answer:* One row: one student's complete record. My dataset has 6,607 observations.

**B5. What is a feature?**
*Answer:* An input variable used to predict something. I have 19 features; examples: Hours_Studied, Attendance.

**B6. What is the target variable?**
*Answer:* The output the model learns to predict: Exam_Score. "Target" because the model aims at it.

**B7. What are numerical and categorical variables?**
*Answer:* Numerical variables are measurable numbers (study hours 1-44); categorical variables are labels (School_Type: Public/Private). Numericals get scaling; categoricals get encoding.
*Simple example:* temperature is numerical; weather type is categorical.

**B8. Is the dataset representative of students in Bhutan?**
*Answer:* No, and I cannot claim it is. Its origin is undocumented, and factors like family income categories may reflect a different context. My findings describe this dataset only.

**B9. What are the limitations of the dataset?**
*Answer:* Unknown sampling, 235 missing cells, coarse Low/Medium/High categories, one impossible score (101), and no causal structure.

## C. Data cleaning

**C1. Why do datasets need cleaning?**
*Answer:* Real data arrives with gaps, errors and inconsistent formats; models either crash on missing values or learn distorted patterns.

**C2. What are missing values?**
*Answer:* Empty cells where a value should exist. Mine: 235 cells (Teacher_Quality 78, Parental_Education_Level 90, Distance_from_Home 67).

**C3. Why did you use median imputation?**
*Answer:* For numerical columns, because the median resists outliers. My exam-score distribution is right-skewed (skewness 1.645), so the mean would be pulled upward while the median stays typical.
*Example:* with scores 60, 65, 67, 68, 101, the mean (72.2) is misleading; the median (67) is typical.

**C4. What is mode imputation?**
*Answer:* Filling a missing categorical value with the most frequent category; e.g. missing Teacher_Quality became "Medium".

**C5. Why remove duplicates?**
*Answer:* Duplicates double-count students and bias statistics and training. Mine had 0, but the check is still essential hygiene.

**C6. What is data preprocessing?**
*Answer:* Everything between raw data and modelling: cleaning, imputing, encoding, scaling, splitting.

**C7. Why use OneHotEncoder?**
*Answer:* Models compute with numbers, not words. One-hot encoding turns each category into its own 0/1 column without inventing a false order.
*Misconception:* numbering categories 1, 2, 3 would falsely tell the model "High > Medium > Low" numerically; one-hot avoids that.

**C8. Why use StandardScaler?**
*Answer:* Features arrive on different ranges (hours 1-44 vs percentages 60-100); scaling puts all on mean 0, SD 1 so no feature dominates by size.

**C9. What would happen if missing values were not handled?**
*Answer:* scikit-learn models raise an error on NaN values; the alternative (dropping 235 rows) throws away real students' data.

## D. Statistics and exploratory data analysis

**D1. What is exploratory data analysis?**
*Answer:* Using summary statistics and visualisations to understand a dataset's structure before modelling; finding patterns, anomalies and relationships.

**D2. Why did you use a histogram?**
*Answer:* To see the distribution of the target: my histogram showed a tight peak at 65-70 with strong right skew.

**D3. What does a scatter plot show?**
*Answer:* The relationship between two numerical variables, one dot per observation.

**D4. What is a correlation coefficient?**
*Answer:* Pearson's r measures linear association from -1 to +1: 0 = no linear relationship, +1 = perfect positive line.

**D5. What does a positive correlation mean?**
*Answer:* Both variables rise together; attendance vs score (r = 0.58) is my example.

**D6. What does a negative correlation mean?**
*Answer:* One rises as the other falls. None of my numerical predictors had a meaningful negative correlation (Sleep_Hours: -0.02).

**D7. What does a correlation close to zero mean?**
*Answer:* No linear trend; in my data, sleep hours (r = -0.017) showed scores staying flat across 4-10 hours of sleep.

**D8. What is the difference between correlation and causation?**
*Answer:* Correlation means variables move together; causation means changing one changes the other. Attendance correlates with scores, but motivated students may both attend more and score higher. Only controlled experiments can establish causation.

**D9. What is the mean? / D10. What is the median?**
*Mean:* add all values, divide by count; my exam mean 67.24. *Median:* the middle value when sorted; 67. The median is robust to outliers.

**D11. What is standard deviation?**
*Answer:* The typical distance of values from the mean; mine is 3.89 marks, so most students score within roughly 63-71.

**D12. What does a heatmap represent?**
*Answer:* A colour-coded matrix; mine shows all pairwise correlations between the seven numerical variables at once.

**D13. How should I interpret the actual graphs in my project?**
*Answers by graph:* Figure 1 shows the tight cluster and right tail; Figure 2 shows scores rising ~0.25-0.3 marks per weekly study hour with wide scatter; Figure 3 shows the clearest trend (attendance); Figure 4 shows the correlation ranking; Figures 6-8 show rising group medians for tutoring, resources and motivation.

## E. Machine learning concepts

**E1. What is machine learning?**
*Answer:* Algorithms that learn patterns from data to make predictions, without being explicitly programmed with rules.

**E2. Why did you use supervised learning?**
*Answer:* Because my training data includes the answers (each student's actual Exam_Score); the model learns the input-output mapping.

**E3. What is regression? / E4. Why is regression appropriate here?**
*Answer:* Regression predicts a continuous number. Exam_Score is a number on a scale (55-101), not a category.

**E5. What is the difference between classification and regression?**
*Answer:* Classification predicts categories (pass/fail); regression predicts numbers (67.2). Predicting a grade letter would be classification.

**E6. What is training data? / E7. What is testing data?**
*Training:* the 5,285 records the model learns from. *Testing:* the 1,322 records held back and used only for the final honest evaluation.

**E8. Why did you use an 80:20 split?**
*Answer:* A standard balance: enough data to learn 19 features, enough test records (1,322) for stable error estimates.

**E9. What is random_state?**
*Answer:* A seed fixing randomness so results reproduce exactly; anyone rerunning my notebook gets the identical split (42).

**E10. What is a machine learning model?**
*Answer:* The fitted mathematical function that maps inputs to predictions, e.g. my weighted linear equation.

**E11. What is overfitting?**
*Answer:* Memorising training noise, which fails on new data. My Random Forest did exactly this: train R² 0.908 but test R² 0.662.

**E12. What is underfitting?**
*Answer:* Being too simple to capture real patterns. My Decision Tree: train 0.547 vs test 0.544, poor on both.

**E13. What is generalisation?**
*Answer:* Performing well on unseen data; the whole point of holding out a test set.

**E14. What is data leakage?**
*Answer:* Test-set information sneaking into training, inflating scores dishonestly. I prevented it by fitting imputers, scaler and encoder on training data only, inside pipelines.

## F. Algorithms

**F1. How does Linear Regression work?**
*Answer:* It finds the weights that minimise squared errors in `score = intercept + w1·Attendance + w2·Hours + ...`, fitting a hyperplane through the data.

**F2. What is the equation of a linear regression model?**
*Answer:* $$y = b_0 + b_1x_1 + b_2x_2 + ... + b_nx_n$$, where $$b_0$$ is the intercept and each $$b_i$$ a learned weight.

**F3. What is a coefficient?**
*Answer:* A weight showing how much the prediction changes when that feature increases by one unit, holding others fixed.

**F4. What is an intercept?**
*Answer:* The predicted value when all features are zero; the baseline of the equation.

**F5. How does a Decision Tree work?**
*Answer:* It repeatedly splits records with questions like "Attendance <= 84.5?" choosing splits that reduce prediction error, until leaves predict local averages.

**F6. What is a decision node?**
*Answer:* A point in the tree where a question splits the data.

**F7. What is a leaf node?**
*Answer:* A terminal node holding a prediction (the average score of the records that reached it).

**F8. What is max_depth?**
*Answer:* The maximum number of split levels; it controls complexity. I used 5 for the lone tree (which caused underfitting) and 10 in the forest.

**F9. How does Random Forest work?**
*Answer:* It trains 100 trees on random bootstrap samples with random feature subsets at each split, then averages their predictions.

**F10. What is an ensemble model?**
*Answer:* Many models combined so their errors cancel; the whole outperforms typical individuals.

**F11. What is bootstrap sampling?**
*Answer:* Random sampling with replacement: some rows appear multiple times, others never, making each tree see a different version of the data.

**F12. Why might Random Forest perform better than an individual Decision Tree?**
*Answer:* Averaging many decorrelated trees cancels their individual errors, reducing variance. In my project it did beat the single tree (MAE 1.146 vs 1.592) but lost to linear regression because it overfit.

**F13. What are the disadvantages of each algorithm?**
*Linear:* only captures straight-line additive patterns. *Tree:* unstable, memorises if grown deep. *Forest:* less interpretable, computationally heavier, and it overfit here (train 0.908 vs test 0.662).

## G. Model evaluation

**G1. What is MAE?**
*Answer:* The average absolute prediction error. Formula: $$(1/n)\sum|actual - predicted|$$. My best model: 0.452 marks.

**G2. What is RMSE?**
*Answer:* The square root of the average squared error; punishes big mistakes more. Mine: 1.804.

**G3. What is R²?**
*Answer:* The fraction of target variance explained by the model: 1 - (residual variation / total variation). Mine: 0.770, so 77% of score variation is explained.

**G4. What is the difference between MAE and RMSE?**
*Answer:* MAE treats all errors equally; RMSE squares errors first, so outliers dominate it. RMSE is always >= MAE (mine: 1.804 vs 0.452, showing some large individual errors).

**G5. Why is a lower MAE better?**
*Answer:* MAE is the average number of marks the prediction is off by; being wrong by less is the goal.

**G6. Can R² be negative?**
*Answer:* Yes: when a model predicts worse than simply guessing the mean. My baseline shows it: R² = -0.001.

**G7. Which model performed best in my project?**
*Answer:* Linear Regression: MAE 0.452, RMSE 1.804, R² 0.770, beating both tree models on every metric.

**G8. How do I know that it is better?**
*Answer:* All models were fitted on the identical 5,285-record training set and scored on the identical 1,322-record test set, so the comparison is fair; and it beat a mean baseline (MAE 2.823) proving genuine value.

**G9. Can a model have a good R² but still make large prediction errors?**
*Answer:* Yes: R² is an average over the whole test set; individual predictions can still be far off. My RMSE (1.804) being 4x the MAE (0.452) reveals some large individual errors even with strong R².

**G10. Why should I compare models on the same test set?**
*Answer:* Otherwise differences reflect the data, not the models. Same data, same metric, same split makes the contest fair.

## H. Code and implementation

**H1. What is pandas?**
*Answer:* Python's tabular-data library; I used it to load, inspect, clean and group my data (`read_csv`, `isnull`, `fillna`, `groupby`).

**H2. What is NumPy?**
*Answer:* Fast numerical arrays; I used `np.sqrt` for RMSE and `np.number` for column selection.

**H3-H4. Matplotlib and Seaborn?**
*Matplotlib:* the base plotting engine. *Seaborn:* builds on it with statistical charts and better defaults; I set `sns.set_theme(style="whitegrid")` once for consistent styling.

**H5. What is scikit-learn?**
*Answer:* Python's machine-learning library providing my models, preprocessing, splitting and metrics.

**H6. What is a DataFrame?**
*Answer:* pandas' two-dimensional labelled table, like a programmable spreadsheet.

**H7. What are functions?**
*Answer:* Reusable named blocks of code; I defined `predict_score(button)` for the demo button.

**H8. What are loops?**
*Answer:* Repetition structures; my `for name, model in models.items()` trains each model with identical code.

**H9. What is a pipeline?**
*Answer:* A chain of preprocessing steps plus a model acting as one object, guaranteeing identical transformations everywhere and leakage-free fitting.

**H10. What does train_test_split() do?**
*Answer:* Shuffles and divides data; mine returned 5,285 training and 1,322 test records with `random_state=42`.

**H11. What does fit() do?**
*Answer:* The learning step: the pipeline computes imputation values, scaling statistics, encoding categories, and the model's weights from training data.

**H12. What does predict() do?**
*Answer:* Applies the learned function to new data to produce scores, applying the identical preprocessing first.

**H13. What does mean_absolute_error() do?**
*Answer:* Compares predictions with actual values, averaging absolute differences; it produced my 0.452.

**H14. What does mean_squared_error() do?**
*Answer:* Averages squared errors; I took `np.sqrt()` of it for RMSE.

**H15. What does r2_score() do?**
*Answer:* Computes explained variance (0.770 for my best model).

## I. Ethics and limitations

**I1. Can this model determine whether a student is intelligent?**
*Answer:* Absolutely not. It estimates a score from a few measurable habits; intelligence, effort and potential are not captured by a regression output.

**I2. Can it predict every student's actual score?**
*Answer:* No. Average error is 0.452 marks but individual errors run higher (RMSE 1.804), and ~23% of variation is unexplained.

**I3. Can correlation prove causation?**
*Answer:* No. Observational data cannot separate "attendance improves scores" from "engaged students attend more and score higher".

**I4. Could the dataset contain bias?**
*Answer:* Yes: unknown sampling, possible reporting differences across schools, and socioeconomic features that could encode advantage.

**I5. Why should this model not be used to rank students?**
*Answer:* Rankings would turn statistical estimates into life consequences, inherit bias from family-income features, and generate self-fulfilling expectations. Educational decisions must stay with humans.

**I6. What would you improve if you had more time?**
*Answer:* Outlier validation, cross-validated hyperparameter tuning, retraining without Previous_Scores, and testing on genuinely external data.

**I7. How could this project be used responsibly?**
*Answer:* For describing associations, demonstrating the workflow, and prompting questions about attendance and support; never for judging individuals.

## J. Challenging extension questions

**J1. What would happen if you removed Previous_Scores from the model?**
*Answer:* Performance would likely drop only slightly: its correlation is 0.175 and Random Forest importance 0.080, far below attendance (0.396) and hours (0.248). The experiment is worth running to confirm.

**J2. Could Previous_Scores make the model artificially strong?**
*Answer:* Partly: it is prior achievement, information a real-time predictor might not have. But its measured contribution is modest, so it is not the main driver; attendance and study hours dominate.

**J3. How would you test whether the model works on data from another school?**
*Answer:* Train on this dataset, predict on the external school's data, and compare metrics; a big degradation would reveal poor generalisation.

**J4. What would happen if the dataset doubled in size?**
*Answer:* More training data mainly helps the flexible models: the Random Forest would likely improve most; Linear Regression, already at its simple optimum, would barely change.

**J5. Why might a simple model outperform a more complicated model?**
*Answer:* When true relationships are close to linear and data is finite, complexity buys memorisation, not insight; that is exactly what happened here (Linear R² 0.770 vs Forest 0.662).

**J6. What is feature importance?**
*Answer:* A measure of each feature's contribution to predictions. My forest gave attendance 0.396 and study hours 0.248, jointly ~64%.

**J7. How could you explain an individual prediction?**
*Answer:* By examining the linear coefficients for that student's feature values, or tree paths in the forest; both show which inputs pushed the estimate up or down.

**J8. What if two features were highly correlated?**
*Answer:* Multicollinearity: linear-regression coefficients become unstable and hard to interpret. My predictors are nearly uncorrelated (all |r| <= 0.02), so this was not an issue.

**J9. What if the dataset had extreme outliers?**
*Answer:* They would distort mean-based statistics and linear regression's squared errors; robust options include median imputation, outlier investigation, or MAE-based objectives.

**J10. How would you improve the reliability of your results?**
*Answer:* k-fold cross-validation (averaging over several splits), repeated splits with different seeds, external validation data, and better documentation of the dataset's origin.
