# Development Journal

*First-person record of how this project developed. Documented activities are factual; reflections are clearly marked as reflections. No dates, conversations or events have been invented.*

## How I selected the project

I wanted a data science project that meant something to me rather than a generic dataset about unrelated topics. Student performance was the natural choice: I am surrounded by the exact variables in this dataset every day (study hours, attendance, sleep, tutoring, motivation), and most arguments about them at school run on opinion. I liked the idea of replacing opinion with evidence. *(Reflection: it also helped that exam scores are numeric, which pointed naturally towards regression rather than classification.)*

## How I chose the dataset

I searched Kaggle for educational datasets and settled on *Student Performance Factors*, which has 6,607 student records and 20 columns mixing numerical and categorical variables. The deciding factors were: a clean numeric target (`Exam_Score`), enough records for a meaningful train-test split, a good mix of variable types that would force me to practise encoding, and a permissive licence. I documented the source and licence because a project built on uncredited data would not be defensible.

## Why I used Google Colab

I used Google Colab because it runs in the browser with pandas, NumPy, matplotlib, seaborn and scikit-learn already installed, needs no setup on my machine, and the notebook format lets code, output and explanation live in one document I can share with a link.

## How I explored the dataset

My first actions after loading the CSV were deliberately boring on purpose: `shape`, `dtypes`, `isnull().sum()`, `describe()`, and a duplicate check. That inspection told me three things that shaped everything after: the data had 235 missing cells in exactly three categorical columns, no duplicates, and an exam score distribution tightly packed around 67. I also noticed the maximum score was 101, which I logged as a data anomaly rather than quietly ignoring.

## Challenges encountered and decisions made

1. **Missing values (actual: 78 in Teacher_Quality, 90 in Parental_Education_Level, 67 in Distance_from_Home).** I chose median imputation for numerical columns and mode imputation for categorical ones, rather than deleting rows, because 235 rows is too much real information to throw away.
2. **Keeping cleaning honest.** I initially filled missing values in a full copy of the dataframe, but for the models I moved all imputation, scaling and encoding inside scikit-learn pipelines so the test set could not leak into training. This was a deliberate upgrade after reading how pipelines work.
3. **Model comparison fairness.** I made sure all three models trained on the identical 5,285-record training set and were scored on the identical 1,322-record test set, with the same `random_state=42`.
4. **The surprise result.** I expected Random Forest to win, since it is the "fancier" model. It did not: Linear Regression achieved the best MAE (0.452 vs 1.146) and R² (0.770 vs 0.662). Checking train versus test R² showed why: the forest had memorised the training data (0.908 train vs 0.662 test) while linear regression generalised cleanly. *(Reflection: this taught me more than a tidy win would have.)*

## How I used Python

- **pandas** for loading, inspecting, cleaning and grouping the data (`read_csv`, `isnull`, `fillna`, `drop_duplicates`, `groupby`, `corr`).
- **NumPy** for numeric handling, including `np.sqrt` for RMSE from MSE.
- **Matplotlib and Seaborn** for the histogram, regression scatter plots, heatmap, box plots and the results bar chart, with `sns.set_theme(style="whitegrid")` for consistent styling.
- **scikit-learn** for `ColumnTransformer`/`Pipeline` preprocessing, the three regressors, `train_test_split`, and the metric functions.
- **ipywidgets** for the interactive prediction interface with `FloatText` and `Dropdown` inputs wired to the fitted pipeline.

## The interactive demonstration

Building the widget panel taught me something practical: the demonstration reuses the *same* fitted pipeline as the evaluation, so the demo's preprocessing is guaranteed identical to the model's. I added a printed disclaimer ("This is an experimental prediction, not an actual student assessment") because I did not want the tool to look like it could judge real students.

## What I learned

- The full workflow discipline: inspect first, clean with documented reasons, split before fitting, evaluate on untouched data.
- That more complex models are not automatically better; the evidence, not intuition, decides.
- How leakage happens and how pipelines prevent it.
- That negative results (sleep hours had essentially no association, r = -0.017) are findings too.

## What I would improve

1. Investigate the score of 101 and other anomalies properly.
2. Tune the tree models with cross-validation instead of fixed depth guesses.
3. Retrain without `Previous_Scores` to test whether the model over-relies on past grades.
4. Try the model on data from a different school to test real generalisation.
5. Build a small web interface so the demo does not depend on Colab.
