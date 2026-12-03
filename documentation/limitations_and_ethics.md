# Limitations and Ethical Considerations

## Limitations

### 1. Secondary data with unknown sampling
The dataset was collected by someone else. Nothing is documented about which schools, regions or year groups the 6,607 students came from, or how they were selected. The results describe *this dataset*, and nobody can honestly claim they generalise to all students, or specifically to students in Bhutan.

### 2. Correlation is not causation
Every finding in this project is an association. Attendance correlates with exam scores (r = 0.58), but this does not prove attendance *causes* higher scores: students who attend more may also be more motivated, healthier, or better supported at home. Disentangling those would require controlled or longitudinal study designs, which this observational data cannot support.

### 3. Measurement and data-quality issues
- One recorded exam score is 101, above the theoretical maximum of 100, which indicates at least one data-entry error. Similar errors may exist invisibly in other rows.
- All "levels" (motivation, teacher quality, family income) are self-reported or coarsely categorised Low/Medium/High, which loses information and may be inconsistent across respondents.

### 4. Predictive uncertainty
Even the best model has an RMSE of 1.804 marks and leaves about 23% of score variation unexplained. A prediction of 67.03 is a central estimate, not a guarantee; an individual student with the same profile could genuinely score anywhere in a band around it. The model also performs worst exactly where it matters most for unusual students: the sparse high-score tail.

### 5. Class imbalance in rare categories
Only tiny numbers of students have 7-8 tutoring sessions, so averages for those groups rest on very few records and are unreliable.

### 6. Missing-data imputation
235 cells were filled with median/mode values. If the missingness is not random (for example, if certain schools systematically failed to report teacher quality), the imputation could subtly bias those features.

## Ethical considerations

### Privacy
The dataset is public and anonymised (no names, schools or identifiers), so no individual is identifiable. However, it is a reminder that real student data is sensitive: any real-world version of this project would need consent, anonymisation and institutional approval before collecting data.

### The model must not be used to judge real students
This is the central ethical point of the project:

1. **It predicts a dataset's average, not a person.** The model estimates what an average student with these features scored *in this dataset*. An individual student is not a dataset average.
2. **It could become self-fulfilling.** If a teacher saw a predicted "67" for a student and lowered their expectations, the prediction could actively harm that student's outcome.
3. **It can encode bias.** Features like family income and parental education mean the model partially inherits socioeconomic advantage. Ranking students by such a score would punish disadvantage, not measure ability.
4. **It cannot measure intelligence or effort.** A score estimate is not a measure of a student's potential, character or worth.
5. **Accountability.** If a model-based decision harms a student, "the algorithm said so" explains nothing. Educational decisions must stay with humans.

The notebook's own demo output states this explicitly: *"This is an experimental prediction, not an actual student assessment."*

### Responsible interpretation
The legitimate, responsible uses of this project are describing associations in data, demonstrating the data science workflow, and prompting questions (for example, why is attendance so strongly associated with performance, and would improving attendance actually help?). The illegitimate uses are ranking students, making promotion or streaming decisions, or presenting predictions as facts about individuals.

## What I would improve with more time

1. Outlier handling: investigate and correct or justify the score of 101 and other anomalies.
2. Hyperparameter tuning with cross-validation for the tree models.
3. Sensitivity analysis: retrain without Previous_Scores to test whether the model just leans on past grades.
4. Testing on genuinely external data (a different school or year) to measure real generalisation.
5. Collecting a small local dataset to compare against the Kaggle patterns.
