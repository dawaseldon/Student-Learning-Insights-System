# Data Dictionary

Dataset: *Student Performance Factors* (Kaggle, lainguyn123), 6,607 records, 20 columns.
Column descriptions follow the dataset's own published documentation; all statistics were computed from the actual file.

## Target variable

| Column | Type | Description | Role |
|---|---|---|---|
| Exam_Score | Integer | Final examination score | Target (output) variable for machine learning |

Observed values: mean 67.24, median 67, SD 3.89, minimum 55, maximum 101, Q1 65, Q3 69.

## Numerical features

| Column | Type | Description | Range (actual) | Mean (actual) |
|---|---|---|---|---|
| Hours_Studied | Integer | Number of hours spent studying per week | 1 - 44 | 19.98 |
| Attendance | Integer | Percentage of classes attended | 60 - 100 | 79.98 |
| Sleep_Hours | Integer | Average number of hours of sleep per night | 4 - 10 | 7.03 |
| Previous_Scores | Integer | Scores from previous exams | 50 - 100 | 75.07 |
| Tutoring_Sessions | Integer | Number of tutoring sessions attended per month | 0 - 8 | 1.49 |
| Physical_Activity | Integer | Average hours of physical activity per week | 0 - 6 | 2.97 |

## Categorical features

| Column | Type | Description | Categories (actual counts) |
|---|---|---|---|
| Parental_Involvement | Categorical (ordinal) | Level of parental involvement in the student's education | Low, Medium (3,362), High |
| Access_to_Resources | Categorical (ordinal) | Availability of educational resources | Low, Medium (3,319), High |
| Extracurricular_Activities | Categorical (nominal) | Participation in extracurricular activities | No, Yes (3,938) |
| Motivation_Level | Categorical (ordinal) | Student's level of motivation | Low, Medium (3,351), High |
| Internet_Access | Categorical (nominal) | Availability of internet access | No, Yes (6,108) |
| Family_Income | Categorical (ordinal) | Family income level | Low (2,672), Medium, High |
| Teacher_Quality | Categorical (ordinal) | Quality of the teachers | Low, Medium (3,925), High (78 missing values) |
| School_Type | Categorical (nominal) | Type of school attended | Public (4,598), Private |
| Peer_Influence | Categorical (nominal) | Influence of peers on academic performance | Positive (2,638), Neutral, Negative |
| Learning_Disabilities | Categorical (nominal) | Presence of learning disabilities | No (5,912), Yes |
| Parental_Education_Level | Categorical (ordinal) | Highest education level of parents | High School (3,223), College, Postgraduate (90 missing values) |
| Distance_from_Home | Categorical (ordinal) | Distance from home to school | Near (3,884), Moderate, Far (67 missing values) |
| Gender | Categorical (nominal) | Student's gender | Male (3,814), Female |

## Notes

- 13 of the 19 features are categorical, which is why one-hot encoding is required before modelling (it expands these 13 columns into binary indicator columns).
- The three columns with missing values are all categorical, so mode imputation was the appropriate treatment.
- `Gender`, `School_Type` and `Internet_Access` were included as features for completeness; their group-mean differences were essentially zero (e.g. Female 67.24 vs Male 67.23), and they contributed negligible model importance.
