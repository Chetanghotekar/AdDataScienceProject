# Pipeline Documentation – Employee Attrition Preprocessing

## Purpose
One serialisable object that converts a **raw HR record** into a **model-ready feature vector**: `models/preprocessing_pipeline.joblib`. Code: `src/hr_preprocessing.py`.

## Stages
| # | Name | Class | Learns from training data | Action |
|---|---|---|---|---|
| 1 | impute | ColumnTransformer + SimpleImputer | medians, modes | median for continuous, mode for ordinal/categorical |
| 2 | cap | IQRCapper (custom) | Q1, Q3, fences | winsorise MonthlyIncome, TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager |
| 3 | features | FeatureEngineer (custom, stateless) | nothing | adds 10 derived features |
| 4 | encode_scale | ColumnTransformer | scaler mean/std, one-hot levels | StandardScaler, ordinal/binary/one-hot encoding, passthrough of ordinals |

## Input contract
Columns required: Age, DailyRate, DistanceFromHome, HourlyRate, MonthlyIncome, MonthlyRate, NumCompaniesWorked, PercentSalaryHike, TotalWorkingYears, TrainingTimesLastYear, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager, Education, EnvironmentSatisfaction, JobInvolvement, JobLevel, JobSatisfaction, PerformanceRating, RelationshipSatisfaction, StockOptionLevel, WorkLifeBalance, Gender, OverTime, BusinessTravel, Department, EducationField, JobRole, MaritalStatus.
`EmployeeNumber`, `Attrition`, and constant columns are not used. Labels must already be standardised (see Data Cleaning Report §3); missing values are tolerated, impossible values (age 999, negative distance) should be set to NaN first.

## Output
57 numeric columns, no missing values, identical column order for any input.

## Leakage control
Stratified 80/20 split (1176 train / 294 test) is made **before** fitting. `fit_transform` is called on training data only; `transform` on test/new data.

## Usage
```python
import sys, joblib, pandas as pd
sys.path.append("src")              # custom classes must be importable
pipe = joblib.load("models/preprocessing_pipeline.joblib")
X_new = pd.read_csv("new_employees.csv")
X_ready = pipe.transform(X_new)
```

## Robustness checks performed
* No NaN after transform on train, test, and new records with gaps.
* Unseen category (`JobRole='Data Scientist'`) → all-zero one-hot, no crash.
* Extreme salary (250,000) → capped at the learned upper fence.
* Reloaded pipeline reproduces identical output.

## Known limitations
* Imputation values come from the training split; drift in new data is not monitored.
* Category levels not seen in training carry no information for that feature.
* Re-fit the pipeline whenever the HR schema or policy bands change.
