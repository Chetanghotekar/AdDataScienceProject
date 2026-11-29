# Feature Dictionary: IBM HR Analytics Employee Attrition

**Project Title:** Employee Attrition Problem Definition and Planning  
**Course / Track:** Advanced Data Science (Unit 1)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Dataset Dimensions:** 1,470 Rows $\times$ 35 Columns  
**Associated File:** `data/processed/feature_dictionary.csv`  

---

## 1. Feature Taxonomy Overview

The dataset contains **35 distinct attributes** measuring organizational dynamics, personal demographics, compensation, job engagement, and career milestones.

```
Total Features: 35
├── Target Variable (1): Attrition [Binary: Yes / No]
├── Numerical Features (23):
│   ├── Continuous (4): DailyRate, HourlyRate, MonthlyIncome, MonthlyRate
│   └── Discrete / Count (19): Age, DistanceFromHome, NumCompaniesWorked, PercentSalaryHike,
│       TotalWorkingYears, TrainingTimesLastYear, YearsAtCompany, YearsInCurrentRole,
│       YearsSinceLastPromotion, YearsWithCurrManager, Education, EnvironmentSatisfaction,
│       JobInvolvement, JobLevel, JobSatisfaction, PerformanceRating,
│       RelationshipSatisfaction, StockOptionLevel, WorkLifeBalance
├── Categorical Features (7):
│   ├── Nominal (5): Department, EducationField, Gender, JobRole, MaritalStatus
│   └── Ordinal / Binary (2): BusinessTravel, OverTime
└── Redundant / Constant Columns (4):
    ├── Constant Zero-Variance (3): EmployeeCount (=1), StandardHours (=80), Over18 (='Y')
    └── Arbitrary ID (1): EmployeeNumber (Surrogate key)
```

---

## 2. Target Variable Specification

| Attribute | Data Type | Classification | Unique Values | Distribution | Role in Machine Learning Pipeline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Attrition`** | Object / String | Categorical Binary | `Yes` (237)<br>`No` (1,233) | 16.12% Departure<br>83.88% Retained | **Target Label ($Y$).** Encoded to $1$ (Yes) and $0$ (No). Represents voluntary turnover event. Exhibits moderate class imbalance ($5.2 : 1$). |

---

## 3. Comprehensive Feature Metadata Table

| # | Feature Name | Storage Type | Statistical Type | Value Range / Domain | Missing (%) | Business & Behavioral Meaning | Impact on Retention / ML Model |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Age** | `int64` | Numerical (Discrete) | 18 – 60 | 0 (0.0%) | Employee chronological age in years. | Younger employees (<30) show higher job mobility; older workers exhibit greater tenure stability. |
| 2 | **BusinessTravel** | `object` | Categorical (Ordinal) | `Non-Travel`, `Travel_Rarely`, `Travel_Frequently` | 0 (0.0%) | Frequency of domestic and international corporate travel. | `Travel_Frequently` correlates with increased burnout and family strain, driving higher attrition. |
| 3 | **DailyRate** | `int64` | Numerical (Continuous) | 102 – 1,499 | 0 (0.0%) | Calculated internal daily billing / compensation rate in USD. | Micro-economic compensation indicator. |
| 4 | **Department** | `object` | Categorical (Nominal) | `Sales`, `Research & Development`, `Human Resources` | 0 (0.0%) | Organizational business unit division. | R&D has lowest turnover (13.8%), Sales has highest (20.6%). One-Hot encoded for modeling. |
| 5 | **DistanceFromHome**| `int64` | Numerical (Discrete) | 1 – 29 | 0 (0.0%) | Commute distance from residence to office (miles). | Long commutes (>15 miles) exacerbate daily fatigue and push workers toward closer competitors. |
| 6 | **Education** | `int64` | Categorical (Ordinal) | 1 ('Below College') to 5 ('Doctor') | 0 (0.0%) | Formal academic degree achievement tier. | Reflects credential baseline and career opportunity mobility. |
| 7 | **EducationField** | `object` | Categorical (Nominal) | `Life Sciences`, `Medical`, `Marketing`, `Technical Degree`, `Human Resources`, `Other` | 0 (0.0%) | Undergraduate / Graduate academic specialization. | Evaluates role-major alignment. Technical and HR degrees exhibit elevated mobility. |
| 8 | **EmployeeCount** | `int64` | Redundant (Constant) | 1 | 0 (0.0%) | Constant record tracker. | **Drop Column.** Zero statistical variance; offers no predictive signal. |
| 9 | **EmployeeNumber**| `int64` | Redundant (Identifier)| 1 – 2,068 | 0 (0.0%) | Sequential employee surrogate ID key. | **Drop Column.** Arbitrary sequence number; would cause data leakage or spurious memorization. |
| 10 | **EnvironmentSatisfaction** | `int64` | Categorical (Ordinal) | 1 ('Low') – 4 ('Very High') | 0 (0.0%) | Survey score on physical work environment and resources. | Low score (1) triples voluntary departure likelihood. |
| 11 | **Gender** | `object` | Categorical (Nominal) | `Female`, `Male` | 0 (0.0%) | Self-reported gender identity. | **Protected demographic feature.** Must be audited under ethical fairness guidelines. |
| 12 | **HourlyRate** | `int64` | Numerical (Continuous) | 30 – 100 | 0 (0.0%) | Baseline hourly wage rate ($/hour). | Micro-compensation metric. |
| 13 | **JobInvolvement**| `int64` | Categorical (Ordinal) | 1 ('Low') – 4 ('Very High') | 0 (0.0%) | Personal investment and psychological engagement in work. | Critical intrinsic motivation factor. Highly disengaged (1) workers show 33.7% attrition. |
| 14 | **JobLevel** | `int64` | Categorical (Ordinal) | 1 (Entry) – 5 (Executive) | 0 (0.0%) | Hierarchical corporate banding level. | Strongly correlated with MonthlyIncome ($r = 0.95$). Level 1 employees show 26.3% attrition. |
| 15 | **JobRole** | `object` | Categorical (Nominal) | 9 roles (Sales Rep, Lab Tech, Research Scientist, etc.) | 0 (0.0%) | Functional title and day-to-day responsibilities. | Sales Representatives (39.8%) and Lab Techs (23.9%) experience highest churn. |
| 16 | **JobSatisfaction** | `int64` | Categorical (Ordinal) | 1 ('Low') – 4 ('Very High') | 0 (0.0%) | Overall subjective fulfillment in job duties. | Direct leading indicator of voluntary resignation. |
| 17 | **MaritalStatus** | `object` | Categorical (Nominal) | `Single`, `Married`, `Divorced` | 0 (0.0%) | Legal relationship status. | Singles have 25.5% attrition vs 12.5% for married/divorced due to fewer geographic ties. |
| 18 | **MonthlyIncome** | `int64` | Numerical (Continuous) | 1,009 – 19,999 | 0 (0.0%) | Gross monthly base salary in USD. | Top continuous retention lever ($r = -0.16$ with Attrition). Low earners churn rapidly. |
| 19 | **MonthlyRate** | `int64` | Numerical (Continuous) | 2,094 – 26,999 | 0 (0.0%) | Internal accounting monthly charge rate. | Financial ledger billing metric. |
| 20 | **NumCompaniesWorked** | `int64` | Numerical (Discrete) | 0 – 9 | 0 (0.0%) | Number of prior distinct enterprise employers. | High job-hopping history (>5) signals inherent behavioral propensity to switch companies. |
| 21 | **Over18** | `object` | Redundant (Constant) | `Y` | 0 (0.0%) | Legal majority confirmation. | **Drop Column.** 100% constant value ('Y'); zero variance. |
| 22 | **OverTime** | `object` | Categorical (Binary) | `Yes`, `No` | 0 (0.0%) | Routine extra working hours beyond standard shifts. | **Strongest single operational risk factor.** 30.5% attrition for Yes vs 10.4% for No. |
| 23 | **PercentSalaryHike** | `int64` | Numerical (Continuous) | 11% – 25% | 0 (0.0%) | Percentage annual wage increment in recent review cycle. | Reward and merit recognition perception metric. |
| 24 | **PerformanceRating** | `int64` | Categorical (Ordinal) | 3 ('Excellent'), 4 ('Outstanding') | 0 (0.0%) | Formal appraisal rating score. | Note: Ratings 1 and 2 do not exist in dataset (curated data attribute). |
| 25 | **RelationshipSatisfaction** | `int64` | Categorical (Ordinal) | 1 ('Low') – 4 ('Very High') | 0 (0.0%) | Interpersonal relationship harmony with peers and managers. | Social cohesion and psychological safety indicator. |
| 26 | **StandardHours** | `int64` | Redundant (Constant) | 80 | 0 (0.0%) | Standard bi-weekly contractual hours. | **Drop Column.** Zero variance (all values = 80). |
| 27 | **StockOptionLevel** | `int64` | Categorical (Ordinal) | 0 (None) – 3 (High) | 0 (0.0%) | Equity compensation grant tier. | Powerful financial retention incentive ("golden handcuffs"). Level 0 has 24.4% churn. |
| 28 | **TotalWorkingYears** | `int64` | Numerical (Discrete) | 0 – 40 | 0 (0.0%) | Total career professional work experience (years). | Strong negative correlation with attrition ($r = -0.17$). Early career workers churn highest. |
| 29 | **TrainingTimesLastYear** | `int64` | Numerical (Discrete) | 0 – 6 | 0 (0.0%) | Number of employer-sponsored training sessions completed. | Professional development investment proxy. |
| 30 | **WorkLifeBalance**| `int64` | Categorical (Ordinal) | 1 ('Bad') – 4 ('Best') | 0 (0.0%) | Perceived equilibrium between job and personal life. | Rating 1 ('Bad') produces 31.2% attrition rate. |
| 31 | **YearsAtCompany** | `int64` | Numerical (Discrete) | 0 – 40 | 0 (0.0%) | Organizational tenure at current firm (years). | High risk in years 0–2 (onboarding cliff), stabilizes thereafter. |
| 32 | **YearsInCurrentRole** | `int64` | Numerical (Discrete) | 0 – 18 | 0 (0.0%) | Tenure spent in current designated position. | >5 years without role change can trigger stagnation turnover. |
| 33 | **YearsSinceLastPromotion** | `int64` | Numerical (Discrete) | 0 – 15 | 0 (0.0%) | Time elapsed since last formal upward advancement. | Promotion velocity and career ceiling proxy. |
| 34 | **YearsWithCurrManager** | `int64` | Numerical (Discrete) | 0 – 17 | 0 (0.0%) | Continuous reporting tenure under current direct supervisor. | "People leave bad managers, not bad companies." High turnover under new managers (<1 year). |

---

## 4. Feature Engineering & Preprocessing Strategy for Unit 2

Based on this dictionary review, the following engineering pipeline is established for Unit 2:

1. **Columns to Exclude (4 Features):**
   - `EmployeeCount`, `StandardHours`, `Over18` (Zero variance).
   - `EmployeeNumber` (Non-predictive surrogate ID).

2. **Categorical Encoding Strategy:**
   - **Binary Features (1):** `OverTime` $\rightarrow$ Label Encoded $\{0, 1\}$.
   - **Nominal Features (5):** `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus` $\rightarrow$ One-Hot Encoding (`drop_first=True` for linear models, full dummy encoding for tree models).
   - **Ordinal Features (2):** `BusinessTravel` $\rightarrow$ Ordinal integer map $\{Non\text{-}Travel: 0, Travel\_Rarely: 1, Travel\_Frequently: 2\}$.

3. **Engineered Interaction Features Planned:**
   - $\text{TenureRatio} = \frac{\text{YearsAtCompany}}{\text{TotalWorkingYears} + 1}$
   - $\text{StagnationIndex} = \frac{\text{YearsSinceLastPromotion}}{\text{YearsInCurrentRole} + 1}$
   - $\text{IncomePerYearExperience} = \frac{\text{MonthlyIncome}}{\text{TotalWorkingYears} + 1}$
   - $\text{ManagerTenureRatio} = \frac{\text{YearsWithCurrManager}}{\text{YearsAtCompany} + 1}$
