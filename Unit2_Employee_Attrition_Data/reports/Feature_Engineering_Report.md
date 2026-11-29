# Feature Engineering Report – Employee Attrition

## 1. Encoding
| Type | Columns | Method |
|---|---|---|
| Target | Attrition | Yes=1 / No=0 (rate 11.7%) |
| Binary | Gender, OverTime | 0/1 |
| Ordinal | BusinessTravel | Non-Travel 0 < Travel_Rarely 1 < Travel_Frequently 2 |
| Nominal | Department, EducationField, JobRole, MaritalStatus | One-hot (unknown categories ignored at inference) |
| Ordinal numeric | Education, JobLevel, JobInvolvement, satisfaction ratings, StockOptionLevel, PerformanceRating | kept as integers |

## 2. Scaling
StandardScaler on 21 continuous features (raw + derived) after IQR capping; ordinal ratings and 0/1 flags are not scaled. MinMax and Robust scalers were compared on MonthlyIncome; Standard was chosen because capping already removes heavy tails.

## 3. Derived HR features
| Feature | Formula | HR meaning | Correlation with Attrition |
|---|---|---|---|
| IncomePerJobLevel | MonthlyIncome / JobLevel | pay relative to seniority | 0.08 |
| TenureRatio | YearsAtCompany / (TotalWorkingYears+1) | loyalty vs. career | -0.036 |
| AvgYearsPerCompany | TotalWorkingYears / (NumCompaniesWorked+1) | job-hopping | -0.019 |
| PromotionGapRatio | YearsSinceLastPromotion / (YearsAtCompany+1) | stagnation | 0.013 |
| ManagerStability | YearsWithCurrManager / (YearsAtCompany+1) | supervision continuity | -0.015 |
| SatisfactionIndex | mean of 4 satisfaction/balance ratings | overall engagement | -0.134 |
| CommuteTravelBurden | DistanceFromHome × travel level | commute + travel strain | 0.101 |
| OvertimeLowSatisfaction | OverTime=Yes and SatisfactionIndex<2.5 | burnout flag | 0.143 |
| AgeGroup | <30, 30-39, 40-49, 50+ → 0-3 | life stage | -0.049 |
| TenureBand | ≤1, 2-5, 6-10, 11+ → 0-3 | early vs. veteran | -0.1 |

Attrition % by band/flag: {'OvertimeLowSatisfaction': {0: 10.1, 1: 24.8}, 'AgeGroup': {0: 14.6, 1: 11.5, 2: 10.9, 3: 8.3}, 'TenureBand': {0: 16.0, 1: 13.8, 2: 9.4, 3: 5.4}}

*Note:* the data is synthetic, so correlations show the mechanics of the analysis, not real-world HR conclusions.

## 4. Final feature set
57 model features. Full list with treatment: `data/processed/feature_dictionary.csv`.

| type | treatment | n_features |
|---|---|---|
| binary categorical | 0/1 | 2 |
| derived flag/band | none (0/1 or 0-3) | 3 |
| derived numeric | StandardScaler | 7 |
| nominal categorical | one-hot | 21 |
| ordinal categorical | ordinal 0-2 | 1 |
| raw numeric | StandardScaler (after IQR cap for skewed cols) | 14 |
| raw ordinal | none (integer scale kept) | 9 |

## 5. Sanity check
Baseline logistic regression on the prepared data: ROC-AUC = **0.794** on a stratified 294-row test set.
