# Data Cleaning Report – Employee Attrition

*Source:* `data/raw/hr_attrition_raw.csv` · *Output:* `data/processed/hr_attrition_clean.csv`

## 1. Summary
| Metric | Value |
|---|---|
| Raw shape | 1505 rows × 35 columns |
| Exact duplicate rows removed | 35 |
| Clean shape (EmployeeNumber as index) | 1470 rows × 31 columns |
| Constant columns dropped | EmployeeCount, Over18, StandardHours |
| Missing values remaining | 0 |
| Attrition rate | 11.7% |

## 2. Duplicate records
35 fully identical rows (re-exported employee records) were dropped with `drop_duplicates()`. Afterwards `EmployeeNumber` is unique. Duplicates were removed **before** imputation so that statistics are not biased.

## 3. Inconsistent labels
Whitespace and case variants were normalised. Rewritten values per column: {'Department': 22, 'Attrition': 20, 'Gender': 15}.
Distinct labels before cleaning: {'Department': 7, 'Attrition': 6, 'Gender': 6} (Department 3, Attrition 2, Gender 2 are the correct counts).

## 4. Invalid values (converted to missing, then imputed)
| rule | rows |
|---|---|
| Age outside 18-65 | 4 |
| DistanceFromHome < 0 | 3 |
| MonthlyIncome <= 0 | 0 |
| YearsAtCompany > 40 | 6 |
| YearsAtCompany > TotalWorkingYears | 6 |

## 5. Missing values and imputation
| column | missing | percent | dtype | strategy |
|---|---|---|---|---|
| MonthlyIncome | 56 | 3.81 | float64 | median by JobLevel |
| EducationField | 44 | 2.99 | str | mode |
| JobSatisfaction | 44 | 2.99 | float64 | mode |
| TotalWorkingYears | 44 | 2.99 | float64 | median |
| Age | 33 | 2.24 | float64 | median |
| DistanceFromHome | 32 | 2.18 | float64 | median |
| BusinessTravel | 29 | 1.97 | str | mode |
| EnvironmentSatisfaction | 29 | 1.97 | float64 | mode |
| WorkLifeBalance | 29 | 1.97 | float64 | mode |
| OverTime | 14 | 0.95 | str | mode |
| YearsAtCompany | 6 | 0.41 | float64 | median |

After imputation, consistency rules were enforced: TotalWorkingYears raised to ≥ YearsAtCompany in 2 rows; role/promotion/manager years capped at YearsAtCompany in 9 cells.

## 6. Outlier detection (IQR and |z|>3)
| column | lower_fence | upper_fence | IQR_outliers | z>3_outliers | max |
|---|---|---|---|---|---|
| Age | 13.0 | 61.0 | 0 | 0 | 60 |
| MonthlyIncome | 816.6 | 18869.6 | 34 | 12 | 117057 |
| DistanceFromHome | -14.5 | 45.5 | 0 | 0 | 29 |
| TotalWorkingYears | -6.5 | 37.5 | 10 | 0 | 40 |
| YearsAtCompany | -4.5 | 15.5 | 31 | 15 | 22 |
| YearsInCurrentRole | -4.0 | 12.0 | 10 | 3 | 14 |
| YearsSinceLastPromotion | -6.5 | 13.5 | 3 | 11 | 14 |
| YearsWithCurrManager | -4.0 | 12.0 | 10 | 10 | 14 |
| NumCompaniesWorked | -5.5 | 14.5 | 0 | 0 | 9 |
| TrainingTimesLastYear | -5.0 | 11.0 | 0 | 0 | 6 |
| PercentSalaryHike | 2.0 | 34.0 | 0 | 0 | 25 |

**Decision:** impossible values were fixed in §4; statistically extreme but plausible values are *kept* in the clean file and **winsorised at the IQR fences inside the pipeline** (learned on training data only):

| index | lower | upper | values_capped |
|---|---|---|---|
| MonthlyIncome | 816.6 | 18869.6 | 34 |
| TotalWorkingYears | -6.5 | 37.5 | 10 |
| YearsAtCompany | -4.5 | 15.5 | 31 |
| YearsInCurrentRole | -4.0 | 12.0 | 10 |
| YearsSinceLastPromotion | -6.5 | 13.5 | 3 |
| YearsWithCurrManager | -4.0 | 12.0 | 10 |

## 7. Validation
No missing values, no duplicate rows, unique EmployeeNumber, standard labels in every categorical column.
