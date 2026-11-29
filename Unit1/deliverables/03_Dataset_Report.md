# Dataset Report: Exploratory Analysis of Employee Attrition Dynamics

**Project Title:** Employee Attrition Problem Definition and Planning  
**Course / Track:** Advanced Data Science (Unit 1)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Dataset Source:** IBM HR Analytics Performance Benchmark Dataset  

---

## 1. Dataset Dimensions & Integrity Audit

A comprehensive data quality inspection was conducted on the baseline dataset (`data/raw/employee_attrition.csv`). 

| Dimension Metric | Audit Result | Evaluation & Implication |
| :--- | :--- | :--- |
| **Total Observations (Rows)** | 1,470 | Sufficient sample size for cross-validation and non-parametric machine learning. |
| **Total Features (Columns)** | 35 | Comprehensive multidimensional profile covering financial, demographic, operational, and psychological factors. |
| **Missing Values (Nulls)** | **0 (0.00%)** | 100% complete dataset. No imputation algorithms needed for missing data in Unit 1. |
| **Duplicate Records** | 0 (0.00%) | Every employee record represents an independent observation. |
| **Zero-Variance Columns** | 3 (`EmployeeCount`, `StandardHours`, `Over18`) | Zero variance; confirmed for programmatic elimination prior to modeling. |
| **High Cardinality ID Columns**| 1 (`EmployeeNumber`) | Arbitrary surrogate key; excluded to prevent spurious overfitting. |

---

## 2. Target Variable Analysis & Class Imbalance

The target attribute `Attrition` measures whether an employee voluntarily left the organization.

- **Retained ($Y = \text{'No'}$):** 1,233 employees (**83.88%**)
- **Departed ($Y = \text{'Yes'}$):** 237 employees (**16.12%**)
- **Imbalance Ratio:** **5.20 to 1**

![Attrition Distribution](../figures/attrition_distribution.png)

### Key Analytical Takeaways:
1. **The "Accuracy Paradox":** A naive "dumb" baseline classifier predicting that every employee stays would achieve **83.88% accuracy** while capturing 0% of departing employees, completely failing the business.
2. **Evaluation Metric Mandate:** Accuracy must be disqualified as a primary KPI. Subsequent model development in Unit 2 must optimize for **Recall / Sensitivity for Class 1**, **Precision-Recall AUC (PR-AUC)**, and **$F_2$-Score**.
3. **Resampling Requirement:** Techniques such as Synthetic Minority Over-sampling Technique (SMOTE), Random Under-Sampling, or model-level `class_weight='balanced'` will be required during modeling.

---

## 3. Univariate Continuous Feature Distributions

Continuous attributes exhibit distinct behavioral divergence when stratified by attrition status:

![Numerical Distributions](../figures/numerical_distributions.png)

### Statistical Profile of Key Continuous Variables:

| Continuous Feature | Overall Median | Retained Median (No) | Attrited Median (Yes) | Statistical Delta | Business Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Age (Years)** | 36.0 | 36.0 | 32.0 | **-4.0 Years** | Attrition risk peaks among younger professionals (25–32 years) pursuing rapid career trajectory. |
| **Monthly Income (\$)** | \$4,919 | \$5,204 | \$3,202 | **-\$2,002 (-38.5%)** | Compensation deficit is a massive catalyst for voluntary flight. |
| **Total Working Years** | 10.0 | 10.0 | 7.0 | **-3.0 Years** | Junior-to-mid level workers show the steepest departure probability. |
| **Years at Company** | 5.0 | 6.0 | 3.0 | **-3.0 Years** | The "Year 1–3 Retention Valley": major attrition occurs before organizational integration solidifies. |

---

## 4. Operational & Organizational Drivers of Attrition

Analysis across categorical operational dimensions reveals specific structural friction points within the company:

![Categorical Attrition Rates](../figures/categorical_attrition_rates.png)

### 1. Overtime: The Primary Burnout Driver
- Non-Overtime Employees: **10.4% Attrition Rate** (127 departed / 1,054 total)
- Overtime Employees: **30.5% Attrition Rate** (127 departed / 416 total)
- **Insight:** Mandating routine overtime roughly **triples the departure rate** ($3.0 \times$). Managing overtime allocation is the single most actionable immediate operational intervention available to management.

### 2. Department-Level Variances
- **Sales:** **20.6% Attrition Rate** (High-stress quota-driven environment, high market portability).
- **Human Resources:** **19.0% Attrition Rate** (Small base sample, volatile).
- **Research & Development:** **13.8% Attrition Rate** (Highest stability, complex long-term projects).

### 3. Job Role Hotspots
- **Sales Representative:** **39.8% Attrition Rate** (Extreme entry-level commission turnover).
- **Laboratory Technician:** **23.9% Attrition Rate** (High workload, entry-to-mid career bottleneck).
- **Human Resources:** **23.1% Attrition Rate**.
- **Research Director:** **2.5% Attrition Rate** (Highly compensated executive stability).
- **Manager:** **4.9% Attrition Rate**.

### 4. Work-Life Balance Rating
- Rating 1 ('Bad'): **31.2% Attrition Rate**.
- Rating 2 ('Good'): **16.9% Attrition Rate**.
- Rating 3 ('Better'): **14.2% Attrition Rate**.
- Rating 4 ('Best'): **17.6% Attrition Rate**.
- Employees rating work-life balance as 1 are more than twice as likely to exit compared to employees reporting balanced schedules.

---

## 5. Interaction Dynamics: Income vs Tenure

Bivariate scatter and density analysis illuminates the critical relationship between organizational longevity and financial compensation:

![Tenure vs Income](../figures/tenure_income_attrition.png)

### Strategic Observations:
- **The "Low-Wage Cliff":** A dense cluster of attrition exists at **Tenure $\le 3$ years and Monthly Income $< \$4,000$**. Entry-level workers who feel under-compensated relative to their market value leave early in their lifecycle.
- **Tenure Stabilization:** Attrition drops dramatically once an employee achieves **Tenure $\ge 10$ years** or **Monthly Income $> \$10,000$**, reflecting organizational lock-in, equity vesting schedules, and senior status.

---

## 6. Correlation Heatmap & Multicollinearity Inspection

Pearson correlation analysis identifies both linear target correlations and strong pairwise collinearities among predictors:

![Correlation Matrix](../figures/correlation_matrix.png)

### Top Predictors Correlated with Attrition:
1. `OverTime` (Binary encoded): **$+0.25$** (Strongest positive risk factor).
2. `TotalWorkingYears`: **$-0.17$** (Strongest protective experience factor).
3. `JobLevel`: **$-0.17$** (Senior hierarchy reduces flight risk).
4. `YearsInCurrentRole`: **$-0.16$** (Role familiarity fosters retention).
5. `MonthlyIncome`: **$-0.16$** (Higher compensation suppresses turnover).
6. `Age`: **$-0.16$** (Maturity correlates with organizational stability).
7. `YearsWithCurrManager`: **$-0.16$** (Strong manager rapport anchors employees).

### Multicollinearity Risk Flags for Model Architecture:
- `JobLevel` and `MonthlyIncome`: **$r = 0.95$** (Near-perfect collinearity. Regularized models like ElasticNet or tree-based algorithms are mandatory).
- `TotalWorkingYears` and `JobLevel`: **$r = 0.78$**.
- `YearsAtCompany` and `YearsInCurrentRole`: **$r = 0.76$**.
- `YearsAtCompany` and `YearsWithCurrManager`: **$r = 0.77$**.

---

## 7. Data Readiness Checklist for Unit 2 Modeling

- [x] Missing value imputation not required (0 nulls).
- [x] Zero-variance and surrogate ID columns isolated for removal (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`).
- [x] Categorical encoding plan mapped out (One-Hot for Nominal, Ordinal mapping for Tiered ratings).
- [x] Target encoding verified (`Attrition`: Yes $\rightarrow 1$, No $\rightarrow 0$).
- [x] Multicollinearity mitigated through tree models and $L_1/L_2$ regularization.
- [x] Evaluation framework locked to PR-AUC, Recall, and $F_2$-Score.
