# Unit 1: Employee Attrition Problem Definition and Planning

**Track:** Advanced Data Science (AdDataScience)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Status:** Completed  

---

## Overview
This repository contains the complete deliverables for **Unit 1: Employee Attrition Problem Definition and Planning**, addressing voluntary employee turnover through strategic HR Analytics and Machine Learning framing.

## Deliverables Summary

| Deliverable | Description | File Link |
| :--- | :--- | :--- |
| **Business Problem Statement** | Business case, HR analytics maturity tiers, cost of attrition, retention strategies, and business KPIs | [01_Business_Problem_Statement.md](deliverables/01_Business_Problem_Statement.md) |
| **Feature Dictionary** | Comprehensive 35-feature taxonomy, target variable definition, data types, and value ranges | [02_Feature_Dictionary.md](deliverables/02_Feature_Dictionary.md) & [feature_dictionary.csv](data/processed/feature_dictionary.csv) |
| **Dataset Report** | Missing value audit (0 nulls), continuous & categorical distributions, class imbalance analysis, and correlation insights | [03_Dataset_Report.md](deliverables/03_Dataset_Report.md) |
| **Workflow Diagram** | End-to-end adapted CRISP-DM Machine Learning lifecycle (Phase 1 to Phase 7) and HITL intervention loop | [04_Workflow_Diagram.md](deliverables/04_Workflow_Diagram.md) |
| **Ethics Report** | Responsible AI governance, protected attributes (Gender, Age), algorithmic fairness (Demographic Parity), and prohibited uses | [05_Ethics_Report.md](deliverables/05_Ethics_Report.md) |
| **Project Roadmap** | 5-Unit milestone roadmap, tech stack, and risk management plan | [Project_Roadmap.md](deliverables/Project_Roadmap.md) |
| **EDA Notebook** | Fully executed Jupyter Notebook with visual distributions and empirical analysis | [01_employee_attrition_eda.ipynb](notebooks/01_employee_attrition_eda.ipynb) |

---

## Directory Structure
```
Unit1/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── employee_attrition.csv
│   └── processed/
│       └── feature_dictionary.csv
├── figures/
│   ├── attrition_distribution.png
│   ├── categorical_attrition_rates.png
│   ├── correlation_matrix.png
│   ├── numerical_distributions.png
│   └── tenure_income_attrition.png
├── notebooks/
│   └── 01_employee_attrition_eda.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   └── eda_analysis.py
└── deliverables/
    ├── 01_Business_Problem_Statement.md
    ├── 02_Feature_Dictionary.md
    ├── 03_Dataset_Report.md
    ├── 04_Workflow_Diagram.md
    ├── 05_Ethics_Report.md
    └── Project_Roadmap.md
```

---

## Key Findings from Unit 1 EDA
1. **Class Imbalance:** Baseline attrition is **16.12%** (237 departed vs 1,233 retained). Accuracy is disqualified as an optimization metric in favor of PR-AUC, Recall for Class 1, and $F_2$-score.
2. **Burnout Trigger:** Overtime workers exhibit a **30.5% attrition rate** compared to **10.4%** for non-overtime peers ($3\times$ increase).
3. **Compensation & Early Tenure:** Median salary for attrited employees is \$3,202 vs \$5,204 for retained staff. Highest flight risk occurs in years 0–3 of tenure.
4. **Data Hygiene:** 0 missing values across all 1,470 records. 3 zero-variance columns (`EmployeeCount`, `StandardHours`, `Over18`) and 1 surrogate key (`EmployeeNumber`) identified for exclusion in Unit 2.
