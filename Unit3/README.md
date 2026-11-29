# Unit 3: Employee Attrition Prediction Models

**Project Title:** Employee Attrition Prediction Models  
**Course / Track:** Advanced Data Science (Unit 3)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Status:** Completed  

---

## Overview
This directory contains the complete mandatory implementation of **Unit 3: Employee Attrition Prediction Models**, covering supervised classification, hyperparameter tuning, cross-validation, feature importance, regression benchmarking, and business interpretation.

## Deliverables Summary

| Deliverable | Description | File Link |
| :--- | :--- | :--- |
| **Model Notebook** | Fully executed Jupyter Notebook with classification algorithms, cross-validation, tuning, and regression | [03_employee_attrition_models.ipynb](notebooks/03_employee_attrition_models.ipynb) |
| **Evaluation Report** | Comprehensive performance comparison, confusion matrices, ROC curves, and metric evaluation | [Evaluation_Report.md](deliverables/Evaluation_Report.md) |
| **Business Interpretation Report**| Executive translation, Gini feature importance, asymmetric error cost trade-offs, and HR action playbook | [Business_Interpretation_Report.md](deliverables/Business_Interpretation_Report.md) |

---

## Classification Benchmark Summary (Test Partition: 294 Employees)

| Algorithm | Test Accuracy | Test Precision | Test Recall | Test $F_1$ | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Balanced)** | 75.17% | 34.52% | **61.70%** | 0.4427 | **0.7983** | **0.8269** |
| **Decision Tree (Max Depth = 5)** | 77.21% | 35.71% | 53.19% | 0.4274 | 0.6517 | 0.6263 |
| **Random Forest (n=150, Depth=8)** | 82.31% | 44.19% | 40.43% | 0.4222 | 0.7839 | 0.7906 |
| **XGBoost (Scale Weight = 5.2)** | **84.01%** | **50.00%** | 46.81% | **0.4835** | 0.7679 | 0.7903 |

---

## Directory Structure
```
Unit3/
├── README.md
├── figures/
│   ├── confusion_matrices.png              # Heatmaps for all 4 classifiers
│   ├── feature_importance.png              # Top 15 Gini predictors
│   ├── model_comparison.png                # Accuracy, Precision, Recall, F1 barplot
│   └── roc_curves.png                      # ROC curve comparisons
├── notebooks/
│   └── 03_employee_attrition_models.ipynb  # Fully executed Jupyter Notebook
├── src/
│   └── train_models.py                     # Automated training & tuning pipeline
└── deliverables/
    ├── Evaluation_Report.md                # Comprehensive model evaluation
    ├── Business_Interpretation_Report.md   # Actionable HR interpretation
    └── model_metrics_summary.json          # Machine-readable evaluation metrics
```
