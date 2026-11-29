# Model Evaluation Report: Employee Attrition Prediction

**Project Title:** Employee Attrition Prediction Models  
**Course / Track:** Advanced Data Science (Unit 3)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Dataset:** IBM HR Analytics Employee Attrition & Performance  

---

## 1. Executive Summary

In Unit 3, we implemented and empirically evaluated multiple supervised machine learning architectures to predict voluntary employee attrition. Because the dataset exhibits a **5.2:1 class imbalance** (16.12% voluntary departures vs 83.88% retained), models were optimized and evaluated using cost-sensitive techniques (class weighting and positive weight scaling).

### Primary Findings:
1. **Best Recall & Early-Warning Model:** **Logistic Regression (Balanced)** achieved the highest test Recall (**61.70%**) and test ROC-AUC (**0.7983**), successfully capturing 29 of 47 departed employees on the held-out test partition.
2. **Best Overall Accuracy & Precision:** **XGBoost Classifier** achieved the highest test accuracy (**84.01%**) and highest precision (**50.00%**), with an $F_1$-score of **0.4835**.
3. **Regression Business Task:** Predicting employee subjective `JobSatisfaction` using structured HR attributes yielded an $R^2 \approx 0$ ($MAE = 0.9565$), demonstrating that job satisfaction is an emergent psychological state that cannot be modeled as a purely linear function of compensation or tenure.

---

## 2. Experimental Setup & Preprocessing

- **Dataset Size:** 1,470 observations $\times$ 35 attributes.
- **Pruned Features (Zero-Variance & Identifiers):** `EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`.
- **Target Encoding:** `Attrition` $\in \{0 = \text{No}, 1 = \text{Yes}\}$.
- **Encoding Scheme:** One-Hot Encoding for all nominal and categorical variables (`drop_first=True`), producing 44 predictive features.
- **Partitioning Protocol:** 80% Training ($n = 1,176$) / 20% Held-Out Testing ($n = 294$), stratified by the target label.
- **Cross-Validation Protocol:** 5-Fold Stratified Cross-Validation on the training partition.

---

## 3. Classification Algorithm Benchmark Results

### Held-Out Test Set Performance (294 Employees: 247 Retained, 47 Departed)

| Model Name | Accuracy | Precision | Recall (Sensitivity) | $F_1$-Score | Test ROC-AUC | 5-Fold CV ROC-AUC | 5-Fold CV Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (Balanced) | 75.17% | 34.52% | **61.70%** | 0.4427 | **0.7983** | **0.8269** | **73.68%** |
| **Decision Tree** (Max Depth = 5) | 77.21% | 35.71% | 53.19% | 0.4274 | 0.6517 | 0.6263 | 46.84% |
| **Random Forest** (n=150, Depth=8) | 82.31% | 44.19% | 40.43% | 0.4222 | 0.7839 | 0.7906 | 42.11% |
| **XGBoost Classifier** (Scale Weight=5.2) | **84.01%** | **50.00%** | 46.81% | **0.4835** | 0.7679 | 0.7903 | 45.79% |

![Model Performance Comparison](../figures/model_comparison.png)

---

## 4. ROC Curves & Trade-Off Analysis

The Receiver Operating Characteristic (ROC) curve evaluates classification performance across all possible probability thresholds ($p \in [0, 1]$):

![ROC Curves](../figures/roc_curves.png)

### Key Analytical Takeaways:
- **Logistic Regression (AUC = 0.798):** Provides smooth, well-calibrated posterior probabilities. Because it penalizes class errors proportionally, it is the superior candidate when maximizing true positive identification is the business priority.
- **Random Forest (AUC = 0.784):** Strong stability across training folds with low variance, but exhibits a more conservative decision boundary.
- **XGBoost (AUC = 0.768):** Highly competitive, but extreme gradient steps slightly compromise sensitivity on edge cases compared to regularized linear models.
- **Decision Tree (AUC = 0.652):** Prone to overfitting individual decision splits; lacks the generalization capacity of ensemble methods.

---

## 5. Confusion Matrix Deep Dive

![Confusion Matrices](../figures/confusion_matrices.png)

| Metric | Logistic Regression | Decision Tree | Random Forest | XGBoost |
| :--- | :---: | :---: | :---: | :---: |
| **True Negatives (TN)** (Correctly Retained) | 192 / 247 | 202 / 247 | 223 / 247 | **225 / 247** |
| **False Positives (FP)** (False Alarm) | 55 / 247 | 45 / 247 | 24 / 247 | **22 / 247** |
| **False Negatives (FN)** (Missed Churners) | **18 / 47** | 22 / 47 | 28 / 47 | 25 / 47 |
| **True Positives (TP)** (Detected Churners) | **29 / 47** | 25 / 47 | 19 / 47 | 22 / 47 |

### Cost-Benefit Evaluation:
- **Cost of False Negative:** \$30,000+ (Recruiting, onboarding, vacancy loss).
- **Cost of False Positive:** \$500 (1 hour HRBP conversation, pulse survey review).
- Logistic Regression minimized False Negatives to **18**, catching **61.7%** of actual departures.
- XGBoost minimized False Positives to **22**, achieving the highest efficiency when HR retention capacity is limited.

---

## 6. Hyperparameter Tuning Results

Grid search was executed across 5-fold stratified cross-validation on the ensemble architectures:

### 1. Tuned Random Forest
- **Best Parameters:** `class_weight='balanced'`, `max_depth=None`, `min_samples_split=5`, `n_estimators=200`
- **Tuned Test Accuracy:** 83.33%
- **Tuned Test Precision:** 47.22%
- **Tuned Test Recall:** 36.17%
- **Tuned Test ROC-AUC:** 0.7785

### 2. Tuned XGBoost
- **Best Parameters:** `learning_rate=0.1`, `max_depth=3`, `n_estimators=200`, `scale_pos_weight=5.19`, `subsample=0.8`
- **Tuned Test Accuracy:** 81.63%
- **Tuned Test Precision:** 42.22%
- **Tuned Test Recall:** 40.43%
- **Tuned Test ROC-AUC:** 0.7736

---

## 7. Regression Business Task: Predicting Employee Satisfaction

An optional business task was conducted to evaluate whether employee subjective sentiment (`JobSatisfaction`, rated 1 to 4) could be modeled as a continuous target from structural organizational features:

| Regression Algorithm | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Ridge Regression** ($\alpha = 1.0$) | 0.9607 | 1.1440 | -0.0353 |
| **Random Forest Regressor** ($n=150$, Depth=6) | **0.9565** | **1.1245** | **-0.0003** |

### Findings:
An $R^2 \approx 0$ indicates that demographic, tenure, and compensation features account for almost zero variance in self-reported job satisfaction scores. Employees at identical salary and experience levels report widely varying fulfillment, confirming that **satisfaction surveys must be captured directly as predictors rather than modeled as downstream dependent outputs.**

---

## 8. Final Model Recommendation for Production Deployment

For operational deployment in **Unit 5 (Interactive HR Dashboard & Early-Warning Engine)**:
- **Recommended Primary Model:** **Logistic Regression (Class Weighted)** for enterprise early-warning alerts where missing an exiting employee carries catastrophic financial risk.
- **Recommended Secondary Model:** **XGBoost Classifier** for targeted quarterly retention campaigns where HR intervention budgets and managerial bandwidth are constrained.
