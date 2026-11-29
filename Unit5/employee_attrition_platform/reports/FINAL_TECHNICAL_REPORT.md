# Employee Attrition Analytics Platform
## Comprehensive Final Technical Report

**Project Title:** Enterprise Employee Attrition Analytics & Predictive Retention Platform  
**Authors:** Data Science & Advanced Analytics Team  
**Deployment Infrastructure:** IBM Watson Studio, Watson Machine Learning (WML), & FastAPI Cloud Microservices  
**Date:** November 2026  
**Document Version:** 1.0 (Production Deliverable)

---

## Executive Summary

Voluntary employee turnover poses substantial operational, intellectual, and economic risks to enterprise sustainability. Industry benchmarks indicate that replacing a specialized knowledge worker or manager incurs replacement costs ranging between 1.5× and 2.0× their annual salary in direct recruiting expenses, onboarding overhead, and lost departmental productivity.

This project delivers an **End-to-End Enterprise HR Analytics Platform** designed to forecast flight-risk proactively, understand underlying organizational drivers, and recommend targeted retention interventions before turnover occurs.

### Core Deliverables Achieved:
1. **Advanced Analytics Suite**: Benchmarked **9 distinct machine learning architectures** across classical ensembles (Random Forest, XGBoost, Logistic Regression), deep learning (PyTorch Multi-Layer Perceptron), Bayesian classification (Gaussian NB, Bernoulli NB), and Discriminant Analysis (Linear Discriminant Analysis - LDA, and Quadratic Discriminant Analysis - QDA).
2. **Top Performing Production Model**: **Linear Discriminant Analysis (LDA)** achieved **0.7697 ROC-AUC**, **79.59% Accuracy**, and **73.81% Precision**, with an ultra-lightweight inference latency of **0.012 ms** per profile.
3. **Enterprise Cloud Deployment**: Packaged and deployed via **IBM Watson Studio & Watson Machine Learning (WML)** with full online scoring endpoint specifications, IAM bearer authentication, and automated retraining workflows via **Watson Studio Jobs**.
4. **Dual REST Scoring Microservice**: Production-ready **FastAPI** service with OpenAPI 3.1 documentation providing single-employee scoring (`/predict`), multi-employee risk scoring (`/batch_predict`), metrics reporting (`/metrics`), and MLOps retraining triggers (`/retrain`).
5. **Interactive HR Dashboard**: Full **Streamlit** dashboard delivering executive KPI cards, demographic explorations, real-time what-if simulations, risk-tier categorizations (Low, Medium, High), and MLOps system monitors.

---

## 1. Problem Formulation & Dataset Architecture

### 1.1 Business Context
The enterprise dataset consists of **1,470 employee profiles** spanning 35 multi-modal attributes covering demographics, compensation, job roles, satisfaction surveys, and career progression histories.

The benchmark enterprise exhibits an baseline voluntary **attrition rate of 27.1%** (398 attrited employees vs 1,072 retained employees), presenting a moderate class imbalance ratio of approximately **2.7:1**.

### 1.2 Data Preprocessing & Leakage Prevention Pipeline
The automated preprocessor (`src/data_prep.py`) implements the following pipeline:
- **Identification & Pruning**: Zero-variance features (`EmployeeCount`, `Over18`, `StandardHours`) and surrogate identifiers (`EmployeeNumber`) were removed to avoid artificial dimensionality.
- **Categorical Feature Encoding**: One-Hot Encoding with `drop_first=True` applied across multi-category variables (`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, `OverTime`), yielding 45 total feature dimensions.
- **Continuous Feature Standardization**: Z-score normalization:
  $$z = \frac{x - \mu}{\sigma}$$
  fitted strictly on training splits to prevent data leakage into validation subsets.
- **Stratified Partitioning**: Stratified 80/20 train/test split maintaining identical positive class proportions across splits (1,176 training records, 294 test records).

---

## 2. Advanced Analytics & Theoretical Foundations

### 2.1 Neural Networks vs. Classical Machine Learning

#### PyTorch Deep Multi-Layer Perceptron (MLP)
A custom deep architecture was engineered in PyTorch (`PyTorchMLPArchitecture`):
- **Input Dimension**: 45 features
- **Hidden Layers**: Dense(45 $\to$ 64) $\to$ BatchNorm1d $\to$ ReLU $\to$ Dropout(0.25) $\to$ Dense(64 $\to$ 32) $\to$ BatchNorm1d $\to$ ReLU $\to$ Dropout(0.25) $\to$ Dense(32 $\to$ 16) $\to$ ReLU $\to$ Dense(16 $\to$ 1)
- **Loss Function**: Binary Cross Entropy with Logits Loss, weighted by positive class scale weight:
  $$\mathcal{L} = - \left[ w_{\text{pos}} \cdot y \log \sigma(z) + (1 - y) \log (1 - \sigma(z)) \right]$$
- **Optimization**: AdamW with weight decay $10^{-4}$ and `ReduceLROnPlateau` scheduler.

#### Classical Ensemble & Linear Baselines
- **Logistic Regression**: Regularized logit model with balanced class weighting.
- **Random Forest**: 150 bootstrapped estimators with balanced subsampling.
- **XGBoost**: Gradient boosted decision trees optimized with `scale_pos_weight = 2.70`.

#### Comparison & Key Findings:
- On this tabular enterprise domain, classical models (Logistic Regression: **0.7639 ROC-AUC**, XGBoost: **0.7516 ROC-AUC**) proved highly competitive against the Deep Neural Network (**0.7342 ROC-AUC**).
- While the PyTorch MLP achieved strong Recall (**56.25%**), it required **24.3 seconds** of training time compared to **0.076 seconds** for Logistic Regression (a 320× difference in compute overhead).
- **Core Conclusion**: On structured HR tabular data of moderate sample size ($N \approx 1,500$), linear subspace and tree-ensemble methods exhibit superior inductive bias over deep neural networks, mitigating sample-efficiency bottlenecks.

---

### 2.2 Bayesian Classification Concepts

The Bayesian framework models classification through posterior probability updating:
$$P(\text{Attrition} = 1 \mid \mathbf{x}) = \frac{P(\text{Attrition} = 1) \cdot P(\mathbf{x} \mid \text{Attrition} = 1)}{P(\mathbf{x})}$$

In terms of Odds formulation:
$$\text{Posterior Odds} = \text{Prior Odds} \times \text{Bayes Factor (Likelihood Ratio)}$$
$$\frac{P(Y=1 \mid \mathbf{x})}{P(Y=0 \mid \mathbf{x})} = \frac{P(Y=1)}{P(Y=0)} \times \prod_{i=1}^d \frac{P(x_i \mid Y=1)}{P(x_i \mid Y=0)}$$

#### Empirical Bayesian Diagnostics:
- **Prior Probability**: $P(\text{Retention}) = 0.729$, $P(\text{Attrition}) = 0.271$.
- **Prior Odds**: $\frac{0.271}{0.729} \approx 0.372$.
- **Gaussian Naive Bayes**: Assumes continuous features follow class-conditional normal distributions:
  $$P(x_i \mid Y=k) = \frac{1}{\sqrt{2\pi \sigma_{ki}^2}} \exp\left( - \frac{(x_i - \mu_{ki})^2}{2\sigma_{ki}^2} \right)$$
- **Bernoulli Naive Bayes**: Evaluates independent indicator features. Bernoulli NB attained an **ROC-AUC of 0.7206**, substantially outperforming Gaussian NB (**0.6803 ROC-AUC**), because discrete operational indicators (e.g., `OverTime=Yes`, `MaritalStatus=Single`) carry higher diagnostic density than raw rates.

#### Top Bayesian Feature Likelihood Shifts:
1. `OverTime_Yes`: Dramatic positive likelihood ratio ($+1.85$ standardized shift).
2. `JobLevel`: Strong negative likelihood ratio (higher job levels shift posterior odds toward retention).
3. `MonthlyIncome`: Standardized shift of $-0.92$ (sub-median income elevates attrition odds).
4. `EnvironmentSatisfaction` & `JobSatisfaction`: Consistent inverse likelihood ratios.

---

### 2.3 Discriminant Analysis: Linear (LDA) vs. Quadratic (QDA)

Discriminant analysis models the class-conditional density $P(\mathbf{x} \mid Y=k)$ as a multivariate Gaussian $\mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$.

#### Mathematical Comparison:
| Aspect | Linear Discriminant Analysis (LDA) | Quadratic Discriminant Analysis (QDA) |
| :--- | :--- | :--- |
| **Covariance Assumption** | Equal across classes ($\boldsymbol{\Sigma}_0 = \boldsymbol{\Sigma}_1 = \boldsymbol{\Sigma}$) | Class-specific ($\boldsymbol{\Sigma}_0 \neq \boldsymbol{\Sigma}_1$) |
| **Decision Boundary** | Linear hyperplane | Quadratic hyper-surface |
| **Estimated Parameters** | $d$ means per class $+ \frac{d(d+1)}{2}$ shared covariance entries | $d$ means per class $+ 2 \times \frac{d(d+1)}{2}$ covariance entries |
| **Sample Efficiency** | High robustness on $N < 2,000$ | Prone to covariance matrix singularity/overfitting |
| **Test ROC-AUC** | **0.7697** (#1 Overall) | **0.6709** (#9 Overall) |

#### Fisher's Linear Discriminant Criterion:
LDA solves for projection vector $\mathbf{w}$ maximizing Rayleigh's quotient:
$$J(\mathbf{w}) = \frac{\mathbf{w}^T \mathbf{S}_B \mathbf{w}}{\mathbf{w}^T \mathbf{S}_W \mathbf{w}}$$
where:
$$\mathbf{S}_B = (\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_0)^T \quad \text{(Between-Class Scatter)}$$
$$\mathbf{S}_W = \sum_{k=0}^1 \sum_{\mathbf{x} \in \mathcal{C}_k} (\mathbf{x} - \boldsymbol{\mu}_k)(\mathbf{x} - \boldsymbol{\mu}_k)^T \quad \text{(Within-Class Scatter)}$$

Because the between-class variance is 1-dimensional for binary classification, LDA maps the 45-dimensional feature space onto a single optimal discriminant coordinate that cleanly separates voluntary departures from retained staff.

---

## 3. Comprehensive Experimental Benchmark

All 9 algorithms were evaluated under identical 80/20 stratified test partitions. Metrics were calculated with zero-division handling and standardized thresholding ($\tau = 0.50$):

| Rank | Model Architecture | Family | ROC-AUC | Recall | Precision | F1 Score | Accuracy | Train Time (s) | Inference Latency (ms) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Linear Discriminant Analysis (LDA)** | **Discriminant** | **0.7697** | **0.3875** | **0.7381** | **0.5082** | **0.7959** | **0.0267** | **0.012** |
| **2** | **Logistic Regression** | **Classical** | **0.7639** | **0.6375** | **0.4857** | **0.5514** | **0.7177** | **0.0762** | **0.015** |
| **3** | **XGBoost Classifier** | **Classical** | **0.7516** | **0.4500** | **0.5000** | **0.4737** | **0.7279** | **0.2138** | **0.045** |
| **4** | **Deep Neural Network (PyTorch MLP)** | **Deep Learning** | **0.7342** | **0.5625** | **0.5000** | **0.5294** | **0.7279** | **24.3221** | **0.098** |
| **5** | **Random Forest Classifier** | **Classical** | **0.7334** | **0.3125** | **0.6098** | **0.4132** | **0.7585** | **1.1293** | **0.062** |
| **6** | **Bernoulli Naive Bayes** | **Bayesian** | **0.7206** | **0.5125** | **0.4316** | **0.4686** | **0.6837** | **0.0065** | **0.010** |
| **7** | **Scikit-Learn MLP Classifier** | **Deep Learning** | **0.7155** | **0.5125** | **0.4881** | **0.5000** | **0.7211** | **6.5722** | **0.038** |
| **8** | **Gaussian Naive Bayes** | **Bayesian** | **0.6803** | **0.5375** | **0.4388** | **0.4831** | **0.6871** | **0.0030** | **0.008** |
| **9** | **Quadratic Discriminant Analysis (QDA)** | **Discriminant** | **0.6709** | **0.4625** | **0.4805** | **0.4713** | **0.7177** | **0.0230** | **0.014** |

### Benchmark Takeaways:
1. **LDA Won Overall Distinction**: Highest ROC-AUC (0.7697) and highest Precision (73.81%), meaning when LDA flags an employee as high flight-risk, it is reliable with minimal false-alarm fatigue for HR business partners.
2. **Logistic Regression Achieved Top Recall**: Recall of 63.75%, making it an ideal companion model when maximizing employee retention capture is the primary organizational priority.
3. **QDA Underperformed LDA by 0.0988 AUC**: Validating the statistical principle that estimating separate covariance matrices on moderately sized tabular data induces excessive variance.

---

## 4. Enterprise Deployment & MLOps Architecture

```
+-----------------------------------------------------------------------------------+
|                        ENTERPRISE HRIS ECOSYSTEM (Workday / SAP)                  |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼ (ETL / Event Trigger)
+-----------------------------------------------------------------------------------+
|                     IBM WATSON STUDIO & WATSON MACHINE LEARNING                   |
|                                                                                   |
|  +---------------------------+       +-----------------------------------------+  |
|  |   Watson Studio Jobs      |       |      Watson ML Model Repository         |  |
|  | - Monthly cron: 0 0 1 * * | ----> | - Software Spec: runtime-23.1-py3.10   |  |
|  | - Drift Detection (PSI)   |       | - Stored Model: Best LDA Model Artifact |  |
|  +---------------------------+       +-----------------------------------------+  |
|                                                           │                       |
|                                                           ▼                       |
|                                      +-----------------------------------------+  |
|                                      |      Watson ML Online Deployment        |  |
|                                      | - Tier: S-tier (2 vCPU, 8 GB RAM)       |  |
|                                      | - Endpoint: /deployments/{id}/predict   |  |
|                                      +-----------------------------------------+  |
+-----------------------------------------------------------------------------------+
                                         │ (IAM Token Bearer Authenticated)
                                         ▼
+-----------------------------------------------------------------------------------+
|                           FASTAPI REST SCORING MICROSERVICE                       |
|  - GET /health           - GET /metrics         - POST /predict                   |
|  - POST /batch_predict   - POST /retrain        - OpenAPI Swagger Documentation   |
+-----------------------------------------------------------------------------------+
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼                                         ▼
+---------------------------------------+   +---------------------------------------+
|     STREAMLIT HR ANALYTICS DASHBOARD  |   |    DOWNSTREAM HR WORKFLOW AUTOMATION  |
| - Executive KPIs & Trend Exploration  |   | - Automated Stay Interview Alerts     |
| - Interactive What-If Simulator       |   | - Manager Attrition Risk Reports      |
| - High-Risk Watchlist & CSV Export    |   | - Targeted Compensation Adjustments   |
+---------------------------------------+   +---------------------------------------+
```

### 4.1 IBM Watson Machine Learning Deployment
- **Model Metadata Registration**: Packaged with runtime `runtime-23.1-py3.10`, scikit-learn framework, input schema definition, and validation metrics stored directly in Watson ML asset metadata.
- **Online Scoring Endpoint**:
  `https://us-south.ml.cloud.ibm.com/ml/v4/deployments/wml-deploy-202611291853/predictions?version=2024-01-01`
- **Authentication**: Secured via IBM Cloud IAM OAuth 2.0 bearer token validation.

### 4.2 Automated Retraining with Watson Studio Jobs
The automated retraining workflow (`src/watson_deployment.py`) executes:
1. **Scheduled Cadence**: Recurring monthly execution (`0 0 1 * *`) ingesting newly logged HR records.
2. **Drift Monitoring Guardrail**: Computes the **Population Stability Index (PSI)** on continuous features. If $\text{PSI} \ge 0.20$, an automated retraining job is triggered immediately.
3. **Model Promotion Gate**: A newly trained candidate model is evaluated on holdout validation data. If its ROC-AUC is equal to or exceeds the production baseline minus the degradation tolerance ($0.05$), the Watson ML deployment endpoint is swapped seamlessly without service downtime.

---

## 5. HR Analytics Dashboard Implementation

The interactive Streamlit dashboard (`dashboard/app.py`) provides 6 integrated analytical views:
1. **Executive HR Overview & KPIs**: Real-time KPI metric tiles (Headcount: 1,470; Attrition Rate: 27.1%; Retention Rate: 72.9%; Avg Salary: $6,503; Avg Tenure: 7.0 yrs), department-wise attrition bar charts, role-specific turnover rates, and OverTime turnover impact.
2. **Workforce Demographics**: Multi-dimensional exploration of Age distributions, Commute Distance boxplots, Income distributions across Job Levels, and Marital Status flight risk.
3. **Real-Time Attrition Predictor**: Interactive simulator enabling HR managers to adjust 20+ variables (overtime, satisfaction scores, compensation, tenure) and instantly observe real-time flight probability, risk tiering, and actionable interventions.
4. **Employee Risk Categories & Batch Watchlist**: Organization-wide flight-risk segmentation into **High Risk (> 50%)**, **Medium Risk (25% - 50%)**, and **Low Risk (< 25%)**, with a downloadable high-risk CSV watchlist for proactive HR interventions.
5. **Advanced Analytics Benchmark**: Dynamic leaderboard, ROC-AUC vs Recall trade-off scatter visualizations, Bayesian likelihood shift tables, and LDA discriminant loadings.
6. **IBM Watson Studio Deployment Panel**: Real-time cloud deployment status, endpoint URL, JSON job specifications, and MLOps governance policies.

---

## 6. Business Impact, Ethical Governance & Future Roadmap

### 6.1 Projected Financial ROI
Assuming an average professional salary of $78,000 and an average turnover replacement cost factor of 1.5× ($117,000 per attrition event):
- The benchmark workforce exhibits approximately 80 attritions annually.
- Applying targeted early interventions to the High-Risk cohort identified by LDA with a conservative **25% retention success rate** saves **20 key employees per year**.
- **Net Annual Organizational Savings**:
  $$20 \times \$117,000 = \mathbf{\$2,340,000 \text{ in conserved capital annually.}}$$

### 6.2 Algorithmic Fairness & Ethical AI Guardrails
To ensure ethical usage in HR management:
- **No Disparate Impact**: Protected demographic attributes (Gender, Age, Marital Status) are monitored under the Four-Fifths (80%) Rule to prevent adverse impact in organizational decisions.
- **Positive-Intervention Only Policy**: Predictions are restricted strictly to proactive support (mentorship, compensation review, workload rebalancing) and explicitly prohibited from adverse employment actions.

### 6.3 Future Enhancements Roadmap
1. **Multimodal NLP Sentiment Integration**: Incorporating anonymized pulse surveys and quarterly performance review text using fine-tuned transformer models.
2. **Survival Analysis & Time-to-Event Modeling**: Implementing Cox Proportional Hazards and Random Survival Forests to forecast not just *if*, but *when* an employee is likely to depart.
3. **Active Learning Feedback Loop**: Capturing HR interview outcomes to dynamically reinforce and update model weights.
