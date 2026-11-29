# Project Roadmap & Implementation Schedule

**Project Title:** Employee Attrition Problem Definition, Predictive Modeling & Retention Operations  
**Track:** Advanced Data Science (AdDataScience)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Timeline:** 5 Structured Academic / Industry Units  

---

## 1. Project Milestone & Unit Progression Timeline

| Phase / Unit | Milestone Title | Primary Objectives & Technical Scope | Key Deliverables | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Unit 1** | **Problem Definition & Planning** | • Business case & HR analytics maturity mapping<br>• Stakeholder identification & impact analysis<br>• Feature dictionary & taxonomy (35 features)<br>• Exploratory Data Analysis & visual profiling<br>• Ethical governance & anti-bias charter | • Business Problem Statement<br>• Feature Dictionary (`.md` & `.csv`)<br>• Dataset Report with 5 figures<br>• Lifecycle Workflow Diagram<br>• Ethics & Fairness Report<br>• Executed EDA Notebook (`01_employee_attrition_eda.ipynb`) | **Completed (Current)** |
| **Unit 2** | **Data Preprocessing & Feature Engineering** | • Feature pruning (constant & ID columns)<br>• Skew transformation & RobustScaler<br>• Categorical encoding (One-Hot & Ordinal)<br>• Interaction feature engineering (TenureRatio, StagnationIndex)<br>• Class imbalance handling (SMOTE, Class Weights)<br>• Stratified 80/20 train/test partition | • Cleaned & Transformed Feature Matrices (`train.csv`, `test.csv`)<br>• Automated Preprocessing Pipeline (`pipeline.py`)<br>• Feature Engineering Analysis Notebook | *Upcoming* |
| **Unit 3** | **Model Architecture & Benchmarking** | • Train baseline classifier (Logistic Regression)<br>• Train ensemble tree models (Random Forest, Extra Trees)<br>• Train gradient boosting models (XGBoost, LightGBM, CatBoost)<br>• Hyperparameter optimization via Optuna (5-Fold Stratified CV)<br>• Model persistence (`.joblib` / `.pkl`) | • Model Performance Comparison Matrix<br>• ROC-AUC & PR-AUC Benchmark Curves<br>• Best Model Weights & Artifacts (`best_model.pkl`) | *Upcoming* |
| **Unit 4** | **Evaluation, Explainability & Ethical Audit** | • Cost-sensitive decision threshold optimization ($F_2$-Score maximization)<br>• Global & Local explainability via TreeSHAP and LIME<br>• Disparate Impact & Demographic Parity fairness evaluation across Gender and Age cohorts | • Model Evaluation & XAI Report<br>• SHAP Summary & Force Plots<br>• Algorithmic Fairness Audit Certificate | *Upcoming* |
| **Unit 5** | **Operational Deployment & Dashboard** | • Containerized REST API using FastAPI for real-time risk scoring<br>• Interactive HR Decision Console (Streamlit)<br>• Early-warning prescriptive intervention generation<br>• Comprehensive final project synthesis report | • Live FastAPI Service (`app.py`)<br>• Streamlit Web Dashboard (`dashboard.py`)<br>• Final Project Technical Report & Video Walkthrough | *Upcoming* |

---

## 2. Technology Stack & Architectural Standards

- **Core Programming Language:** Python 3.11+
- **Data Manipulation & Analysis:** `pandas`, `numpy`, `scipy`
- **Visualization & Profiling:** `matplotlib`, `seaborn`
- **Machine Learning & Modeling:** `scikit-learn`, `xgboost`, `lightgbm`, `imbalanced-learn`
- **Model Tuning:** `optuna`
- **Explainability & Responsible AI:** `shap`, `lime`, `fairlearn`
- **API & Serving:** `fastapi`, `uvicorn`, `pydantic`
- **Interactive UI & Dashboard:** `streamlit`
- **Version Control & Repository:** `git`, `GitHub`

---

## 3. Risk Management & Mitigation Matrix

| Identified Risk Factor | Probability | Impact | Proactive Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **Severe Class Imbalance (16% departures)** | High | High | Ban standard Accuracy metric; enforce PR-AUC, Recall for Class 1, and $F_2$-Score. Use SMOTE and class-weighted loss functions. |
| **Severe Multicollinearity (JobLevel vs MonthlyIncome $r=0.95$)** | High | Medium | Apply tree-based algorithms less sensitive to collinearity; utilize Ridge/Lasso regularization; compute Variance Inflation Factor (VIF). |
| **Data Leakage during Preprocessing** | Medium | Critical | Strictly encapsulate scalers, encoders, and imbalanced resampling within `scikit-learn` Pipelines fitted exclusively on training folds. |
| **Algorithmic Bias Against Protected Demographics** | Medium | High | Conduct formal disparate impact auditing; exclude sensitive attributes from direct decision boundaries; perform post-hoc equalized odds calibration. |
| **Model Degradation & Concept Drift** | Low | Medium | Establish retraining intervals; log operational retention intervention outcomes into closed-loop feedback storage. |
