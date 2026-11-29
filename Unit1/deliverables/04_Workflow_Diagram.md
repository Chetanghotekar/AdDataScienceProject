# Workflow Diagram: End-to-End HR Analytics Machine Learning Lifecycle

**Project Title:** Employee Attrition Problem Definition and Planning  
**Course / Track:** Advanced Data Science (Unit 1)  
**Author:** Chetan Ghotekar  
**Repository:** [AdDataScienceProject](https://github.com/Chetanghotekar/AdDataScienceProject)  
**Methodology:** Industry Standard Adapted CRISP-DM for Enterprise People Analytics  

---

## 1. System Architecture & Lifecycle Diagram

The diagram below maps the complete progression of the Employee Attrition project across its foundational, analytical, modeling, evaluation, and operational phases.

```mermaid
flowchart TD
    subgraph PHASE1["PHASE 1: Business Understanding (Unit 1)"]
        A1["Business Problem Case<br/>(High Attrition Cost & Knowledge Drain)"] --> A2["Identify Business Stakeholders<br/>(CHRO, HRBPs, Managers, Employees)"]
        A2 --> A3["Formulate Machine Learning Framing<br/>(Supervised Binary Classification)"]
        A3 --> A4["Define Business & ML KPIs<br/>(Attrition Rate %, Recall >= 80%, F2, PR-AUC)"]
    end

    subgraph PHASE2["PHASE 2: Data Ingestion & Understanding (Unit 1)"]
        B1["Load Raw HR Data<br/>(1,470 Rows x 35 Columns)"] --> B2["Feature Taxonomy & Dictionary<br/>(Categorize Numerical, Categorical, Target)"]
        B2 --> B3["Data Quality Audit<br/>(0 Nulls, Flag Constant/ID Columns)"]
        B3 --> B4["Imbalance Analysis<br/>(16.12% Departed vs 83.88% Retained)"]
    end

    subgraph PHASE3["PHASE 3: Exploratory Data Analysis (Unit 1)"]
        C1["Univariate & Density Analysis<br/>(Age, MonthlyIncome, Tenure)"] --> C2["Categorical Rate Comparisons<br/>(OverTime, Department, JobRole)"]
        C2 --> C3["Multicollinearity & Correlations<br/>(JobLevel vs Income r=0.95, OverTime r=0.25)"]
        C3 --> C4["Formulate Retention Hypotheses<br/>(Burnout, Wage Deficit, Early-Tenure Cliff)"]
    end

    subgraph PHASE4["PHASE 4: Preprocessing & Feature Engineering (Unit 2)"]
        D1["Column Pruning<br/>(Drop EmployeeCount, StandardHours, Over18, ID)"] --> D2["Categorical Encoding<br/>(One-Hot Nominal, Ordinal Mapping)"]
        D2 --> D3["Engineered Features<br/>(TenureRatio, StagnationIndex, IncomePerYear)"]
        D3 --> D4["Train/Test Stratified Split<br/>(80/20 Stratified Partition)"]
        D4 --> D5["Feature Scaling & Resampling<br/>(RobustScaler + SMOTE / Class Weights)"]
    end

    subgraph PHASE5["PHASE 5: Model Development & Benchmarking (Unit 3)"]
        E1["Baseline Model<br/>(Logistic Regression)"] --> E2["Ensemble Tree Models<br/>(Random Forest, Extra Trees)"]
        E2 --> E3["Gradient Boosted Trees<br/>(XGBoost, LightGBM, CatBoost)"]
        E3 --> E4["Hyperparameter Optimization<br/>(Stratified 5-Fold CV via Optuna)"]
    end

    subgraph PHASE6["PHASE 6: Evaluation, Explainability & Ethics (Unit 4)"]
        F1["Multi-Metric Evaluation<br/>(PR-AUC, ROC-AUC, Recall@K, F2-Score)"] --> F2["Cost-Sensitive Decision Threshold<br/>(False Negative Cost vs False Positive Cost)"]
        F2 --> F3["Model Explainability (XAI)<br/>(Global & Local SHAP / LIME Value Decomposition)"]
        F3 --> F4["Ethical Fairness Audit<br/>(Demographic Parity & Equalized Odds for Gender/Age)"]
    end

    subgraph PHASE7["PHASE 7: Operational Deployment & HR Action (Unit 5)"]
        G1["FastAPI Inference Microservice<br/>(REST API for Flight Risk Scoring)"] --> G2["Interactive HR Dashboard<br/>(Streamlit / PowerBI Decision Console)"]
        G2 --> G3["Automated Early-Warning Engine<br/>(Prescriptive Retention Intervention Triggers)"]
        G3 --> G4["Closed-Loop Human-in-the-Loop Review<br/>(HRBP Retains Final Decision Authority)"]
    end

    PHASE1 --> PHASE2
    PHASE2 --> PHASE3
    PHASE3 --> PHASE4
    PHASE4 --> PHASE5
    PHASE5 --> PHASE6
    PHASE6 --> PHASE7
```

---

## 2. Detailed Phase Breakdown & Governance

### Phase 1: Business Understanding (Unit 1 - Current)
- **Goal:** Align technical data science deliverables with organizational ROI.
- **Key Inputs:** Executive briefings, human resources turnover metrics, industry financial benchmarks.
- **Key Outputs:** Formal Business Problem Statement, Stakeholder Map, Target KPIs, and Ethical Framework.

### Phase 2: Data Understanding & Feature Dictionary (Unit 1 - Current)
- **Goal:** Complete exhaustive inventory and quality auditing of HR attributes.
- **Key Inputs:** IBM HR dataset (`employee_attrition.csv`).
- **Key Outputs:** 35-feature data dictionary, column taxonomy, sanity verification (0 nulls), identification of zero-variance features.

### Phase 3: Exploratory Data Analysis & Hypothesis Generation (Unit 1 - Current)
- **Goal:** Uncover underlying behavioral patterns, risk factors, and collinearities.
- **Key Visualizations:** Class distribution donut chart, kernel density continuous distributions, categorical attrition rate barplots, Pearson correlation matrix.
- **Deliverable:** Fully executed Jupyter Notebook `01_employee_attrition_eda.ipynb` and Dataset Report.

### Phase 4: Preprocessing & Feature Engineering (Unit 2 - Upcoming)
- **Goal:** Transform raw tabular data into machine-learning-ready feature matrices without data leakage.
- **Pipeline Modules:**
  - Feature Pruning (removing constant and ID columns).
  - Robust scaling for continuous skewed variables.
  - One-hot encoding for nominal features; ordinal integer mapping for satisfaction scales.
  - Interaction engineering (e.g., tenure-to-career ratios, income-to-experience indices).
  - Class balancing using SMOTE and class-weighted cost matrices.

### Phase 5: Predictive Modeling & Tuning (Unit 3 - Upcoming)
- **Goal:** Train and validate diverse model families.
- **Algorithms Evaluated:** Regularized Logistic Regression, Support Vector Machines, Random Forest, XGBoost, and LightGBM.
- **Validation Protocol:** Stratified 5-Fold Cross-Validation with Optuna hyperparameter optimization.

### Phase 6: Evaluation, Explainability & Ethical Audit (Unit 4 - Upcoming)
- **Goal:** Ensure predictions are accurate, interpretable, and unbiased.
- **Methods:** PR-AUC and $F_2$-Score maximization; SHAP (SHapley Additive exPlanations) values to explain individual risk drivers; Disparate Impact auditing on protected attributes (Gender, Age).

### Phase 7: Deployment & Retention Interventions (Unit 5 - Upcoming)
- **Goal:** Deliver operational value to business stakeholders.
- **Components:** Containerized API microservice, interactive HR dashboard, and a closed-loop Human-in-the-Loop retention decision workflow.

---

## 3. Human-in-the-Loop (HITL) Retention Intervention Workflow

A vital component of the workflow is ensuring algorithmic predictions never trigger automated punitive actions. The operational intervention loop follows strict ethical boundaries:

```
[ Predictive Model ]
         │
         ▼
[ Calculates Flight Risk Probability & Top 3 SHAP Drivers ]
         │
         ▼ (Probability > Optimal Threshold, e.g., 0.38)
[ Generates Confidential Alert to Assigned HR Business Partner ]
         │
         ▼
[ HRBP Conducts Confidential 1-on-1 Stay Conversation ]
  ├── Confirms Work-Life Balance Strain? ──> Workload Adjustment
  ├── Confirms Compensation Stagnation?  ──> Off-Cycle Market Review
  └── Confirms Career Growth Ceiling?    ──> Mentorship / Project Transfer
         │
         ▼
[ Outcome Logged to Feedback Loop to Continuously Retrain Algorithm ]
```
