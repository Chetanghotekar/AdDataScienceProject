# Employee Attrition Analytics Platform - REST API Documentation

## 1. Overview
The **Employee Attrition Analytics Platform REST API** delivers real-time machine learning inference, flight-risk scoring, batch predictive analytics, and automated retraining triggers. The scoring engine is powered by the top-performing model selected through benchmarking (Linear Discriminant Analysis / Deep MLP / Ensembles) trained on enterprise HRIS attributes.

- **Base URL**: `http://localhost:8000`
- **IBM Watson ML Endpoint**: `https://us-south.ml.cloud.ibm.com/ml/v4/deployments/wml-deploy-202611291853/predictions?version=2024-01-01`
- **Interactive OpenAPI Documentation**: `http://localhost:8000/docs`
- **Specification Format**: OpenAPI 3.1 / JSON Schema

---

## 2. Authentication & Headers
For local and containerized deployments:
```http
Content-Type: application/json
Accept: application/json
```
For IBM Watson Machine Learning Cloud deployments:
```http
Authorization: Bearer <IAM_ACCESS_TOKEN>
ML-Instance-ID: <WATSON_ML_INSTANCE_GUID>
Content-Type: application/json
```

---

## 3. API Endpoints

### 3.1 Health & Diagnostics
#### `GET /health`
Returns the operational health of the inference engine, verifying model serialization and preprocessor availability.

**Response (200 OK):**
```json
{
  "status": "HEALTHY",
  "model_loaded": true,
  "preprocessor_loaded": true,
  "watson_connected": true
}
```

---

### 3.2 Model Performance Metrics
#### `GET /metrics`
Retrieves the comparative benchmarking leaderboard across all 9 evaluated model architectures (Classical ML, Bayesian Classifiers, Discriminant Analysis, and Deep Neural Networks).

**Response (200 OK):**
```json
{
  "benchmarked_models_count": 9,
  "leaderboard": [
    {
      "model_name": "Linear Discriminant Analysis (LDA)",
      "roc_auc": 0.7697,
      "recall": 0.3875,
      "precision": 0.7381,
      "f1": 0.5082,
      "accuracy": 0.7959,
      "train_time_sec": 0.0267,
      "infer_latency_ms": 0.012
    },
    {
      "model_name": "Logistic Regression",
      "roc_auc": 0.7639,
      "recall": 0.6375,
      "precision": 0.4857,
      "f1": 0.5514,
      "accuracy": 0.7177,
      "train_time_sec": 0.0762,
      "infer_latency_ms": 0.015
    },
    {
      "model_name": "XGBoost",
      "roc_auc": 0.7516,
      "recall": 0.4500,
      "precision": 0.5000,
      "f1": 0.4737,
      "accuracy": 0.7279,
      "train_time_sec": 0.2138,
      "infer_latency_ms": 0.045
    },
    {
      "model_name": "Deep Neural Network (PyTorch MLP)",
      "roc_auc": 0.7342,
      "recall": 0.5625,
      "precision": 0.5000,
      "f1": 0.5294,
      "accuracy": 0.7279,
      "train_time_sec": 24.3221,
      "infer_latency_ms": 0.098
    }
  ]
}
```

---

### 3.3 Single Employee Flight-Risk Prediction
#### `POST /predict`
Scores an individual employee profile and generates flight probability, risk categorization, key drivers, and actionable HR retention recommendations.

**Request Payload:**
```json
{
  "Age": 32,
  "BusinessTravel": "Travel_Frequently",
  "DailyRate": 800,
  "Department": "Sales",
  "DistanceFromHome": 22,
  "Education": 3,
  "EducationField": "Marketing",
  "EnvironmentSatisfaction": 1,
  "Gender": "Male",
  "HourlyRate": 65,
  "JobInvolvement": 2,
  "JobLevel": 1,
  "JobRole": "Sales Representative",
  "JobSatisfaction": 1,
  "MaritalStatus": "Single",
  "MonthlyIncome": 2400,
  "MonthlyRate": 15000,
  "NumCompaniesWorked": 4,
  "OverTime": "Yes",
  "PercentSalaryHike": 12,
  "PerformanceRating": 3,
  "RelationshipSatisfaction": 2,
  "StockOptionLevel": 0,
  "TotalWorkingYears": 3,
  "TrainingTimesLastYear": 2,
  "WorkLifeBalance": 1,
  "YearsAtCompany": 1,
  "YearsInCurrentRole": 0,
  "YearsSinceLastPromotion": 0,
  "YearsWithCurrManager": 0
}
```

**Response (200 OK):**
```json
{
  "attrition_prediction": "Yes",
  "attrition_probability": 0.9324,
  "risk_tier": "High Risk",
  "risk_color": "#e53e3e",
  "key_drivers": [
    "Extensive Overtime workload",
    "Low Job Satisfaction (1/4)",
    "Suboptimal Environment Satisfaction (1/4)",
    "Challenged Work-Life Balance (1/4)"
  ],
  "retention_recommendations": [
    "Conduct workload rebalancing and offer compensatory time-off.",
    "Schedule 1-on-1 engagement interview to address core role friction points.",
    "Review workplace conditions and team dynamics."
  ],
  "model_name": "Linear Discriminant Analysis (LDA)"
}
```

---

### 3.4 Batch Employee Risk Assessment
#### `POST /batch_predict`
Scores an array of employee profiles simultaneously, returning aggregated organizational risk metrics and individual assessments.

**Request Payload:**
```json
{
  "employees": [
    {
      "Age": 29,
      "BusinessTravel": "Travel_Rarely",
      "Department": "Research & Development",
      "DistanceFromHome": 4,
      "Education": 4,
      "EducationField": "Life Sciences",
      "EnvironmentSatisfaction": 4,
      "Gender": "Female",
      "JobInvolvement": 3,
      "JobLevel": 2,
      "JobRole": "Research Scientist",
      "JobSatisfaction": 4,
      "MaritalStatus": "Married",
      "MonthlyIncome": 6200,
      "NumCompaniesWorked": 1,
      "OverTime": "No",
      "PercentSalaryHike": 16,
      "PerformanceRating": 3,
      "RelationshipSatisfaction": 4,
      "StockOptionLevel": 1,
      "TotalWorkingYears": 7,
      "TrainingTimesLastYear": 3,
      "WorkLifeBalance": 3,
      "YearsAtCompany": 5,
      "YearsInCurrentRole": 4,
      "YearsSinceLastPromotion": 1,
      "YearsWithCurrManager": 4
    }
  ]
}
```

**Response (200 OK):**
```json
{
  "total_employees_scored": 1,
  "predicted_attritions": 0,
  "projected_attrition_rate": 0.0,
  "risk_distribution": {
    "High Risk": 0,
    "Medium Risk": 0,
    "Low Risk": 1
  },
  "predictions": [
    {
      "attrition_prediction": "No",
      "attrition_probability": 0.0412,
      "risk_tier": "Low Risk",
      "risk_color": "#38a169",
      "key_drivers": [
        "Standard operational profile; no critical individual risk flags detected."
      ],
      "retention_recommendations": [
        "Maintain continuous engagement check-ins and recognize quarterly contributions."
      ],
      "model_name": "Linear Discriminant Analysis (LDA)"
    }
  ]
}
```

---

### 3.5 Automated Retraining Trigger
#### `POST /retrain`
Invokes the automated retraining workflow configured within IBM Watson Studio Jobs.

**Response (200 OK):**
```json
{
  "status": "SUBMITTED",
  "job_name": "HR_Attrition_Retrain_Job",
  "job_run_id": "job-run-48291",
  "orchestrator": "IBM Watson Studio Jobs API",
  "schedule": "Triggered via REST API Event",
  "estimated_duration_sec": 45,
  "message": "Automated retraining workflow initialized. Model validation and candidate deployment will proceed upon passing drift gates."
}
```

---

## 4. cURL Execution Snippets

### Predict Single Employee:
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "Age": 30,
       "BusinessTravel": "Travel_Rarely",
       "Department": "Sales",
       "DistanceFromHome": 10,
       "Education": 3,
       "EducationField": "Marketing",
       "EnvironmentSatisfaction": 2,
       "Gender": "Male",
       "JobInvolvement": 2,
       "JobLevel": 1,
       "JobRole": "Sales Representative",
       "JobSatisfaction": 2,
       "MaritalStatus": "Single",
       "MonthlyIncome": 2800,
       "NumCompaniesWorked": 3,
       "OverTime": "Yes",
       "PercentSalaryHike": 13,
       "PerformanceRating": 3,
       "RelationshipSatisfaction": 2,
       "StockOptionLevel": 0,
       "TotalWorkingYears": 4,
       "TrainingTimesLastYear": 2,
       "WorkLifeBalance": 2,
       "YearsAtCompany": 2,
       "YearsInCurrentRole": 1,
       "YearsSinceLastPromotion": 0,
       "YearsWithCurrManager": 1
     }'
```

### Health Check:
```bash
curl -X GET "http://localhost:8000/health"
```
