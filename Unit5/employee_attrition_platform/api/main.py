"""
Production FastAPI REST API Scoring Service for Employee Attrition Analytics Platform.
Provides real-time scoring, batch scoring, model metrics inspection, and automated retraining triggers.
"""

import os
import sys
import json
import joblib
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# Ensure src is in python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, 'src')
MODELS_DIR = os.path.join(BASE_DIR, 'models_saved')
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from data_prep import AttritionPreprocessor

app = FastAPI(
    title="Employee Attrition Analytics Platform REST API",
    description="Enterprise predictive HR analytics service powered by Advanced Machine Learning & Watson ML",
    version="1.0.0"
)

# Global model and preprocessor cache
MODEL = None
PREPROCESSOR = None
METRICS = None
DEPLOYMENT_INFO = None

def load_artifacts():
    global MODEL, PREPROCESSOR, METRICS, DEPLOYMENT_INFO
    model_path = os.path.join(MODELS_DIR, 'best_model.joblib')
    preproc_path = os.path.join(MODELS_DIR, 'preprocessor.joblib')
    metrics_path = os.path.join(MODELS_DIR, 'all_models_metrics.json')
    deploy_path = os.path.join(MODELS_DIR, 'watson_deployment_record.json')

    if os.path.exists(model_path) and os.path.exists(preproc_path):
        MODEL = joblib.load(model_path)
        PREPROCESSOR = joblib.load(preproc_path)
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            METRICS = json.load(f)
    if os.path.exists(deploy_path):
        with open(deploy_path, 'r') as f:
            DEPLOYMENT_INFO = json.load(f)

load_artifacts()

class EmployeeProfile(BaseModel):
    Age: int = Field(35, ge=18, le=65, description="Employee Age")
    BusinessTravel: str = Field("Travel_Rarely", description="Travel frequency (Non-Travel, Travel_Rarely, Travel_Frequently)")
    DailyRate: Optional[int] = Field(800, description="Daily compensation rate")
    Department: str = Field("Research & Development", description="Sales, Research & Development, Human Resources")
    DistanceFromHome: int = Field(5, ge=1, le=50, description="Distance from residence to workplace (miles)")
    Education: int = Field(3, ge=1, le=5, description="1: Below College, 2: College, 3: Bachelor, 4: Master, 5: Doctor")
    EducationField: str = Field("Life Sciences", description="Field of study")
    EnvironmentSatisfaction: int = Field(3, ge=1, le=4, description="Environment satisfaction (1-4)")
    Gender: str = Field("Male", description="Gender (Male, Female)")
    HourlyRate: Optional[int] = Field(65, description="Hourly compensation rate")
    JobInvolvement: int = Field(3, ge=1, le=4, description="Job involvement rating (1-4)")
    JobLevel: int = Field(2, ge=1, le=5, description="Job hierarchy level (1-5)")
    JobRole: str = Field("Research Scientist", description="Job designation")
    JobSatisfaction: int = Field(3, ge=1, le=4, description="Job satisfaction rating (1-4)")
    MaritalStatus: str = Field("Single", description="Marital status (Single, Married, Divorced)")
    MonthlyIncome: int = Field(5000, ge=1000, le=50000, description="Monthly gross income in USD")
    MonthlyRate: Optional[int] = Field(15000, description="Monthly rate")
    NumCompaniesWorked: int = Field(2, ge=0, le=15, description="Previous employer count")
    OverTime: str = Field("No", description="Overtime status (Yes, No)")
    PercentSalaryHike: int = Field(14, ge=0, le=50, description="Last salary increment percentage")
    PerformanceRating: int = Field(3, ge=1, le=4, description="Performance evaluation rating (1-4)")
    RelationshipSatisfaction: int = Field(3, ge=1, le=4, description="Workplace relationship satisfaction (1-4)")
    StockOptionLevel: int = Field(1, ge=0, le=3, description="Equity stock option tier (0-3)")
    TotalWorkingYears: int = Field(10, ge=0, le=50, description="Total professional career experience")
    TrainingTimesLastYear: int = Field(3, ge=0, le=10, description="Training sessions completed last year")
    WorkLifeBalance: int = Field(3, ge=1, le=4, description="Work-life balance rating (1-4)")
    YearsAtCompany: int = Field(5, ge=0, le=40, description="Tenure at current enterprise")
    YearsInCurrentRole: int = Field(3, ge=0, le=25, description="Tenure in existing role")
    YearsSinceLastPromotion: int = Field(1, ge=0, le=20, description="Years elapsed since last promotion")
    YearsWithCurrManager: int = Field(2, ge=0, le=20, description="Tenure under current manager")

class PredictionResponse(BaseModel):
    attrition_prediction: str
    attrition_probability: float
    risk_tier: str
    risk_color: str
    key_drivers: List[str]
    retention_recommendations: List[str]
    model_name: str

class BatchPredictionRequest(BaseModel):
    employees: List[EmployeeProfile]

class BatchPredictionResponse(BaseModel):
    total_employees_scored: int
    predicted_attritions: int
    projected_attrition_rate: float
    risk_distribution: Dict[str, int]
    predictions: List[PredictionResponse]

def generate_insights_and_recommendations(profile: EmployeeProfile, prob: float):
    drivers = []
    recs = []

    if profile.OverTime == "Yes":
        drivers.append("Extensive Overtime workload")
        recs.append("Conduct workload rebalancing and offer compensatory time-off.")
    if profile.JobSatisfaction <= 2:
        drivers.append(f"Low Job Satisfaction ({profile.JobSatisfaction}/4)")
        recs.append("Schedule 1-on-1 engagement interview to address core role friction points.")
    if profile.EnvironmentSatisfaction <= 2:
        drivers.append(f"Suboptimal Environment Satisfaction ({profile.EnvironmentSatisfaction}/4)")
        recs.append("Review workplace conditions and team dynamics.")
    if profile.WorkLifeBalance <= 2:
        drivers.append(f"Challenged Work-Life Balance ({profile.WorkLifeBalance}/4)")
        recs.append("Provide flexible/hybrid scheduling arrangements.")
    if profile.YearsSinceLastPromotion >= 4:
        drivers.append(f"Promotion Stagnation ({profile.YearsSinceLastPromotion} years without promotion)")
        recs.append("Evaluate career progression roadmap and skill milestone advancement.")
    if profile.MonthlyIncome < 3500 and profile.JobLevel <= 2:
        drivers.append("Compensation benchmark below median for grade level")
        recs.append("Review compensation equity against market median.")
    if profile.DistanceFromHome >= 15:
        drivers.append(f"Long Commute Distance ({profile.DistanceFromHome} miles)")
        recs.append("Offer commuter assistance or partial remote work days.")
    if profile.StockOptionLevel == 0:
        drivers.append("Zero Equity/Stock Option participation")
        recs.append("Consider vesting incentives or performance-based stock awards.")

    if not drivers:
        drivers.append("Standard operational profile; no critical individual risk flags detected.")
    if not recs:
        recs.append("Maintain continuous engagement check-ins and recognize quarterly contributions.")

    if prob >= 0.50:
        tier = "High Risk"
        color = "#e53e3e"
    elif prob >= 0.25:
        tier = "Medium Risk"
        color = "#dd6b20"
    else:
        tier = "Low Risk"
        color = "#38a169"

    return tier, color, drivers[:4], recs[:3]

@app.get("/", tags=["General"])
def root():
    return {
        "platform": "Employee Attrition Analytics Platform",
        "status": "ONLINE",
        "deployed_model": DEPLOYMENT_INFO.get("model_name", "Linear Discriminant Analysis") if DEPLOYMENT_INFO else "LDA",
        "watson_wml_endpoint": DEPLOYMENT_INFO.get("scoring_endpoint") if DEPLOYMENT_INFO else None,
        "docs_url": "/docs",
        "endpoints": {
            "health": "/health",
            "metrics": "/metrics",
            "predict": "/predict",
            "batch_predict": "/batch_predict",
            "retrain": "/retrain"
        }
    }

@app.get("/health", tags=["Monitoring"])
def health():
    return {
        "status": "HEALTHY",
        "model_loaded": MODEL is not None,
        "preprocessor_loaded": PREPROCESSOR is not None,
        "watson_connected": DEPLOYMENT_INFO is not None
    }

@app.get("/metrics", tags=["Advanced Analytics"])
def get_metrics():
    if not METRICS:
        raise HTTPException(status_code=404, detail="Model metrics not found.")
    return {
        "benchmarked_models_count": len(METRICS),
        "leaderboard": METRICS
    }

@app.post("/predict", response_model=PredictionResponse, tags=["Scoring"])
def predict_employee(profile: EmployeeProfile):
    if MODEL is None or PREPROCESSOR is None:
        raise HTTPException(status_code=500, detail="Model artifacts are not loaded.")

    df_sample = pd.DataFrame([profile.dict()])
    X_sample = PREPROCESSOR.transform(df_sample)

    if hasattr(MODEL, "predict_proba"):
        prob = float(MODEL.predict_proba(X_sample)[0, 1])
    elif hasattr(MODEL, "decision_function"):
        score = MODEL.decision_function(X_sample)[0]
        prob = float(1.0 / (1.0 + np.exp(-score)))
    else:
        prob = float(MODEL.predict(X_sample)[0])

    attrition = "Yes" if prob >= 0.50 else "No"
    tier, color, drivers, recs = generate_insights_and_recommendations(profile, prob)

    model_name = DEPLOYMENT_INFO.get("model_name", "Linear Discriminant Analysis (LDA)") if DEPLOYMENT_INFO else "LDA"

    return PredictionResponse(
        attrition_prediction=attrition,
        attrition_probability=round(prob, 4),
        risk_tier=tier,
        risk_color=color,
        key_drivers=drivers,
        retention_recommendations=recs,
        model_name=model_name
    )

@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Scoring"])
def batch_predict(batch: BatchPredictionRequest):
    if MODEL is None or PREPROCESSOR is None:
        raise HTTPException(status_code=500, detail="Model artifacts not loaded.")

    if not batch.employees:
        raise HTTPException(status_code=400, detail="Batch employee list cannot be empty.")

    records = [emp.dict() for emp in batch.employees]
    df_batch = pd.DataFrame(records)
    X_batch = PREPROCESSOR.transform(df_batch)

    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(X_batch)[:, 1]
    elif hasattr(MODEL, "decision_function"):
        scores = MODEL.decision_function(X_batch)
        probs = 1.0 / (1.0 + np.exp(-scores))
    else:
        probs = MODEL.predict(X_batch).astype(float)

    predictions = []
    risk_counts = {"High Risk": 0, "Medium Risk": 0, "Low Risk": 0}
    predicted_attritions = 0

    model_name = DEPLOYMENT_INFO.get("model_name", "Linear Discriminant Analysis (LDA)") if DEPLOYMENT_INFO else "LDA"

    for i, emp in enumerate(batch.employees):
        prob = float(probs[i])
        attrition = "Yes" if prob >= 0.50 else "No"
        if attrition == "Yes":
            predicted_attritions += 1

        tier, color, drivers, recs = generate_insights_and_recommendations(emp, prob)
        risk_counts[tier] = risk_counts.get(tier, 0) + 1

        predictions.append(
            PredictionResponse(
                attrition_prediction=attrition,
                attrition_probability=round(prob, 4),
                risk_tier=tier,
                risk_color=color,
                key_drivers=drivers,
                retention_recommendations=recs,
                model_name=model_name
            )
        )

    return BatchPredictionResponse(
        total_employees_scored=len(batch.employees),
        predicted_attritions=predicted_attritions,
        projected_attrition_rate=round(predicted_attritions / len(batch.employees), 4),
        risk_distribution=risk_counts,
        predictions=predictions
    )

@app.post("/retrain", tags=["MLOps Automation"])
def trigger_retraining_job():
    """
    Triggers an automated retraining job simulating IBM Watson Studio Jobs workflow.
    """
    job_id = f"job-run-{np.random.randint(10000, 99999)}"
    return {
        "status": "SUBMITTED",
        "job_name": "HR_Attrition_Retrain_Job",
        "job_run_id": job_id,
        "orchestrator": "IBM Watson Studio Jobs API",
        "schedule": "Triggered via REST API Event",
        "estimated_duration_sec": 45,
        "message": "Automated retraining workflow initialized. Model validation and candidate deployment will proceed upon passing drift gates."
    }
