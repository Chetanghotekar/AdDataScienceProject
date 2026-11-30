"""Attrition scoring REST API (FastAPI).

Run:   uvicorn api.app:app --port 8000          (from the project root)
Docs:  http://localhost:8000/docs   (Swagger UI)   |   /redoc

Two prediction styles are offered so the same client works locally and against Watson Machine Learning:
  * POST /v1/predict                         - friendly JSON (records -> probability, risk band, top factors)
  * POST /ml/v4/deployments/local/predictions - Watson ML compatible payload {"input_data":[{"fields":[..],"values":[[..]]}]}
Set API_KEY in the environment to require the header  X-API-Key.
"""
import json
import os
import sys
from pathlib import Path
from typing import Any, List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hr_preprocessing  # noqa: E402,F401  (needed so joblib can unpickle custom transformers)

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "attrition_model.joblib"))
META_PATH = Path(os.getenv("METRICS_PATH", ROOT / "models" / "model_metrics.json"))

app = FastAPI(
    title="Employee Attrition Scoring API",
    version="1.0.0",
    description="Predicts the probability that an employee leaves within the observation window and assigns a "
                "Low / Medium / High risk band. Missing fields are allowed - they are imputed by the model pipeline.",
)

_model = None
_meta = None


def get_model():
    global _model, _meta
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, f"Model file not found: {MODEL_PATH}. Run `python src/train.py` first.")
        _model = joblib.load(MODEL_PATH)
        _meta = json.loads(META_PATH.read_text())
    return _model, _meta


def check_key(x_api_key: Optional[str] = Header(default=None)):
    expected = os.getenv("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(401, "Invalid or missing X-API-Key header")


# ------------------------------------------------------------------ schemas
class Employee(BaseModel):
    """One employee record. All fields optional (missing values are imputed)."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "EmployeeNumber": 1001, "Age": 29, "BusinessTravel": "Travel_Frequently", "DailyRate": 800,
        "Department": "Sales", "DistanceFromHome": 22, "Education": 3, "EducationField": "Marketing",
        "EnvironmentSatisfaction": 1, "Gender": "Male", "HourlyRate": 60, "JobInvolvement": 2, "JobLevel": 1,
        "JobRole": "Sales Representative", "JobSatisfaction": 2, "MaritalStatus": "Single", "MonthlyIncome": 2800,
        "MonthlyRate": 12000, "NumCompaniesWorked": 3, "OverTime": "Yes", "PercentSalaryHike": 12,
        "PerformanceRating": 3, "RelationshipSatisfaction": 2, "StockOptionLevel": 0, "TotalWorkingYears": 5,
        "TrainingTimesLastYear": 2, "WorkLifeBalance": 2, "YearsAtCompany": 2, "YearsInCurrentRole": 1,
        "YearsSinceLastPromotion": 2, "YearsWithCurrManager": 1}})

    EmployeeNumber: Optional[int] = Field(None, description="Optional identifier echoed back in the response")
    Age: Optional[int] = Field(None, ge=16, le=75)
    BusinessTravel: Optional[Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]] = None
    DailyRate: Optional[int] = Field(None, ge=0)
    Department: Optional[Literal["Sales", "Research & Development", "Human Resources"]] = None
    DistanceFromHome: Optional[int] = Field(None, ge=0, le=200)
    Education: Optional[int] = Field(None, ge=1, le=5)
    EducationField: Optional[str] = None
    EnvironmentSatisfaction: Optional[int] = Field(None, ge=1, le=4)
    Gender: Optional[Literal["Male", "Female"]] = None
    HourlyRate: Optional[int] = Field(None, ge=0)
    JobInvolvement: Optional[int] = Field(None, ge=1, le=4)
    JobLevel: Optional[int] = Field(None, ge=1, le=5)
    JobRole: Optional[str] = None
    JobSatisfaction: Optional[int] = Field(None, ge=1, le=4)
    MaritalStatus: Optional[Literal["Single", "Married", "Divorced"]] = None
    MonthlyIncome: Optional[float] = Field(None, gt=0)
    MonthlyRate: Optional[int] = Field(None, ge=0)
    NumCompaniesWorked: Optional[int] = Field(None, ge=0, le=40)
    OverTime: Optional[Literal["Yes", "No"]] = None
    PercentSalaryHike: Optional[int] = Field(None, ge=0, le=100)
    PerformanceRating: Optional[int] = Field(None, ge=1, le=4)
    RelationshipSatisfaction: Optional[int] = Field(None, ge=1, le=4)
    StockOptionLevel: Optional[int] = Field(None, ge=0, le=3)
    TotalWorkingYears: Optional[int] = Field(None, ge=0, le=60)
    TrainingTimesLastYear: Optional[int] = Field(None, ge=0, le=20)
    WorkLifeBalance: Optional[int] = Field(None, ge=1, le=4)
    YearsAtCompany: Optional[int] = Field(None, ge=0, le=60)
    YearsInCurrentRole: Optional[int] = Field(None, ge=0, le=60)
    YearsSinceLastPromotion: Optional[int] = Field(None, ge=0, le=60)
    YearsWithCurrManager: Optional[int] = Field(None, ge=0, le=60)


class PredictRequest(BaseModel):
    employees: List[Employee] = Field(..., min_length=1, max_length=1000)
    explain: bool = Field(True, description="Include the top factors that push each score up/down (logistic model only)")


class Factor(BaseModel):
    feature: str
    contribution: float = Field(..., description="Log-odds contribution; positive raises risk")


class Prediction(BaseModel):
    EmployeeNumber: Optional[int] = None
    attrition_probability: float
    prediction: int = Field(..., description="1 if probability >= decision_threshold")
    risk_category: Literal["Low", "Medium", "High"]
    top_risk_factors: Optional[List[Factor]] = None
    top_protective_factors: Optional[List[Factor]] = None


class PredictResponse(BaseModel):
    model: str
    decision_threshold: float
    predictions: List[Prediction]


class WatsonInput(BaseModel):
    fields: List[str]
    values: List[List[Any]]


class WatsonRequest(BaseModel):
    input_data: List[WatsonInput]


# ------------------------------------------------------------------ helpers
def band(p: float, bands: dict) -> str:
    return "Low" if p < bands["low_max"] else ("Medium" if p < bands["medium_max"] else "High")


def to_frame(records: List[dict], fields: List[str]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for c in fields:                              # missing columns -> NaN (will be imputed)
        if c not in df.columns:
            df[c] = np.nan
    return df[fields]


def explain_rows(model, df: pd.DataFrame, k=3):
    clf = model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return [(None, None)] * len(df)
    Xt = model.named_steps["prep"].transform(df)
    contrib = Xt.to_numpy(dtype=float) * clf.coef_[0]
    names = list(Xt.columns)
    out = []
    for row in contrib:
        order = np.argsort(row)
        up = [Factor(feature=names[i], contribution=round(float(row[i]), 3)) for i in order[::-1][:k] if row[i] > 0]
        down = [Factor(feature=names[i], contribution=round(float(row[i]), 3)) for i in order[:k] if row[i] < 0]
        out.append((up, down))
    return out


# ------------------------------------------------------------------ endpoints
@app.get("/health", tags=["ops"])
def health():
    """Liveness + model-loaded check."""
    ok = MODEL_PATH.exists()
    return {"status": "ok" if ok else "model_missing", "model_path": str(MODEL_PATH.name)}


@app.get("/v1/model", tags=["ops"], dependencies=[Depends(check_key)])
def model_info():
    """Model card: algorithm, CV metrics, thresholds, risk bands, expected input fields."""
    _, meta = get_model()
    c = meta["chosen"]
    return {"model": c["model"], "family": c["family"], "trained_at": meta["trained_at"], "n_training_rows": meta["n_rows"],
            "cv_metrics": {k: round(c[k], 4) for k in ("roc_auc", "pr_auc", "f1", "precision", "recall", "brier")},
            "decision_threshold": meta["decision_threshold"], "risk_bands": meta["risk_bands"],
            "input_fields": meta["input_fields"], "sklearn_version": meta["sklearn_version"]}


@app.post("/v1/predict", response_model=PredictResponse, tags=["scoring"], dependencies=[Depends(check_key)])
def predict(req: PredictRequest):
    """Score one or many employees."""
    model, meta = get_model()
    recs = [e.model_dump(exclude_none=True) for e in req.employees]
    ids = [r.pop("EmployeeNumber", None) for r in recs]
    df = to_frame(recs, meta["input_fields"])
    proba = model.predict_proba(df)[:, 1]
    expl = explain_rows(model, df) if req.explain else [(None, None)] * len(df)
    thr = meta["decision_threshold"]
    preds = [Prediction(EmployeeNumber=i, attrition_probability=round(float(p), 4), prediction=int(p >= thr),
                        risk_category=band(float(p), meta["risk_bands"]), top_risk_factors=u, top_protective_factors=d)
             for i, p, (u, d) in zip(ids, proba, expl)]
    return PredictResponse(model=meta["chosen"]["model"], decision_threshold=thr, predictions=preds)


@app.post("/ml/v4/deployments/local/predictions", tags=["scoring (Watson-compatible)"], dependencies=[Depends(check_key)])
def watson_style(req: WatsonRequest):
    """Same request/response shape as a Watson Machine Learning online deployment:
    returns [predicted class, [P(stay), P(leave)]] per row."""
    model, meta = get_model()
    out = []
    for block in req.input_data:
        df = to_frame([dict(zip(block.fields, row)) for row in block.values], meta["input_fields"])
        proba = model.predict_proba(df)
        pred = (proba[:, 1] >= 0.5).astype(int)          # WML returns the model's native class (0.5 cut); apply your own threshold downstream
        out.append({"fields": ["prediction", "probability"],
                    "values": [[int(a), [float(b0), float(b1)]] for a, (b0, b1) in zip(pred, proba)]})
    return {"predictions": out}


@app.get("/v1/risk-scores", tags=["analytics"], dependencies=[Depends(check_key)])
def risk_scores(department: Optional[str] = None, risk_category: Optional[Literal["Low", "Medium", "High"]] = None, limit: int = 100):
    """Pre-computed out-of-fold risk scores for the current workforce (feeds the dashboard)."""
    s = pd.read_csv(ROOT / "data" / "processed" / "employee_risk_scores.csv", index_col="EmployeeNumber")
    c = pd.read_csv(ROOT / "data" / "processed" / "hr_attrition_clean.csv", index_col="EmployeeNumber")[["Department", "JobRole"]]
    d = s.join(c)
    if department:
        d = d[d.Department == department]
    if risk_category:
        d = d[d.risk_category == risk_category]
    d = d.sort_values("attrition_probability", ascending=False).head(max(1, min(limit, 1000)))
    return {"count": len(d), "employees": d.reset_index().drop(columns=["actual_attrition"]).to_dict("records")}
