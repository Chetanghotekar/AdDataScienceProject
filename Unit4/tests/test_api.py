import sys
from pathlib import Path
from fastapi.testclient import TestClient
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.app import app  # noqa: E402

client = TestClient(app)
RISKY = {"EmployeeNumber": 1, "Age": 24, "BusinessTravel": "Travel_Frequently", "Department": "Sales", "DistanceFromHome": 25,
         "EnvironmentSatisfaction": 1, "JobSatisfaction": 1, "WorkLifeBalance": 1, "JobLevel": 1, "MaritalStatus": "Single",
         "MonthlyIncome": 2200, "OverTime": "Yes", "YearsAtCompany": 1, "TotalWorkingYears": 3}
SAFE = {"EmployeeNumber": 2, "Age": 50, "BusinessTravel": "Non-Travel", "Department": "Research & Development", "DistanceFromHome": 2,
        "EnvironmentSatisfaction": 4, "JobSatisfaction": 4, "WorkLifeBalance": 4, "JobLevel": 4, "MaritalStatus": "Married",
        "MonthlyIncome": 16000, "OverTime": "No", "YearsAtCompany": 15, "TotalWorkingYears": 25, "StockOptionLevel": 2}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_model_info():
    r = client.get("/v1/model").json()
    assert r["model"] and 0.5 < r["cv_metrics"]["roc_auc"] < 1 and len(r["input_fields"]) == 30


def test_predict_orders_risk_correctly():
    r = client.post("/v1/predict", json={"employees": [RISKY, SAFE]}).json()
    risky, safe = r["predictions"]
    assert risky["EmployeeNumber"] == 1 and safe["EmployeeNumber"] == 2
    assert risky["attrition_probability"] > safe["attrition_probability"]
    assert risky["risk_category"] == "High" and safe["risk_category"] == "Low"
    assert risky["top_risk_factors"]


def test_missing_fields_are_imputed():
    r = client.post("/v1/predict", json={"employees": [{"Age": 35}]})
    assert r.status_code == 200 and 0 <= r.json()["predictions"][0]["attrition_probability"] <= 1


def test_unseen_category_does_not_crash():
    r = client.post("/v1/predict", json={"employees": [{"JobRole": "Data Scientist", "Age": 30}]})
    assert r.status_code == 200


def test_validation_errors():
    assert client.post("/v1/predict", json={"employees": [{"Age": 5}]}).status_code == 422
    assert client.post("/v1/predict", json={"employees": [{"Salary": 1}]}).status_code == 422   # unknown field
    assert client.post("/v1/predict", json={"employees": []}).status_code == 422


def test_watson_style_payload():
    fields = ["Age", "OverTime", "MonthlyIncome"]
    r = client.post("/ml/v4/deployments/local/predictions",
                    json={"input_data": [{"fields": fields, "values": [[24, "Yes", 2200], [50, "No", 16000]]}]}).json()
    vals = r["predictions"][0]["values"]
    assert len(vals) == 2 and abs(sum(vals[0][1]) - 1) < 1e-6 and vals[0][1][1] > vals[1][1][1]


def test_risk_scores_endpoint():
    r = client.get("/v1/risk-scores", params={"risk_category": "High", "limit": 5}).json()
    assert r["count"] == 5 and all(e["risk_category"] == "High" for e in r["employees"])


def test_api_key_enforced(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/v1/model").status_code == 401
    assert client.get("/v1/model", headers={"X-API-Key": "secret"}).status_code == 200
