# REST API Documentation – Employee Attrition Scoring

Two interchangeable scoring endpoints exist:

| Where | Base URL | Notes |
|---|---|---|
| **Local / container** (FastAPI, `api/app.py`) | `http://localhost:8000` | Fully tested (9 automated tests). Interactive Swagger UI at `/docs`, OpenAPI spec in `docs/openapi.json`. |
| **IBM watsonx.ai Runtime (Watson Machine Learning) deployment** | `https://<region>.ml.cloud.ibm.com/ml/v4/deployments/<deployment_id>/predictions` | Created by `watson/deploy_to_watson.py`. Not executed against a live IBM Cloud account in this repository – see `watson/README.md`. |

The local API also exposes a Watson-compatible route (`POST /ml/v4/deployments/local/predictions`), so one client works for both.

---
## 1. Run the local API
```bash
pip install -r requirements.txt
python src/train.py                    # creates models/attrition_model.joblib (skip if already present)
uvicorn api.app:app --port 8000
# optional authentication
API_KEY=my-secret uvicorn api.app:app --port 8000
```

## 2. Authentication
| Environment | Method |
|---|---|
| Local | If env var `API_KEY` is set, send header `X-API-Key: <key>`. Otherwise open (development only). |
| Watson ML | IBM Cloud IAM bearer token: `POST https://iam.cloud.ibm.com/identity/token` with `grant_type=urn:ibm:params:oauth:grant-type:apikey&apikey=<IBM_API_KEY>`; send `Authorization: Bearer <token>` (token lasts about 1 hour). |

## 3. Endpoints (local API)
| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness + model file present |
| GET | `/v1/model` | model card: algorithm, CV metrics, threshold, risk bands, expected input fields |
| POST | `/v1/predict` | score 1-1000 employees; returns probability, class, risk band, top factors |
| POST | `/ml/v4/deployments/local/predictions` | Watson-compatible `input_data` payload |
| GET | `/v1/risk-scores?department=&risk_category=&limit=` | pre-computed out-of-fold risk list for the current workforce |

### 3.1 `POST /v1/predict`
Request (all employee fields optional; unknown field names are rejected with 422):
```bash
curl -X POST http://localhost:8000/v1/predict -H 'Content-Type: application/json' -d '{
  "explain": true,
  "employees": [{
    "EmployeeNumber": 1001, "Age": 24, "BusinessTravel": "Travel_Frequently", "Department": "Sales",
    "DistanceFromHome": 25, "EnvironmentSatisfaction": 1, "JobSatisfaction": 1, "WorkLifeBalance": 1,
    "JobLevel": 1, "MaritalStatus": "Single", "MonthlyIncome": 2200, "OverTime": "Yes",
    "YearsAtCompany": 1, "TotalWorkingYears": 3 }]}'
```
Response `200` (captured from the running service):
```json
{
  "model": "Logistic Regression",
  "decision_threshold": 0.185,
  "predictions": [{
    "EmployeeNumber": 1001,
    "attrition_probability": 0.9681,
    "prediction": 1,
    "risk_category": "High",
    "top_risk_factors": [
      {"feature": "SatisfactionIndex", "contribution": 1.071},
      {"feature": "PromotionGapRatio", "contribution": 1.051},
      {"feature": "OverTime", "contribution": 0.916}],
    "top_protective_factors": [
      {"feature": "PerformanceRating", "contribution": -0.944},
      {"feature": "ManagerStability", "contribution": -0.835},
      {"feature": "Age", "contribution": -0.745}]
  }]
}
```
* `attrition_probability` – P(leaves), from the logistic model.
* `prediction` – 1 when probability ≥ `decision_threshold` (0.185, chosen to maximise cross-validated F1).
* `risk_category` – Low `< 0.10`, Medium `0.10-0.25`, High `≥ 0.25`. In cross-validation, observed attrition was 6.4 % / 15.2 % / 29.6 % in these bands.
* `contribution` – coefficient × standardised value, in log-odds; positive raises the risk.

> **Data-quality note.** Omitted fields are imputed (median/mode), which can make explanations look odd (e.g. in the example, the omitted promotion history was imputed against a one-year tenure). Send complete records whenever possible; use `/v1/predict` for scoring, not as a data-entry validator. The 0.97 probability above is for a deliberately extreme profile.

### 3.2 `POST /ml/v4/deployments/local/predictions` (Watson-compatible)
```bash
curl -X POST http://localhost:8000/ml/v4/deployments/local/predictions -H 'Content-Type: application/json' -d '{
  "input_data": [{"fields": ["Age","OverTime","MonthlyIncome"], "values": [[24,"Yes",2200]]}]}'
```
```json
{"predictions": [{"fields": ["prediction", "probability"],
                  "values": [[0, [0.7952934527738278, 0.2047065472261722]]]}]}
```
`prediction` uses the model's native 0.5 cut-off (same as a WML deployment); apply the business threshold / risk bands to `probability[1]` in the client (`watson/watson_scoring_client.py` does this).

### 3.3 Errors
| Code | Meaning | Example |
|---|---|---|
| 401 | missing/invalid `X-API-Key` (only when `API_KEY` is set) | |
| 422 | validation failed | `{"detail":[{"type":"greater_than_equal","loc":["body","employees",0,"Age"],"msg":"Input should be greater than or equal to 16",...}]}` |
| 503 | model file missing | run `python src/train.py` |

Validation ranges: Age 16-75, satisfaction/involvement/performance 1-4, Education 1-5, JobLevel 1-5, StockOptionLevel 0-3, MonthlyIncome > 0, tenure fields 0-60; `Department`, `Gender`, `MaritalStatus`, `OverTime`, `BusinessTravel` must be one of the listed labels (see `/docs`). Unseen `JobRole` / `EducationField` values are accepted and encoded as all-zero.

## 4. Python client
```python
import requests
r = requests.post("http://localhost:8000/v1/predict", json={"employees": [{"Age": 31, "OverTime": "Yes", "MonthlyIncome": 4200}]},
                  headers={"X-API-Key": "my-secret"}, timeout=10)
r.raise_for_status()
print(r.json()["predictions"][0]["risk_category"])
```

## 5. Calling the Watson ML deployment
```python
import requests, os
token = requests.post("https://iam.cloud.ibm.com/identity/token",
        data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": os.environ["IBM_API_KEY"]}).json()["access_token"]
url = f"{os.environ['WML_URL']}/ml/v4/deployments/{os.environ['DEPLOYMENT_ID']}/predictions?version=2021-05-01"
payload = {"input_data": [{"fields": FIELDS, "values": [ROW]}]}      # FIELDS = the 30 input columns, in any order
print(requests.post(url, json=payload, headers={"Authorization": f"Bearer {token}"}).json())
```
Verify the `version` query date against the current IBM watsonx.ai Runtime API reference before production use. All 30 input columns must be provided to a Watson deployment (it does not auto-fill missing columns the way the local API does) – `watson/watson_scoring_client.py` fills gaps with `null`, which the pipeline's imputer handles.

## 6. Operational notes
* **Latency:** a 1,000-row batch scores in well under a second on a laptop (logistic regression + light preprocessing).
* **Versioning:** model metadata (`trained_at`, training rows, sklearn version) is returned by `/v1/model`; bump the API version when input fields change.
* **Privacy:** scores are employment-sensitive personal data. Restrict access to HR, log requests, never expose to line managers without policy review, and do not use a score as the sole basis for any employment decision.
