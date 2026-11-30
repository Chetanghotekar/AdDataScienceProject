# Employee Attrition Analytics Platform

End-to-end HR analytics project: data preparation → advanced analytics (neural networks vs classical ML, Bayesian classification, discriminant analysis) → scoring REST API → IBM Watson Studio / Watson Machine Learning deployment design → interactive HR dashboard → technical report and executive presentation.

> **Data:** synthetic IBM-style HR attrition data (1,470 employees after cleaning). Results demonstrate the method, not real-world HR facts.

## Deliverables map
| Deliverable | Where |
|---|---|
| End-to-end platform | this repository (`src/`, `api/`, `watson/`, `dashboard/`) |
| Interactive dashboard | `dashboard/hr_dashboard.html` (open in a browser, works offline) and `dashboard/app.py` (Streamlit, live model) |
| Deployed prediction model | `models/attrition_model.joblib` + local REST API; Watson deployment scripts in `watson/` (see status below) |
| REST API documentation | `docs/API_Documentation.md`, `docs/openapi.json`, Swagger UI at `/docs` when the API runs |
| Final technical report | `reports/Final_Technical_Report.docx` |
| Executive presentation | `reports/Executive_Presentation.pptx` (11 slides, speaker notes) |
| Git history | `git log` (this folder is the repository) |
| Advanced analytics | `notebooks/02_Advanced_Analytics.ipynb` (executed, with outputs) |
| Data preparation (Unit 2) | `notebooks/01_Data_Preparation_Unit2.ipynb`, `docs/*Report.md` |

## Headline results (5-fold CV, out-of-fold)
* 12 models compared across 4 families. Logistic Regression, Gradient Boosting and LDA are statistically tied (ROC-AUC ≈ 0.72-0.73); Naive Bayes 0.67; tuned neural network 0.64.
* **Deployed: Logistic Regression** – simplest model within one standard error of the best: ROC-AUC 0.730, PR-AUC 0.314 (base rate 11.7 %), recall 49 % at 28 % precision.
* Risk bands: observed attrition 6.4 % (Low) → 15.2 % (Medium) → 29.6 % (High).
* Business case is conditional: break-even retention-success rate ≈ 11 % under the stated cost assumptions.

## Quick start
```bash
pip install -r requirements.txt
python src/train.py                         # compare models, export model + risk scores (≈15 s)
pytest -q                                   # 17 tests
uvicorn api.app:app --port 8000             # REST API → http://localhost:8000/docs
python dashboard/build_dashboard.py         # rebuild offline dashboard
streamlit run dashboard/app.py              # live dashboard
jupyter notebook notebooks/                 # run notebooks from the notebooks/ folder
```
Score an employee:
```bash
curl -X POST localhost:8000/v1/predict -H 'Content-Type: application/json' \
  -d '{"employees":[{"Age":24,"OverTime":"Yes","BusinessTravel":"Travel_Frequently","MonthlyIncome":2200,"JobLevel":1}]}'
```

## What is verified and what is not
| Verified in this repository | Not verified |
|---|---|
| 17 automated tests (API, validation, retraining logic, drift, JS-vs-Python scoring parity, Streamlit smoke test) | Anything on a live IBM Cloud account: Watson ML deployment, Watson Studio jobs and scheduling, the Jobs REST trigger |
| Training and scoring under Watson-era versions (scikit-learn 1.3.2, pandas 2.1.4) | IBM runtime names / SDK method names for your region (they change; see `watson/README.md`) |
| Dashboard rendered in headless Chromium with no console errors | Fairness audit of the model (age, gender, marital status are inputs) |

Complete the Watson checklist in `watson/README.md §6` on a real account before claiming a live deployment.

## Layout
```
data/        raw + clean HR data, employee_risk_scores.csv, generate_raw_data.py
src/         hr_preprocessing.py (pipeline), train.py (compare, select, export)
notebooks/   01 data preparation, 02 advanced analytics
api/         FastAPI scoring service
watson/      deploy, retrain job, drift check, scoring client, setup guide
dashboard/   hr_dashboard.html, app.py (Streamlit), scoring.js (model port)
models/      attrition_model.joblib, model_metrics.json, cv_results.csv
reports/     technical report, executive presentation, figures, generator sources
docs/        API docs, OpenAPI spec, Unit 2 reports, analytics_summary.json
tests/       pytest suite;   .github/workflows/ci.yml
```

## Responsible use
Attrition scores are sensitive personal data. Restrict to HR, log access, do not use a score as the sole basis for any employment decision, and complete a fairness and legal review before any real deployment.
