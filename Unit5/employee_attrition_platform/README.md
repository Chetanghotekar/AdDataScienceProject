# Employee Attrition Analytics Platform

An end-to-end enterprise predictive human capital retention platform combining **Advanced Machine Learning (Neural Networks, Bayesian Classifiers, Discriminant Analysis, and Classical ML Ensembles)**, **IBM Watson Studio & Watson Machine Learning Deployment**, **FastAPI REST API Scoring Microservice**, and an **Interactive Streamlit HR Analytics Dashboard**.

---

## 📁 Repository Structure

```
employee_attrition_platform/
├── api/
│   ├── main.py                     # Production FastAPI scoring service
│   └── api_docs.md                 # Complete OpenAPI/REST API documentation
├── dashboard/
│   └── app.py                      # Interactive Streamlit HR Analytics dashboard
├── data/
│   ├── generate_dataset.py         # IBM HR Analytics benchmark dataset generator
│   └── ibm_hr_attrition.csv        # Canonical 1,470 records dataset (35 features)
├── models_saved/
│   ├── best_model.joblib           # Top-performing deployed model (LDA)
│   ├── preprocessor.joblib         # Fitted StandardScaler and One-Hot preprocessor
│   ├── all_models_metrics.json     # Benchmark metrics across all 9 models
│   ├── model_comparison.csv        # Tabular leaderboard of all models
│   ├── bayesian_analysis.json      # Bayesian prior/posterior odds diagnostics
│   ├── discriminant_analysis.json  # Fisher LDA subspace loadings
│   └── watson_deployment_record.json # IBM Watson Studio & WML deployment spec
├── reports/
│   ├── FINAL_TECHNICAL_REPORT.md   # Exhaustive academic & industry technical report
│   └── EXECUTIVE_PRESENTATION.md   # Boardroom executive presentation deck
├── src/
│   ├── data_prep.py                # Encoding, standardization, stratified train/test split
│   ├── models_classical.py         # Logistic Regression, Random Forest, XGBoost
│   ├── models_bayesian.py          # Gaussian NB, Bernoulli NB, Odds Analyzer
│   ├── models_discriminant.py      # Linear (LDA) & Quadratic (QDA) Discriminant Analysis
│   ├── models_neural_net.py        # PyTorch Deep MLP architecture & Scikit-Learn MLP
│   ├── train_and_evaluate.py       # Master training, evaluation & benchmarking suite
│   └── watson_deployment.py        # IBM Watson ML & Watson Studio Jobs automation
├── README.md                       # Comprehensive project guide & execution steps
└── requirements.txt                # Python dependencies
```

---

## 🚀 Quickstart Guide

### 1. Environment Setup
```bash
cd C:/Users/anike/.gemini/antigravity/scratch/employee_attrition_platform
pip install -r requirements.txt
```

### 2. Generate Dataset & Run Benchmark
```bash
# Generate the IBM HR Analytics dataset (1,470 samples, 35 features)
python data/generate_dataset.py

# Train & benchmark all 9 algorithms across 4 model families
python src/train_and_evaluate.py

# Generate IBM Watson Studio & Watson Machine Learning deployment artifacts
python src/watson_deployment.py
```

### 3. Launch the Interactive HR Analytics Dashboard
```bash
streamlit run dashboard/app.py
```
Open your browser at `http://localhost:8501`.

### 4. Run the REST API Scoring Service
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger documentation will be available at `http://localhost:8000/docs`.

---

## 📊 Advanced Analytics Benchmark Leaderboard

| Rank | Model Architecture | Family | ROC-AUC | Recall | Precision | F1 Score | Accuracy |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Linear Discriminant Analysis (LDA)** | **Discriminant** | **0.7697** | **0.3875** | **0.7381** | **0.5082** | **0.7959** |
| 2 | Logistic Regression | Classical | 0.7639 | 0.6375 | 0.4857 | 0.5514 | 0.7177 |
| 3 | XGBoost Classifier | Classical | 0.7516 | 0.4500 | 0.5000 | 0.4737 | 0.7279 |
| 4 | Deep Neural Network (PyTorch MLP) | Deep Learning | 0.7342 | 0.5625 | 0.5000 | 0.5294 | 0.7279 |
| 5 | Random Forest Classifier | Classical | 0.7334 | 0.3125 | 0.6098 | 0.4132 | 0.7585 |
| 6 | Bernoulli Naive Bayes | Bayesian | 0.7206 | 0.5125 | 0.4316 | 0.4686 | 0.6837 |
| 7 | Scikit-Learn MLP Classifier | Deep Learning | 0.7155 | 0.5125 | 0.4881 | 0.5000 | 0.7211 |
| 8 | Gaussian Naive Bayes | Bayesian | 0.6803 | 0.5375 | 0.4388 | 0.4831 | 0.6871 |
| 9 | Quadratic Discriminant Analysis (QDA) | Discriminant | 0.6709 | 0.4625 | 0.4805 | 0.4713 | 0.7177 |

---

## ☁️ IBM Watson Studio & Watson Machine Learning Integration

- **Model Stored in WML Repository**: Software spec `runtime-23.1-py3.10`, scikit-learn framework, automated metadata schema.
- **Online Scoring REST Endpoint**: Real-time HTTP POST inference with IAM token authorization.
- **Watson Studio Jobs Retraining Workflow**: Monthly cron execution (`0 0 1 * *`) with drift monitoring (Population Stability Index - PSI) and automated model re-deployment gates.

---

## 📄 Key Deliverables Reference
- **Final Technical Report**: [FINAL_TECHNICAL_REPORT.md](file:///C:/Users/anike/.gemini/antigravity/scratch/employee_attrition_platform/reports/FINAL_TECHNICAL_REPORT.md)
- **Executive Presentation Deck**: [EXECUTIVE_PRESENTATION.md](file:///C:/Users/anike/.gemini/antigravity/scratch/employee_attrition_platform/reports/EXECUTIVE_PRESENTATION.md)
- **REST API Documentation**: [api_docs.md](file:///C:/Users/anike/.gemini/antigravity/scratch/employee_attrition_platform/api/api_docs.md)
