"""Streamlit HR analytics dashboard (live model scoring).   streamlit run dashboard/app.py
The standalone offline version is dashboard/hr_dashboard.html (python dashboard/build_dashboard.py)."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hr_preprocessing  # noqa: E402,F401

st.set_page_config(page_title="HR Attrition Analytics", layout="wide")


@st.cache_data
def load():
    clean = pd.read_csv(ROOT / "data/processed/hr_attrition_clean.csv", index_col="EmployeeNumber")
    sc = pd.read_csv(ROOT / "data/processed/employee_risk_scores.csv", index_col="EmployeeNumber")
    meta = json.loads((ROOT / "models/model_metrics.json").read_text())
    d = clean.join(sc[["attrition_probability", "risk_category"]])
    d["left"] = (d.Attrition == "Yes").astype(int)
    d["TenureBand"] = pd.cut(d.YearsAtCompany, [-1, 1, 5, 10, 100], labels=["0-1", "2-5", "6-10", "11+"]).astype(str)
    return d, meta


@st.cache_resource
def model():
    return joblib.load(ROOT / "models/attrition_model.joblib")


d, meta = load()
st.title("Employee Attrition Analytics")
st.caption(f"Model: {meta['chosen']['model']} · CV ROC-AUC {meta['chosen']['roc_auc']:.3f} · synthetic data")

with st.sidebar:
    st.header("Filters")
    dept = st.multiselect("Department", sorted(d.Department.unique()), default=sorted(d.Department.unique()))
    risk = st.multiselect("Risk category", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
f = d[d.Department.isin(dept) & d.risk_category.isin(risk)]

k = st.columns(6)
k[0].metric("Headcount", len(f))
k[1].metric("Attrition rate", f"{f.left.mean():.1%}" if len(f) else "-")
k[2].metric("Retention rate", f"{1 - f.left.mean():.1%}" if len(f) else "-")
k[3].metric("High-risk employees", int((f.risk_category == "High").sum()))
k[4].metric("Model ROC-AUC", f"{meta['chosen']['roc_auc']:.3f}")
k[5].metric("Recall @ threshold", f"{meta['chosen']['recall']:.0%}")

t1, t2, t3, t4, t5 = st.tabs(["Departments & trends", "Risk categories", "Demographics", "Predict an employee", "Model performance"])
with t1:
    g = f.groupby("Department").agg(actual=("left", "mean"), predicted=("attrition_probability", "mean")).mul(100).reset_index()
    st.plotly_chart(px.bar(g.melt("Department"), x="Department", y="value", color="variable", barmode="group", labels={"value": "%"}), use_container_width=True)
    tr = f.groupby(["Department", "TenureBand"]).left.agg(["mean", "size"]).reset_index()
    tr = tr[tr["size"] >= 15]
    st.plotly_chart(px.line(tr, x="TenureBand", y=tr["mean"] * 100, color="Department", markers=True, labels={"y": "attrition %"},
                            category_orders={"TenureBand": ["0-1", "2-5", "6-10", "11+"]}), use_container_width=True)
    st.caption("No calendar dates in the data: tenure cohorts stand in for a time trend.")
with t2:
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(f, names="risk_category", hole=.5, color="risk_category",
                           color_discrete_map={"High": "#c8443f", "Medium": "#e2a21b", "Low": "#2e8b57"}), use_container_width=True)
    c2.dataframe(pd.DataFrame(meta["risk_band_validation"]).round(3), hide_index=True)
    st.subheader("Watch-list")
    st.dataframe(f.sort_values("attrition_probability", ascending=False)[["Department", "JobRole", "JobLevel", "MonthlyIncome", "OverTime", "attrition_probability", "risk_category"]].head(25))
with t3:
    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(px.histogram(f, x="Age", color="Attrition", nbins=15, barmode="overlay"), use_container_width=True)
    c2.plotly_chart(px.pie(f, names="Gender", hole=.5), use_container_width=True)
    c3.plotly_chart(px.histogram(f, x="MaritalStatus", color="Attrition", barmode="group"), use_container_width=True)
with t4:
    st.write("Score one employee with the deployed model (all other fields use workforce medians/modes).")
    X = d.drop(columns=["Attrition", "attrition_probability", "risk_category", "left", "TenureBand"])
    base = {c: (X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0]) for c in X.columns}
    a, b, c = st.columns(3)
    base["Age"] = a.slider("Age", 18, 65, 35)
    base["MonthlyIncome"] = a.number_input("Monthly income", 1000, 30000, 6000)
    base["OverTime"] = b.selectbox("Overtime", ["No", "Yes"])
    base["BusinessTravel"] = b.selectbox("Business travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"], index=1)
    base["JobSatisfaction"] = c.slider("Job satisfaction", 1, 4, 3)
    base["WorkLifeBalance"] = c.slider("Work-life balance", 1, 4, 3)
    base["MaritalStatus"] = a.selectbox("Marital status", ["Single", "Married", "Divorced"], index=1)
    base["YearsAtCompany"] = b.slider("Years at company", 0, 30, 4)
    base["TotalWorkingYears"] = max(int(base["TotalWorkingYears"]), base["YearsAtCompany"])
    base["YearsInCurrentRole"] = min(base["YearsInCurrentRole"], base["YearsAtCompany"])
    base["YearsWithCurrManager"] = min(base["YearsWithCurrManager"], base["YearsAtCompany"])
    base["YearsSinceLastPromotion"] = min(base["YearsSinceLastPromotion"], base["YearsAtCompany"])
    p = float(model().predict_proba(pd.DataFrame([base])[X.columns])[:, 1][0])
    bands = meta["risk_bands"]
    cat = "Low" if p < bands["low_max"] else "Medium" if p < bands["medium_max"] else "High"
    st.metric("Probability of leaving", f"{p:.1%}", cat)
with t5:
    st.dataframe(pd.DataFrame(meta["candidates"])[["model", "family", "roc_auc", "pr_auc", "f1", "recall", "precision", "brier"]].round(3), hide_index=True)
    st.plotly_chart(px.bar(pd.DataFrame(meta["candidates"]).sort_values("roc_auc"), x="roc_auc", y="model", color="family", orientation="h",
                           range_x=[0.45, 0.8]), use_container_width=True)
