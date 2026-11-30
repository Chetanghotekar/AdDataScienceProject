"""Builds the standalone interactive dashboard  dashboard/hr_dashboard.html  (Plotly inlined -> works offline).

    python dashboard/build_dashboard.py
Re-run after retraining. Data come from data/processed/*.csv, models/*.json|joblib, docs/analytics_summary.json.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hr_preprocessing as hp  # noqa: E402

HERE = Path(__file__).resolve().parent


def build_spec(model, X):
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None                                   # what-if panel only for linear models
    cols = list(prep.transform(X.head(2)).columns)
    sc = prep.named_steps["encode_scale"].named_transformers_["scale"]
    cap = prep.named_steps["cap"]
    defaults = {}
    for c in hp.CONT_NUM + hp.ORD_NUM:
        defaults[c] = float(X[c].median())
    for c in hp.BINARY_CAT + hp.ORDINAL_CAT + hp.NOMINAL_CAT:
        defaults[c] = str(X[c].mode()[0])
    return {"cols": cols, "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
            "capCols": hp.CAP_COLS, "cap": {c: [float(cap.lower_[c]), float(cap.upper_[c])] for c in hp.CAP_COLS},
            "scaleCols": hp.CONT_NUM + hp.DERIVED_CONT, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
            "nominal": hp.NOMINAL_CAT, "defaults": defaults,
            "choices": {c: sorted(X[c].unique().tolist()) for c in hp.NOMINAL_CAT + ["BusinessTravel", "OverTime", "Gender"]}}


def main():
    clean = pd.read_csv(ROOT / "data/processed/hr_attrition_clean.csv", index_col="EmployeeNumber")
    scores = pd.read_csv(ROOT / "data/processed/employee_risk_scores.csv", index_col="EmployeeNumber")
    meta = json.loads((ROOT / "models/model_metrics.json").read_text())
    summ = json.loads((ROOT / "docs/analytics_summary.json").read_text())
    model = joblib.load(ROOT / "models/attrition_model.joblib")
    X = clean.drop(columns=["Attrition"])
    spec = build_spec(model, X)
    (HERE / "scoring_spec.json").write_text(json.dumps(spec))

    d = clean.join(scores[["attrition_probability", "risk_category"]])
    d["left"] = (d.Attrition == "Yes").astype(int)
    tb = pd.cut(d.YearsAtCompany, [-1, 1, 5, 10, 100], labels=["0-1 yrs", "2-5 yrs", "6-10 yrs", "11+ yrs"]).astype(str)
    emp = pd.DataFrame({"id": d.index, "dept": d.Department, "role": d.JobRole, "age": d.Age, "gender": d.Gender,
                        "marital": d.MaritalStatus, "level": d.JobLevel, "income": d.MonthlyIncome, "tenure": d.YearsAtCompany,
                        "tband": tb.values, "ot": d.OverTime, "travel": d.BusinessTravel, "edu": d.EducationField,
                        "p": d.attrition_probability.round(4), "risk": d.risk_category, "left": d.left})
    payload = {"emp": emp.to_dict("records"), "spec": spec, "meta": {
        "chosen": meta["chosen"]["model"], "auc": meta["chosen"]["roc_auc"], "pr_auc": meta["chosen"]["pr_auc"],
        "f1": meta["chosen"]["f1"], "precision": meta["chosen"]["precision"], "recall": meta["chosen"]["recall"],
        "brier": meta["chosen"]["brier"], "threshold": meta["decision_threshold"], "bands": meta["risk_bands"],
        "trained_at": meta["trained_at"], "candidates": meta["candidates"], "band_validation": meta["risk_band_validation"],
        "drivers_up": summ["drivers_up"], "drivers_down": summ["drivers_down"]}}
    html = (HERE / "dashboard_template.html").read_text(encoding="utf-8")
    html = (html.replace("/*PLOTLY*/", get_plotlyjs()).replace("/*SCORING*/", (HERE / "scoring.js").read_text())
                .replace("/*DATA*/", "const PAYLOAD = " + json.dumps(payload, separators=(",", ":")) + ";"))
    out = HERE / "hr_dashboard.html"
    out.write_text(html, encoding="utf-8")
    print("Wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
