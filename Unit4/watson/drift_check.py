"""Data-drift monitor (Population Stability Index). Run as a frequent Watson Studio job (e.g. weekly).

    python watson/drift_check.py --reference data/processed/hr_attrition_clean.csv --current new_hr_extract.csv [--trigger]

PSI < 0.10 stable | 0.10-0.25 moderate shift | > 0.25 significant shift.
Writes watson/build/drift_report.json; with --trigger it starts the retraining job (needs JOBS_API_URL, PROJECT_ID, RETRAIN_JOB_ID).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MONITORED_NUM = ["Age", "MonthlyIncome", "DistanceFromHome", "TotalWorkingYears", "YearsAtCompany", "YearsSinceLastPromotion"]
MONITORED_CAT = ["Department", "OverTime", "BusinessTravel", "MaritalStatus", "JobRole"]


def psi_numeric(ref, cur, bins=10):
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref.dropna(), edges)[0] / ref.notna().sum()
    a = np.histogram(cur.dropna(), edges)[0] / max(cur.notna().sum(), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(ref, cur):
    cats = sorted(set(ref.dropna().unique()) | set(cur.dropna().unique()))
    e = np.clip(np.array([(ref == c).mean() for c in cats]), 1e-4, None)
    a = np.clip(np.array([(cur == c).mean() for c in cats]), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    rows = {}
    for c in MONITORED_NUM:
        if c in ref and c in cur:
            rows[c] = psi_numeric(ref[c], cur[c])
    for c in MONITORED_CAT:
        if c in ref and c in cur:
            rows[c] = psi_categorical(ref[c], cur[c])
    status = {k: ("significant" if v > 0.25 else "moderate" if v >= 0.10 else "stable") for k, v in rows.items()}
    return {"psi": {k: round(v, 4) for k, v in rows.items()}, "status": status,
            "retrain_recommended": any(s == "significant" for s in status.values()) or sum(s == "moderate" for s in status.values()) >= 3}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--trigger", action="store_true")
    a = ap.parse_args(argv)
    rep = drift_report(pd.read_csv(a.reference), pd.read_csv(a.current))
    out = HERE / "build"
    out.mkdir(exist_ok=True)
    (out / "drift_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    if rep["retrain_recommended"] and a.trigger:
        import trigger_retraining
        trigger_retraining.main([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
