"""Automated retraining + redeployment. Runs as a Watson Studio Job (script or notebook job) or locally.

Pipeline:  validate data -> train & compare candidates -> champion/challenger gate -> store new model version
           -> update the live deployment -> smoke test -> write run report.  Non-zero exit code = job run FAILED.

Environment variables (set in the job's settings or .env):
    IBM_API_KEY, WML_URL, SPACE_ID, DEPLOYMENT_ID       (Watson; skipped with --dry-run)
    DATA_PATH     training csv (default: /project_data/data_asset/hr_attrition_clean.csv if present, else repo copy)
    SRC_DIR       folder holding train.py + hr_preprocessing.py (default: ../src)
    MIN_AUC_GAIN  required CV-AUC improvement over the champion (default 0.0 = promote if not worse than... see should_promote)
    CHAMPION_AUC  fallback champion score when it cannot be read from the deployed model's metadata
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(os.getenv("SRC_DIR", HERE.parent / "src"))
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

REQUIRED_COLS = ["Age", "MonthlyIncome", "OverTime", "Department", "JobSatisfaction", "YearsAtCompany", "Attrition"]


def validate_training_data(df: pd.DataFrame) -> list:
    """Return a list of problems; empty list = data is fit for retraining."""
    problems = []
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        return [f"missing required columns: {missing}"]
    if len(df) < 500:
        problems.append(f"only {len(df)} rows (< 500)")
    if df.index.duplicated().any():
        problems.append("duplicate EmployeeNumber values")
    if not set(df["Attrition"].dropna().unique()) <= {"Yes", "No"}:
        problems.append("Attrition has labels other than Yes/No")
    rate = (df["Attrition"] == "Yes").mean()
    if not 0.03 <= rate <= 0.40:
        problems.append(f"attrition rate {rate:.1%} outside plausible 3-40% range")
    bad = df.isna().mean()
    bad = bad[bad > 0.30]
    if len(bad):
        problems.append(f"columns with >30% missing: {list(bad.index)}")
    return problems


def should_promote(challenger_auc: float, champion_auc: float, min_gain: float = 0.0) -> bool:
    """Promote only if the challenger beats the champion by at least min_gain (CV ROC-AUC)."""
    return challenger_auc >= champion_auc + min_gain and challenger_auc > 0.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.getenv("DATA_PATH"))
    ap.add_argument("--dry-run", action="store_true", help="train and decide, but do not call Watson")
    ap.add_argument("--out", default=str(HERE / "build" / "retrain_run"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)

    import train as tr
    data = a.data
    if not data:
        asset = Path("/project_data/data_asset/hr_attrition_clean.csv")
        data = str(asset if asset.exists() else HERE.parent / "data" / "processed" / "hr_attrition_clean.csv")
    print("Data:", data)
    df = pd.read_csv(data, index_col="EmployeeNumber")
    problems = validate_training_data(df)
    if problems:
        print("DATA VALIDATION FAILED:", *problems, sep="\n  - ")
        return 2

    t0 = time.time()
    X, y = tr.load_data(data)
    res, oof = tr.evaluate(X, y, quick=a.quick, verbose=False)
    best, se, eligible = tr.choose_model(res)
    challenger_auc = float(best["roc_auc"])

    champion_auc = float(os.getenv("CHAMPION_AUC", "0"))
    client = None
    if not a.dry_run:
        import wml_helpers as wh
        client = wh.get_client()
        dep_id = os.environ["DEPLOYMENT_ID"]
        try:                                    # read the champion score stored with the deployed model
            dep = client.deployments.get_details(dep_id)
            asset_id = dep["entity"]["asset"]["id"]
            det = client.repository.get_details(asset_id)
            champion_auc = float(det["metadata"]["custom"]["cv_roc_auc"])
        except Exception as e:                  # noqa: BLE001
            print("Could not read champion AUC from Watson metadata, using CHAMPION_AUC fallback:", repr(e)[:120])

    min_gain = float(os.getenv("MIN_AUC_GAIN", "0.0"))
    promote = should_promote(challenger_auc, champion_auc, min_gain)
    report = {"run_at": pd.Timestamp.now().isoformat(timespec="seconds"), "rows": int(len(X)), "challenger": best["model"],
              "challenger_auc": challenger_auc, "champion_auc": champion_auc, "min_gain": min_gain, "promoted": bool(promote),
              "dry_run": a.dry_run, "seconds": round(time.time() - t0, 1)}

    if promote:
        out = tr.main(["--data", data, "--out", a.out] + (["--quick"] if a.quick else []))   # exports the refit model
        if client is not None:
            import joblib
            import wml_helpers as wh
            pipeline = joblib.load(Path(a.out) / "models" / "attrition_model.joblib")
            sw_id = wh.ensure_software_spec(client)
            model_id = wh.store_model(client, pipeline, sw_id, X, y, f"employee-attrition-{pd.Timestamp.now():%Y%m%d}",
                                      description="automated retrain", cv_auc=challenger_auc)
            wh.update_deployment_model(client, dep_id, model_id)
            remote = wh.score(client, dep_id, X.head(20))
            assert np.allclose(remote, pipeline.predict_proba(X.head(20))[:, 1], atol=1e-6), "post-deploy smoke test failed"
            report.update(new_model_id=model_id, deployment_id=dep_id)
    else:
        print(f"Challenger {challenger_auc:.4f} does not beat champion {champion_auc:.4f} (+{min_gain}); keeping champion.")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "run_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
