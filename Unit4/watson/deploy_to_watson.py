"""One-off deployment: local trained model -> Watson Machine Learning online deployment + smoke test.

    python src/train.py --out watson/build/artifacts      # train in an env matching requirements-watson.txt
    python watson/build_package.py
    python watson/deploy_to_watson.py --model watson/build/artifacts/models/attrition_model.joblib

Needs env vars from config.example.env.  Writes watson/deployment_info.json (ids only, no secrets).
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import train as tr            # noqa: E402
import wml_helpers as wh      # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "attrition_model.joblib"))
    ap.add_argument("--name", default="employee-attrition-logreg")
    a = ap.parse_args(argv)

    pipeline = joblib.load(a.model)
    meta_path = Path(a.model).parent / "model_metrics.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    X, y = tr.load_data()

    client = wh.get_client()
    sw_id = wh.ensure_software_spec(client)
    model_id = wh.store_model(client, pipeline, sw_id, X, y, a.name,
                              description=f"{meta.get('chosen', {}).get('model', '')} attrition model",
                              cv_auc=meta.get("chosen", {}).get("roc_auc"))
    dep_id = wh.create_deployment(client, model_id)
    print("model_id:", model_id, "| deployment_id:", dep_id)

    sample = X.head(20)
    remote = wh.score(client, dep_id, sample)
    local = pipeline.predict_proba(sample)[:, 1]
    assert np.allclose(remote, local, atol=1e-6), "Remote and local probabilities differ - check runtime versions"
    print("Smoke test passed: remote scores equal local scores for 20 employees")

    (HERE / "deployment_info.json").write_text(json.dumps(
        {"model_id": model_id, "deployment_id": dep_id, "software_spec_id": sw_id, "model_name": a.name}, indent=2))
    print("Wrote watson/deployment_info.json - set DEPLOYMENT_ID to this id for the retraining job")


if __name__ == "__main__":
    main()
