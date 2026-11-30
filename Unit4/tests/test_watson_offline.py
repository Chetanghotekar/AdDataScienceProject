"""Offline tests for the Watson layer. They verify OUR logic and the order of SDK calls using a mock client.
They do NOT prove the IBM service accepts the calls - that needs a live account (see watson/README.md)."""
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "watson"))
sys.path.insert(0, str(ROOT / "src"))
import drift_check as dc          # noqa: E402
import retrain_job as rj          # noqa: E402
import watson_scoring_client as wsc   # noqa: E402
import wml_helpers as wh          # noqa: E402

CLEAN = pd.read_csv(ROOT / "data/processed/hr_attrition_clean.csv", index_col="EmployeeNumber")


def test_validation_accepts_good_data():
    assert rj.validate_training_data(CLEAN) == []


def test_validation_rejects_bad_data():
    assert any("rows" in p for p in rj.validate_training_data(CLEAN.head(100)))
    bad = CLEAN.copy(); bad["Attrition"] = "No"
    assert any("attrition rate" in p for p in rj.validate_training_data(bad))
    bad = CLEAN.copy(); bad["MonthlyIncome"] = np.where(np.arange(len(bad)) % 2, np.nan, 1)
    assert any("missing" in p for p in rj.validate_training_data(bad))
    assert rj.validate_training_data(CLEAN.drop(columns=["OverTime"]))


def test_promotion_gate():
    assert rj.should_promote(0.75, 0.73, 0.01)
    assert not rj.should_promote(0.735, 0.73, 0.01)
    assert not rj.should_promote(0.49, 0.0, 0.0)


def test_psi_detects_shift_and_stability():
    rng = np.random.default_rng(0)
    ref = CLEAN.reset_index(drop=True)
    same = ref.sample(600, random_state=1)
    assert dc.drift_report(ref, same)["retrain_recommended"] is False
    shifted = same.copy()
    shifted["MonthlyIncome"] = shifted["MonthlyIncome"] * 1.8
    shifted["OverTime"] = rng.choice(["Yes", "No"], len(shifted), p=[.8, .2])
    rep = dc.drift_report(ref, shifted)
    assert rep["status"]["MonthlyIncome"] == "significant" and rep["retrain_recommended"] is True


def test_response_to_scores_applies_business_rules():
    resp = {"predictions": [{"fields": ["prediction", "probability"],
                             "values": [[0, [0.95, 0.05]], [0, [0.85, 0.15]], [1, [0.5, 0.5]]]}]}
    s = wsc.to_scores(resp, index=[1, 2, 3])
    assert list(s.risk_category) == ["Low", "Medium", "High"]
    assert list(s.prediction) == [0, 0, 1]


def test_deploy_call_sequence_with_mock_client():
    client = MagicMock()
    names = {"hr_attrition_sklearn13": "Not Found"}
    client.software_specifications.get_id_by_name.side_effect = lambda n: names.get(n, "base-id")
    client.package_extensions.get_id.return_value = "pkg-id"
    client.software_specifications.get_id.return_value = "sw-id"
    client.repository.get_model_id.return_value = "model-id"
    client.deployments.get_id.return_value = "dep-id"
    subprocess.run([sys.executable, str(ROOT / "watson/build_package.py")], check=True, capture_output=True)
    zip_path = ROOT / "watson/build/hr_preprocessing_pkg.zip"
    assert zip_path.exists()
    sw = wh.ensure_software_spec(client, package_zip=zip_path)
    assert sw == "sw-id"
    client.software_specifications.add_package_extension.assert_called_once_with("sw-id", "pkg-id")
    mid = wh.store_model(client, object(), sw, CLEAN.head(5), [0] * 5, "m", cv_auc=0.73)
    dep = wh.create_deployment(client, mid)
    wh.update_deployment_model(client, dep, "model-id-2")
    assert (mid, dep) == ("model-id", "dep-id")
    client.deployments.update.assert_called_once()
