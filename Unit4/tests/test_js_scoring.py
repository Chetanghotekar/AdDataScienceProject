"""The dashboard what-if panel uses a JavaScript port of the model. Compare it with the Python pipeline on real records."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hr_preprocessing  # noqa: F401,E402


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_matches_python(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "dashboard/build_dashboard.py")], check=True, capture_output=True)
    X = pd.read_csv(ROOT / "data/processed/hr_attrition_clean.csv", index_col="EmployeeNumber").drop(columns=["Attrition"])
    sample = X.sample(300, random_state=3)
    py = joblib.load(ROOT / "models/attrition_model.joblib").predict_proba(sample)[:, 1]
    rows = sample.to_dict("records")
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    js = f"""
    const {{scoreEmployee}} = require({json.dumps(str(ROOT / 'dashboard/scoring.js'))});
    const spec = require({json.dumps(str(ROOT / 'dashboard/scoring_spec.json'))});
    const rows = require({json.dumps(str(tmp_path / 'rows.json'))});
    console.log(JSON.stringify(rows.map(r => scoreEmployee(spec, r).p)));
    """
    out = subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True).stdout
    js_p = np.array(json.loads(out))
    assert np.max(np.abs(js_p - py)) < 1e-6, np.max(np.abs(js_p - py))
