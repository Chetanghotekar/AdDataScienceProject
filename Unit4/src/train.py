"""Model comparison, selection and export for the Employee Attrition Analytics Platform.

Usage (local or inside a Watson Studio job):
    python src/train.py                       # full comparison + export
    python src/train.py --quick               # fewer candidates, faster
    python src/train.py --min-auc-gain 0.0    # champion/challenger gate (see watson/retrain_job.py)

Outputs
    models/attrition_model.joblib      fitted sklearn Pipeline (preprocessing + best classifier), refit on all data
    models/model_metrics.json          CV metrics of every candidate, chosen model, thresholds
    models/cv_results.csv              table of CV metrics
    data/processed/employee_risk_scores.csv   out-of-fold risk score + category per employee
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hr_preprocessing as hp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
warnings.filterwarnings("ignore")

# Lower = simpler / more interpretable. Used by the one-standard-error rule when choosing the model.
COMPLEXITY = {"Logistic Regression": 1, "Logistic Regression (balanced)": 1, "LDA": 1, "Naive Bayes (Gaussian)": 2,
              "QDA (regularised)": 3, "k-NN (k=25)": 3, "Gradient Boosting": 4, "Random Forest": 4, "SVM (RBF)": 4,
              "MLP Neural Net (16, strong reg.)": 5, "MLP Neural Net (32)": 5, "MLP Neural Net (64-32)": 5}

# Risk bands are probability cut-offs on out-of-fold predictions (documented in the technical report)
RISK_BANDS = {"low_max": 0.10, "medium_max": 0.25}   # <0.10 Low, 0.10-0.25 Medium, >=0.25 High


def candidates(quick=False):
    """name -> (family, classifier). Families: Classical ML, Bayesian, Discriminant, Neural Network."""
    c = {
        "Logistic Regression":          ("Classical ML", LogisticRegression(max_iter=3000, C=0.5)),
        "Logistic Regression (balanced)": ("Classical ML", LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")),
        "Random Forest":                ("Classical ML", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=1)),
        "Gradient Boosting":            ("Classical ML", GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=SEED)),
        "Naive Bayes (Gaussian)":       ("Bayesian", GaussianNB()),
        "LDA":                          ("Discriminant Analysis", LinearDiscriminantAnalysis()),
        "QDA (regularised)":            ("Discriminant Analysis", QuadraticDiscriminantAnalysis(reg_param=0.7)),
        "MLP Neural Net (16, strong reg.)": ("Neural Network", MLPClassifier((16,), alpha=1.0, max_iter=800, early_stopping=True, random_state=SEED)),
        "MLP Neural Net (32)":          ("Neural Network", MLPClassifier((32,), alpha=1e-2, max_iter=600, early_stopping=True, random_state=SEED)),
        "MLP Neural Net (64-32)":       ("Neural Network", MLPClassifier((64, 32), alpha=1e-1, max_iter=600, early_stopping=True, random_state=SEED)),
    }
    if not quick:
        c["SVM (RBF)"] = ("Classical ML", SVC(C=1.0, probability=True, random_state=SEED))
        c["k-NN (k=25)"] = ("Classical ML", KNeighborsClassifier(n_neighbors=25))
    return c


def load_data(path=None):
    path = Path(path) if path else ROOT / "data" / "processed" / "hr_attrition_clean.csv"
    df = pd.read_csv(path, index_col=hp.ID_COL)
    y = (df[hp.TARGET] == "Yes").astype(int)
    return df.drop(columns=[hp.TARGET]), y


def make_model(clf):
    return Pipeline([("prep", hp.build_pipeline()), ("clf", clf)])


def best_f1_threshold(y, p):
    grid = np.linspace(0.05, 0.6, 111)
    f1s = [f1_score(y, p >= t) for t in grid]
    return float(grid[int(np.argmax(f1s))]), float(max(f1s))


def evaluate(X, y, quick=False, verbose=True):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, oof = [], {}
    for name, (family, clf) in candidates(quick).items():
        t0 = time.time()
        p = cross_val_predict(make_model(clf), X, y, cv=cv, method="predict_proba")[:, 1]
        thr, f1 = best_f1_threshold(y, p)
        fold_auc = [roc_auc_score(y.iloc[te], p[te]) for _, te in cv.split(X, y)]
        rows.append({"model": name, "family": family,
                     "roc_auc": roc_auc_score(y, p), "roc_auc_fold_std": float(np.std(fold_auc)),
                     "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
                     "best_threshold": thr, "f1": f1,
                     "precision": precision_score(y, p >= thr), "recall": recall_score(y, p >= thr),
                     "balanced_acc": balanced_accuracy_score(y, p >= thr), "seconds": round(time.time() - t0, 1)})
        oof[name] = p
        if verbose:
            print(f"{name:34s} AUC={rows[-1]['roc_auc']:.3f} PR-AUC={rows[-1]['pr_auc']:.3f} F1={f1:.3f} ({rows[-1]['seconds']}s)")
    res = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return res, oof


def choose_model(res, folds=5):
    """One-standard-error rule: among models whose CV ROC-AUC is within one standard error of the best,
    prefer the simplest (lowest COMPLEXITY), breaking ties by AUC."""
    top = res.iloc[0]
    se = top["roc_auc_fold_std"] / np.sqrt(folds)
    eligible = res[res["roc_auc"] >= top["roc_auc"] - se].copy()
    eligible["complexity"] = eligible["model"].map(COMPLEXITY)
    pick = eligible.sort_values(["complexity", "roc_auc"], ascending=[True, False]).iloc[0]
    return pick, float(se), eligible["model"].tolist()


def risk_category(p):
    p = np.asarray(p)
    return np.where(p < RISK_BANDS["low_max"], "Low", np.where(p < RISK_BANDS["medium_max"], "Medium", "High"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--min-auc-gain", type=float, default=None,
                    help="if set and a previous model_metrics.json exists, only replace it when CV AUC improves by at least this much")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "data" / "processed").mkdir(parents=True, exist_ok=True)

    X, y = load_data(a.data)
    print(f"Training data: {X.shape}, attrition rate {y.mean():.1%}")
    res, oof = evaluate(X, y, a.quick)
    best, se, eligible = choose_model(res)
    print(f"\nHighest AUC: {res.iloc[0]['model']} ({res.iloc[0]['roc_auc']:.3f}); 1-SE band = {se:.3f}; eligible: {eligible}")
    print("Chosen model (simplest within 1 SE):", best["model"], f"(AUC {best['roc_auc']:.3f})")

    metrics_path = out / "models" / "model_metrics.json"
    if a.min_auc_gain is not None and metrics_path.exists():
        old = json.loads(metrics_path.read_text())["chosen"]["roc_auc"]
        if best["roc_auc"] < old + a.min_auc_gain:
            print(f"Challenger AUC {best['roc_auc']:.4f} does not beat champion {old:.4f} + {a.min_auc_gain}; keeping champion.")
            return {"promoted": False, "champion_auc": old, "challenger_auc": float(best["roc_auc"])}

    family, clf = candidates(a.quick)[best["model"]]
    final = make_model(clf).fit(X, y)                      # refit on all data for deployment
    joblib.dump(final, out / "models" / "attrition_model.joblib")

    p = oof[best["model"]]
    scores = pd.DataFrame({"attrition_probability": p.round(4), "risk_category": risk_category(p),
                           "actual_attrition": y.values}, index=X.index)
    scores.to_csv(out / "data" / "processed" / "employee_risk_scores.csv")
    res.to_csv(out / "models" / "cv_results.csv", index=False)

    band_check = scores.groupby("risk_category").agg(employees=("actual_attrition", "size"),
                                                     observed_attrition=("actual_attrition", "mean")).round(3)
    meta = {"trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
            "n_rows": int(len(X)), "attrition_rate": float(y.mean()),
            "chosen": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in best.items()},
            "selection_rule": "simplest model within one standard error of the best CV ROC-AUC", "one_se": se, "eligible_models": eligible,
            "decision_threshold": float(best["best_threshold"]), "risk_bands": RISK_BANDS,
            "risk_band_validation": band_check.reset_index().to_dict("records"),
            "input_fields": list(X.columns), "candidates": res.round(4).to_dict("records"),
            "sklearn_version": __import__("sklearn").__version__}
    metrics_path.write_text(json.dumps(meta, indent=2, default=str))
    print(band_check)
    print("Saved model + metrics to", out / "models")
    return {"promoted": True, "auc": float(best["roc_auc"]), "model": best["model"]}


if __name__ == "__main__":
    main()
