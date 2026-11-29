"""
Model Training, Evaluation, Hyperparameter Tuning, and Visualization Pipeline.
Covers Classification (Logistic Regression, Decision Tree, Random Forest, XGBoost)
and Regression (Job Satisfaction Score Prediction).
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report,
    mean_absolute_error, root_mean_squared_error, r2_score
)

# Styling configuration
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "figure.titlesize": 16,
    "figure.autolayout": True
})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
DATA_PATH = PROJECT_ROOT.parent / "Unit1" / "data" / "raw" / "employee_attrition.csv"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

def load_and_preprocess_data():
    """Load raw dataset and apply necessary cleaning and encoding."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    
    # 1. Drop redundant / constant columns
    drop_cols = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # 2. Binary encode target
    df_clean["Attrition"] = (df_clean["Attrition"] == "Yes").astype(int)
    
    # 3. Categorical encoding
    cat_cols = df_clean.select_dtypes(include=["object"]).columns.tolist()
    df_encoded = pd.get_dummies(df_clean, columns=cat_cols, drop_first=True)
    
    X = df_encoded.drop(columns=["Attrition"])
    y = df_encoded["Attrition"]
    
    # 80/20 Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test, df_clean

def train_and_evaluate_classifiers(X_train, X_test, y_train, y_test):
    """Train and evaluate baseline and tuned classification models."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    imbalance_ratio = (len(y_train) - sum(y_train)) / sum(y_train) # ~5.2
    
    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            X_train_scaled, X_test_scaled
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
            X_train, X_test
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced", random_state=42),
            X_train, X_test
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, scale_pos_weight=imbalance_ratio, eval_metric="logloss", random_state=42),
            X_train, X_test
        )
    }
    
    results = {}
    roc_data = {}
    cm_data = {}
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for name, (model, X_tr, X_te) in models.items():
        print(f"Training {name}...")
        # 5-Fold Cross Validation
        cv_scores = cross_validate(
            model, X_tr, y_train, cv=skf,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"]
        )
        
        # Fit on full training set and evaluate on test set
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, auc)
        cm_data[name] = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "CV_Accuracy_Mean": round(cv_scores["test_accuracy"].mean(), 4),
            "CV_Recall_Mean": round(cv_scores["test_recall"].mean(), 4),
            "CV_F1_Mean": round(cv_scores["test_f1"].mean(), 4),
            "CV_ROC_AUC_Mean": round(cv_scores["test_roc_auc"].mean(), 4),
            "model_obj": model
        }
        
    return results, roc_data, cm_data, scaler

def tune_best_model(X_train, y_train, X_test, y_test):
    """Perform Hyperparameter Tuning on Random Forest and XGBoost."""
    print("Performing Hyperparameter Tuning for Random Forest and XGBoost...")
    imbalance_ratio = (len(y_train) - sum(y_train)) / sum(y_train)
    
    # 1. Random Forest Grid Search
    rf_param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [6, 10, None],
        "min_samples_split": [2, 5],
        "class_weight": ["balanced", "balanced_subsample"]
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        rf_param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
        n_jobs=-1
    )
    rf_grid.fit(X_train, y_train)
    best_rf = rf_grid.best_estimator_
    y_pred_rf = best_rf.predict(X_test)
    y_prob_rf = best_rf.predict_proba(X_test)[:, 1]
    
    # 2. XGBoost Grid Search
    xgb_param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5],
        "learning_rate": [0.03, 0.1],
        "subsample": [0.8, 1.0],
        "scale_pos_weight": [imbalance_ratio]
    }
    xgb_grid = GridSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42),
        xgb_param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
        n_jobs=-1
    )
    xgb_grid.fit(X_train, y_train)
    best_xgb = xgb_grid.best_estimator_
    y_pred_xgb = best_xgb.predict(X_test)
    y_prob_xgb = best_xgb.predict_proba(X_test)[:, 1]
    
    tuned_summary = {
        "Tuned Random Forest": {
            "Best_Params": rf_grid.best_params_,
            "Accuracy": round(accuracy_score(y_test, y_pred_rf), 4),
            "Precision": round(precision_score(y_test, y_pred_rf), 4),
            "Recall": round(recall_score(y_test, y_pred_rf), 4),
            "F1": round(f1_score(y_test, y_pred_rf), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob_rf), 4),
            "model_obj": best_rf
        },
        "Tuned XGBoost": {
            "Best_Params": xgb_grid.best_params_,
            "Accuracy": round(accuracy_score(y_test, y_pred_xgb), 4),
            "Precision": round(precision_score(y_test, y_pred_xgb), 4),
            "Recall": round(recall_score(y_test, y_pred_xgb), 4),
            "F1": round(f1_score(y_test, y_pred_xgb), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob_xgb), 4),
            "model_obj": best_xgb
        }
    }
    return tuned_summary

def run_regression_task(df_clean):
    """
    Optional Business Task: Predict Employee Satisfaction Score (JobSatisfaction).
    Evaluates MAE, RMSE, and R2.
    """
    print("Running Regression Task: Predicting JobSatisfaction...")
    # Prepare data for regression
    df_reg = df_clean.copy()
    cat_cols = df_reg.select_dtypes(include=["object"]).columns.tolist()
    df_encoded = pd.get_dummies(df_reg, columns=cat_cols, drop_first=True)
    
    X_reg = df_encoded.drop(columns=["JobSatisfaction"])
    y_reg = df_encoded["JobSatisfaction"]
    
    X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    
    # 1. Ridge Regressor
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_tr_s, y_tr)
    y_pred_ridge = ridge.predict(X_te_s)
    
    # 2. Random Forest Regressor
    rf_reg = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42)
    rf_reg.fit(X_tr, y_tr)
    y_pred_rf = rf_reg.predict(X_te)
    
    reg_results = {
        "Ridge Regression": {
            "MAE": round(mean_absolute_error(y_te, y_pred_ridge), 4),
            "RMSE": round(root_mean_squared_error(y_te, y_pred_ridge), 4),
            "R2": round(r2_score(y_te, y_pred_ridge), 4)
        },
        "Random Forest Regressor": {
            "MAE": round(mean_absolute_error(y_te, y_pred_rf), 4),
            "RMSE": round(root_mean_squared_error(y_te, y_pred_rf), 4),
            "R2": round(r2_score(y_te, y_pred_rf), 4)
        }
    }
    return reg_results

def plot_evaluation_charts(results, roc_data, cm_data, feature_names, best_rf):
    """Generate and save publication-quality evaluation figures."""
    # 1. ROC Curves
    plt.figure(figsize=(10, 7))
    colors = ["#2b5c8f", "#e67e22", "#27ae60", "#d9534f"]
    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=color, linewidth=2.5)
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random Guess (AUC = 0.500)")
    plt.title("ROC Curves Comparison Across Classification Algorithms", fontsize=14, weight="bold")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall / Sensitivity)")
    plt.legend(loc="lower right", fontsize=11)
    plt.savefig(FIGURES_DIR / "roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'roc_curves.png'}")
    
    # 2. Model Performance Bar Chart
    df_perf = pd.DataFrame([
        {
            "Model": name,
            "Accuracy": res["Accuracy"],
            "Precision": res["Precision"],
            "Recall": res["Recall"],
            "F1": res["F1"],
            "ROC-AUC": res["ROC-AUC"]
        }
        for name, res in results.items()
    ]).melt(id_vars="Model", var_name="Metric", value_name="Score")
    
    plt.figure(figsize=(13, 6))
    sns.barplot(data=df_perf, x="Metric", y="Score", hue="Model", palette="muted", edgecolor="black")
    plt.title("Classification Performance Metrics Across Models (Test Set)", fontsize=14, weight="bold")
    plt.ylim(0, 1.05)
    plt.legend(title="Algorithm", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'model_comparison.png'}")
    
    # 3. Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    for i, (name, cm) in enumerate(cm_data.items()):
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[i], cbar=False,
                    annot_kws={"size": 14, "weight": "bold"},
                    xticklabels=["Retained (0)", "Departed (1)"],
                    yticklabels=["Retained (0)", "Departed (1)"])
        axes[i].set_title(f"{name}\nConfusion Matrix", weight="bold")
        axes[i].set_xlabel("Predicted Label")
        axes[i].set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'confusion_matrices.png'}")
    
    # 4. Feature Importance Plot
    importances = best_rf.feature_importances_
    feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(by="Importance", ascending=False).head(15)
    
    plt.figure(figsize=(12, 7))
    sns.barplot(data=feat_df, x="Importance", y="Feature", color="#2b5c8f", edgecolor="black")
    plt.title("Top 15 Most Important Predictors of Employee Attrition (Random Forest)", fontsize=14, weight="bold")
    plt.xlabel("Gini Feature Importance")
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {FIGURES_DIR / 'feature_importance.png'}")

def main():
    print("--- Executing Unit 3 Modeling Pipeline ---")
    X_train, X_test, y_train, y_test, df_clean = load_and_preprocess_data()
    print(f"Dataset split: Train shape {X_train.shape}, Test shape {X_test.shape}")
    print(f"Test Class Balance: {dict(y_test.value_counts())}")
    
    results, roc_data, cm_data, scaler = train_and_evaluate_classifiers(X_train, X_test, y_train, y_test)
    tuned_summary = tune_best_model(X_train, y_train, X_test, y_test)
    reg_results = run_regression_task(df_clean)
    
    plot_evaluation_charts(results, roc_data, cm_data, X_train.columns.tolist(), results["Random Forest"]["model_obj"])
    
    # Save metrics table to JSON/CSV for reporting
    metrics_summary = {
        "baseline_models": {k: {m: v for m, v in val.items() if m != "model_obj"} for k, val in results.items()},
        "tuned_models": {k: {m: v for m, v in val.items() if m != "model_obj"} for k, val in tuned_summary.items()},
        "regression_task": reg_results
    }
    with open(PROJECT_ROOT / "deliverables" / "model_metrics_summary.json", "w") as f:
        json.dump(metrics_summary, f, indent=4)
        
    print("\nMetrics Summary:")
    print(json.dumps(metrics_summary, indent=2))
    print("\n--- Pipeline execution complete! ---")

if __name__ == "__main__":
    main()
