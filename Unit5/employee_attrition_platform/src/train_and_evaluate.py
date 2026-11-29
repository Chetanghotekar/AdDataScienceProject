"""
Master training and evaluation orchestrator for Employee Attrition Analytics Platform.
Trains and benchmarks:
1. Classical ML (Logistic Regression, Random Forest, XGBoost)
2. Bayesian Classifiers (Gaussian NB, Bernoulli NB)
3. Discriminant Analysis (LDA, QDA)
4. Neural Networks (PyTorch Deep MLP, Scikit-Learn MLP)
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix
)

from data_prep import load_and_prepare_data
from models_classical import get_classical_models
from models_bayesian import get_bayesian_models, BayesianOddsAnalyzer
from models_discriminant import get_discriminant_models, DiscriminantSubspaceAnalyzer
from models_neural_net import get_neural_models

def evaluate_model(name: str, model, X_train, y_train, X_test, y_test):
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    start_infer = time.time()
    y_pred = model.predict(X_test)
    infer_time = (time.time() - start_infer) / len(X_test) * 1000  # ms per sample

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        df = model.decision_function(X_test)
        y_prob = 1.0 / (1.0 + np.exp(-df))
    else:
        y_prob = y_pred.astype(float)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        'model_name': name,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'pr_auc': float(average_precision_score(y_test, y_prob)),
        'brier_score': float(brier_score_loss(y_test, y_prob)),
        'confusion_matrix': {
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
        },
        'train_time_sec': round(train_time, 4),
        'infer_latency_ms': round(infer_time, 4)
    }
    return metrics, model

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'ibm_hr_attrition.csv')
    models_dir = os.path.join(base_dir, 'models_saved')
    os.makedirs(models_dir, exist_ok=True)

    print(f"Loading data from {data_path}...")
    df, X_train, X_test, y_train, y_test, preprocessor = load_and_prepare_data(data_path)

    # Save fitted preprocessor
    preprocessor_path = os.path.join(models_dir, 'preprocessor.joblib')
    preprocessor.save(preprocessor_path)
    print(f"Preprocessor saved to {preprocessor_path}")

    # Class ratio for imbalance handling
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    class_ratio = num_neg / max(1, num_pos)
    print(f"Training set: {len(y_train)} samples ({num_pos} attrition, {num_neg} retention; ratio: {class_ratio:.2f})")

    # Assemble all candidate models
    all_models = {}
    all_models.update(get_classical_models(class_ratio=class_ratio))
    all_models.update(get_bayesian_models())
    all_models.update(get_discriminant_models())
    all_models.update(get_neural_models(input_dim=X_train.shape[1], pos_weight=class_ratio))

    results = []
    trained_instances = {}

    print("\n" + "="*80)
    print("STARTING MODEL BENCHMARKING & ADVANCED ANALYTICS COMPARISON")
    print("="*80)

    for name, model in all_models.items():
        print(f"Training and evaluating: {name}...")
        try:
            metrics, trained_model = evaluate_model(name, model, X_train, y_train, X_test, y_test)
            results.append(metrics)
            trained_instances[name] = trained_model
            print(f"  -> ROC-AUC: {metrics['roc_auc']:.4f} | Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f} | Accuracy: {metrics['accuracy']:.4f}")
        except Exception as e:
            print(f"  -> Error evaluating {name}: {e}")

    results_df = pd.DataFrame(results).sort_values(by=['roc_auc', 'recall', 'f1'], ascending=False)
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY LEADERBOARD")
    print("="*80)
    print(results_df[['model_name', 'roc_auc', 'recall', 'precision', 'f1', 'accuracy', 'train_time_sec']].to_string(index=False))

    # Save benchmark table
    results_csv_path = os.path.join(models_dir, 'model_comparison.csv')
    results_df.to_csv(results_csv_path, index=False)
    results_json_path = os.path.join(models_dir, 'all_models_metrics.json')
    with open(results_json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Bayesian In-Depth Analytics
    if 'Gaussian Naive Bayes' in trained_instances:
        gnb_model = trained_instances['Gaussian Naive Bayes']
        analyzer_bayes = BayesianOddsAnalyzer(gnb_model, preprocessor.feature_columns)
        df_bayes_diag, summary_bayes = analyzer_bayes.analyze_feature_diagnostics()
        with open(os.path.join(models_dir, 'bayesian_analysis.json'), 'w') as f:
            json.dump(summary_bayes, f, indent=2)
        df_bayes_diag.to_csv(os.path.join(models_dir, 'bayesian_feature_diagnostics.csv'), index=False)
        print("\nBayesian Odds Diagnostics exported.")

    # Discriminant In-Depth Analytics
    if 'Linear Discriminant Analysis (LDA)' in trained_instances:
        lda_model = trained_instances['Linear Discriminant Analysis (LDA)']
        analyzer_disc = DiscriminantSubspaceAnalyzer(lda_model, preprocessor.feature_columns)
        df_disc_loadings, summary_disc = analyzer_disc.get_fisher_discriminant_loadings()
        with open(os.path.join(models_dir, 'discriminant_analysis.json'), 'w') as f:
            json.dump(summary_disc, f, indent=2)
        df_disc_loadings.to_csv(os.path.join(models_dir, 'discriminant_loadings.csv'), index=False)
        print("Discriminant Subspace Analysis exported.")

    # Extract Feature Importance from best tree/linear model
    feature_importance_data = {}
    if 'Random Forest' in trained_instances:
        rf_imp = trained_instances['Random Forest'].feature_importances_
        feature_importance_data['Random Forest'] = [
            {'feature': col, 'importance': float(val)}
            for col, val in sorted(zip(preprocessor.feature_columns, rf_imp), key=lambda x: x[1], reverse=True)
        ]
    if 'XGBoost' in trained_instances:
        xgb_imp = trained_instances['XGBoost'].feature_importances_
        feature_importance_data['XGBoost'] = [
            {'feature': col, 'importance': float(val)}
            for col, val in sorted(zip(preprocessor.feature_columns, xgb_imp), key=lambda x: x[1], reverse=True)
        ]

    with open(os.path.join(models_dir, 'feature_importance.json'), 'w') as f:
        json.dump(feature_importance_data, f, indent=2)

    # Select Best Model for Deployment
    best_row = results_df.iloc[0]
    best_model_name = best_row['model_name']
    best_model = trained_instances[best_model_name]
    print(f"\n>>> BEST SELECTED MODEL FOR WATSON & API DEPLOYMENT: {best_model_name} (ROC-AUC: {best_row['roc_auc']:.4f}) <<<")

    best_model_path = os.path.join(models_dir, 'best_model.joblib')
    joblib.dump(best_model, best_model_path)

    # Also save standard XGBoost or Random Forest in case best model is custom PyTorch wrapper
    backup_model_path = os.path.join(models_dir, 'production_model_rf.joblib')
    joblib.dump(trained_instances.get('Random Forest', best_model), backup_model_path)

    metadata = {
        'best_model_name': best_model_name,
        'best_metrics': best_row.to_dict(),
        'feature_count': len(preprocessor.feature_columns),
        'feature_names': preprocessor.feature_columns,
        'training_timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'records_trained': len(y_train),
        'records_tested': len(y_test)
    }
    with open(os.path.join(models_dir, 'deployment_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved deployment metadata to {os.path.join(models_dir, 'deployment_metadata.json')}")

if __name__ == '__main__':
    main()
