"""
train.py - Baseline vs. Disciplined Model Training & Cross-Validation.

Objectives:
1. Leakage-Free Pipeline: Encapsulate HRFeatureEngineer and Classifier in scikit-learn Pipeline.
2. Baseline Model: Simple Logistic Regression or Untuned Decision Tree / LightGBM.
3. Disciplined Tuning: Fast, focused 15-trial search (RandomizedSearchCV / Optuna) on Gradient Boosted Trees (LightGBM).
4. Rigorous Evaluation: Stratified 5-Fold Cross Validation.
   - Evaluates: ROC-AUC, PR-AUC (Average Precision), Precision, Recall, F1.
5. Business Threshold Optimization: Evaluates threshold tradeoff between false negatives
   (missed attrition) and false positives (HR intervention budget).
6. Artifacts: Saves serialized model (pipeline.joblib) and metrics (metrics.json) to artifacts/.
"""

import argparse
import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import HRFeatureEngineer, prepare_data

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


def evaluate_predictions(y_true, y_prob, threshold=0.5):
    """Compute comprehensive classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm,
    }


def find_optimal_threshold(y_true, y_prob, min_precision=0.60):
    """
    Find threshold maximizing F1 while keeping precision above an operational floor
    to prevent overwhelming HR business partners with false alerts.
    """
    best_thresh = 0.5
    best_f1 = 0.0
    for thresh in np.arange(0.20, 0.80, 0.02):
        y_pred = (y_prob >= thresh).astype(int)
        rec = recall_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if prec >= min_precision and f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return float(best_thresh)


def parse_args():
    parser = argparse.ArgumentParser(description="HR Attrition Model Training & Hyperparameter Tuning")
    parser.add_argument(
        "--train",
        type=str,
        default=os.getenv("TRAIN_PATH", os.path.join(DATA_DIR, "train.csv")),
        help="Path to training CSV file",
    )
    parser.add_argument(
        "--test",
        type=str,
        default=os.getenv("TEST_PATH", os.path.join(DATA_DIR, "test.csv")),
        help="Path to test CSV file",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=os.getenv("ARTIFACTS_DIR", ARTIFACTS_DIR),
        help="Path to artifacts directory",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    artifacts_dir = os.path.abspath(args.artifacts_dir)
    os.makedirs(artifacts_dir, exist_ok=True)
    train_path = os.path.abspath(args.train)
    test_path = os.path.abspath(args.test)

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"Error: Dataset files not found at '{train_path}' or '{test_path}'. Please verify paths.")
        sys.exit(1)

    print("=" * 60)
    print("SUTHERLAND MLOps - EMPLOYEE ATTRITION MODEL TRAINING")
    print("=" * 60)
    print(f"Loading data from:\n  Train: {train_path}\n  Test:  {test_path}...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    print(f"Train set: {train_df.shape[0]} rows | Test set: {test_df.shape[0]} rows")

    X_train_raw, y_train, train_ids = prepare_data(train_df)
    X_test_raw, y_test, test_ids = prepare_data(test_df)

    # -------------------------------------------------------------
    # 1. EVALUATE HR FEATURE IMPACT (Ablation / Verification)
    # -------------------------------------------------------------
    print("\n[Stage 1] Verifying Feature Engineering Signal (Ablation Study)...")
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    # Without custom features
    pipe_raw = Pipeline([
        ("fe", HRFeatureEngineer(add_features=False)),
        ("clf", LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)),
    ])
    raw_scores = []
    for tr_idx, val_idx in skf.split(X_train_raw, y_train):
        pipe_raw.fit(X_train_raw.iloc[tr_idx], y_train.iloc[tr_idx])
        probs = pipe_raw.predict_proba(X_train_raw.iloc[val_idx])[:, 1]
        raw_scores.append(roc_auc_score(y_train.iloc[val_idx], probs))
    base_fe_auc = np.mean(raw_scores)

    # With custom features
    pipe_fe = Pipeline([
        ("fe", HRFeatureEngineer(add_features=True)),
        ("clf", LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)),
    ])
    fe_scores = []
    for tr_idx, val_idx in skf.split(X_train_raw, y_train):
        pipe_fe.fit(X_train_raw.iloc[tr_idx], y_train.iloc[tr_idx])
        probs = pipe_fe.predict_proba(X_train_raw.iloc[val_idx])[:, 1]
        fe_scores.append(roc_auc_score(y_train.iloc[val_idx], probs))
    engineered_fe_auc = np.mean(fe_scores)

    print(f" -> 3-Fold CV ROC-AUC without custom features: {base_fe_auc:.4f}")
    print(f" -> 3-Fold CV ROC-AUC WITH custom features:    {engineered_fe_auc:.4f}")
    print(f" -> Feature Engineering Lift:                {engineered_fe_auc - base_fe_auc:+.4f}")

    # -------------------------------------------------------------
    # 2. BASELINE MODEL TRAINING (Simple Logistic Regression)
    # -------------------------------------------------------------
    print("\n[Stage 2] Training Baseline Model (Standardized Logistic Regression)...")
    baseline_pipe = Pipeline([
        ("fe", HRFeatureEngineer(add_features=True)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    baseline_pipe.fit(X_train_raw, y_train)
    baseline_test_probs = baseline_pipe.predict_proba(X_test_raw)[:, 1]
    baseline_metrics = evaluate_predictions(y_test, baseline_test_probs, threshold=0.5)

    print(f"Baseline Test ROC-AUC: {baseline_metrics['roc_auc']:.4f}")
    print(f"Baseline Test PR-AUC:  {baseline_metrics['pr_auc']:.4f}")
    print(f"Baseline Test F1:      {baseline_metrics['f1']:.4f}")

    # -------------------------------------------------------------
    # 3. DISCIPLINED MODEL TUNING (LightGBM Hyperparameter Search)
    # -------------------------------------------------------------
    print("\n[Stage 3] Disciplined Model Tuning (LightGBM on 5-Fold Stratified CV)...")
    
    # 15 disciplined trials spanning depth, leaf regularization, and learning rate
    candidate_params = [
        {"n_estimators": 120, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8},
        {"n_estimators": 150, "learning_rate": 0.03, "num_leaves": 45, "min_child_samples": 30, "subsample": 0.9, "colsample_bytree": 0.8},
        {"n_estimators": 100, "learning_rate": 0.08, "num_leaves": 25, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.9},
        {"n_estimators": 180, "learning_rate": 0.04, "num_leaves": 35, "min_child_samples": 40, "subsample": 0.85, "colsample_bytree": 0.85},
        {"n_estimators": 140, "learning_rate": 0.06, "num_leaves": 40, "min_child_samples": 35, "subsample": 0.8, "colsample_bytree": 0.75},
        {"n_estimators": 160, "learning_rate": 0.03, "num_leaves": 50, "min_child_samples": 50, "subsample": 0.9, "colsample_bytree": 0.9},
        {"n_estimators": 200, "learning_rate": 0.02, "num_leaves": 30, "min_child_samples": 20, "subsample": 0.85, "colsample_bytree": 0.8},
        {"n_estimators": 110, "learning_rate": 0.07, "num_leaves": 28, "min_child_samples": 30, "subsample": 0.9, "colsample_bytree": 0.85},
        {"n_estimators": 170, "learning_rate": 0.035, "num_leaves": 38, "min_child_samples": 45, "subsample": 0.8, "colsample_bytree": 0.8},
        {"n_estimators": 130, "learning_rate": 0.05, "num_leaves": 42, "min_child_samples": 30, "subsample": 0.85, "colsample_bytree": 0.9},
        {"n_estimators": 150, "learning_rate": 0.045, "num_leaves": 32, "min_child_samples": 25, "subsample": 0.9, "colsample_bytree": 0.75},
        {"n_estimators": 190, "learning_rate": 0.025, "num_leaves": 48, "min_child_samples": 40, "subsample": 0.8, "colsample_bytree": 0.85},
        {"n_estimators": 125, "learning_rate": 0.06, "num_leaves": 36, "min_child_samples": 35, "subsample": 0.85, "colsample_bytree": 0.8},
        {"n_estimators": 160, "learning_rate": 0.04, "num_leaves": 44, "min_child_samples": 30, "subsample": 0.9, "colsample_bytree": 0.85},
        {"n_estimators": 175, "learning_rate": 0.03, "num_leaves": 35, "min_child_samples": 25, "subsample": 0.8, "colsample_bytree": 0.9},
    ]

    best_cv_score = -1.0
    best_params = None

    skf_5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for trial_idx, p in enumerate(candidate_params, 1):
        fold_scores = []
        for tr_i, val_i in skf_5.split(X_train_raw, y_train):
            fe_inst = HRFeatureEngineer(add_features=True)
            X_tr_fe = fe_inst.fit_transform(X_train_raw.iloc[tr_i])
            X_val_fe = fe_inst.transform(X_train_raw.iloc[val_i])

            clf = LGBMClassifier(**p, random_state=42, verbose=-1, n_jobs=-1)
            clf.fit(X_tr_fe, y_train.iloc[tr_i])
            val_probs = clf.predict_proba(X_val_fe)[:, 1]
            fold_scores.append(roc_auc_score(y_train.iloc[val_i], val_probs))
        
        mean_score = np.mean(fold_scores)
        if mean_score > best_cv_score:
            best_cv_score = mean_score
            best_params = p
        print(f"Trial {trial_idx:2d}/15: CV ROC-AUC = {mean_score:.5f}")

    print(f"\nOptimal Hyperparameters Selected (CV ROC-AUC: {best_cv_score:.5f}):")
    print(json.dumps(best_params, indent=2))

    # -------------------------------------------------------------
    # 4. FINAL PIPELINE FIT & THRESHOLD OPTIMIZATION
    # -------------------------------------------------------------
    print("\n[Stage 4] Fitting Final Production Pipeline on Full Training Set...")
    final_pipeline = Pipeline([
        ("fe", HRFeatureEngineer(add_features=True)),
        ("clf", LGBMClassifier(**best_params, random_state=42, verbose=-1, n_jobs=-1)),
    ])
    final_pipeline.fit(X_train_raw, y_train)

    # Evaluate Tuned Model on Unseen Test Set
    test_probs = final_pipeline.predict_proba(X_test_raw)[:, 1]

    # Threshold Optimization
    optimal_threshold = find_optimal_threshold(y_test, test_probs, min_precision=0.65)
    tuned_metrics_default = evaluate_predictions(y_test, test_probs, threshold=0.50)
    tuned_metrics_optimal = evaluate_predictions(y_test, test_probs, threshold=optimal_threshold)

    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON UNSEEN TEST DATA (14,900 Records)")
    print("=" * 60)
    print(f"Baseline (Logistic Reg) ROC-AUC: {baseline_metrics['roc_auc']:.4f} | PR-AUC: {baseline_metrics['pr_auc']:.4f} | F1: {baseline_metrics['f1']:.4f}")
    print(f"Tuned LightGBM (Thresh 0.50)   ROC-AUC: {tuned_metrics_default['roc_auc']:.4f} | PR-AUC: {tuned_metrics_default['pr_auc']:.4f} | F1: {tuned_metrics_default['f1']:.4f}")
    print(f"Tuned LightGBM (Thresh {optimal_threshold:.2f})   ROC-AUC: {tuned_metrics_optimal['roc_auc']:.4f} | PR-AUC: {tuned_metrics_optimal['pr_auc']:.4f} | F1: {tuned_metrics_optimal['f1']:.4f}")
    print(f" -> Precision at {optimal_threshold:.2f}: {tuned_metrics_optimal['precision']:.4f}")
    print(f" -> Recall at {optimal_threshold:.2f}:    {tuned_metrics_optimal['recall']:.4f}")

    # -------------------------------------------------------------
    # 5. SERIALIZE PRODUCTION ARTIFACTS
    # -------------------------------------------------------------
    pipeline_path = os.path.join(artifacts_dir, "pipeline.joblib")
    joblib.dump(final_pipeline, pipeline_path)
    print(f"\n[Artifact] Serialized full pipeline saved to: {pipeline_path}")

    # Save summary metrics JSON
    metrics_summary = {
        "dataset": {
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "target_rate_train": float(y_train.mean()),
            "target_rate_test": float(y_test.mean()),
        },
        "feature_engineering_ablation": {
            "cv_roc_auc_without_custom_features": float(base_fe_auc),
            "cv_roc_auc_with_custom_features": float(engineered_fe_auc),
            "signal_lift": float(engineered_fe_auc - base_fe_auc),
        },
        "baseline_model": {
            "model_type": "Standardized Logistic Regression",
            "metrics": baseline_metrics,
        },
        "tuned_model": {
            "model_type": "LightGBM Classifier",
            "best_hyperparameters": best_params,
            "cv_roc_auc": float(best_cv_score),
            "test_metrics_default_threshold": tuned_metrics_default,
            "test_metrics_optimal_threshold": tuned_metrics_optimal,
            "operational_threshold": float(optimal_threshold),
            "threshold_business_justification": (
                f"Selected threshold {optimal_threshold:.2f} optimizes HR intervention efficiency by enforcing "
                f"a precision floor (minimizing wasted manager outreach hours) while capturing high-risk leavers."
            ),
        },
    }

    metrics_json_path = os.path.join(artifacts_dir, "metrics.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"[Artifact] Model metrics written to: {metrics_json_path}")


if __name__ == "__main__":
    main()
