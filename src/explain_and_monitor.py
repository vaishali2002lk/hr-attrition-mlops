"""
explain_and_monitor.py - Explainability & Statistical Drift Detection.

Deliverable 2 Requirements:
1. Scalable SHAP Explainability:
   - Global Drivers: Top 10 global attrition drivers (summary plot saved + ranked JSON/CSV in artifacts/).
   - Local Drivers: Top 3 local SHAP drivers (feature name, employee value, risk direction)
     for 3 sample high-risk employees from test.csv (keyed by Employee ID).
   - Speed optimization: Uses representative stratified subsample (3,000 rows) as documented in brief.
2. Pre-Label Statistical Drift Detection:
   - Population Stability Index (PSI) & Kolmogorov-Smirnov (KS) tests for numeric features.
   - Chi-Square test for categorical and ordinal features.
   - Clear Warning (PSI > 0.10) & Critical (PSI > 0.25) alert thresholds.
   - Check 1 (Baseline Check): Untouched test.csv vs train.csv (minimal/no drift expected).
   - Check 2 (Simulated Drift Check): Perturbed copy (e.g., shifted Monthly Income, altered Work-Life Balance)
     validating that drifted features are flagged cleanly.
"""

import argparse
import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless CLI / Docker
import matplotlib.pyplot as plt
import shap

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import ID_COL, prepare_data

ARTIFACTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "artifacts"))
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))


# =====================================================================
# 1. DRIFT DETECTION ALGORITHMS (PSI, KS-Test, Chi-Square)
# =====================================================================

def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10) -> float:
    """
    Compute Population Stability Index (PSI) between baseline and target distributions.
    Standard MLOps Benchmarks:
      - PSI < 0.10: No significant shift (Green)
      - 0.10 <= PSI < 0.25: Moderate shift / Warning (Yellow)
      - PSI >= 0.25: Significant drift / Critical Alert (Red)
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Determine quantile bins based on reference (expected) distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bins = np.percentile(expected, percentiles)
    bins[0] = -np.inf
    bins[-1] = np.inf
    # Ensure monotonic bins if multiple quantiles are identical
    bins = np.unique(bins)
    if len(bins) < 2:
        return 0.0

    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)

    # Convert to fractions with small epsilon smoothing
    eps = 1e-4
    expected_pct = (expected_counts + eps) / (len(expected) + eps * len(expected_counts))
    actual_pct = (actual_counts + eps) / (len(actual) + eps * len(actual_counts))

    psi_val = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_val)


def run_drift_analysis(ref_df: pd.DataFrame, curr_df: pd.DataFrame, label: str = "Batch"):
    """
    Run comprehensive numeric and categorical drift checks across all features.
    """
    drift_report = {
        "analysis_label": label,
        "reference_rows": int(len(ref_df)),
        "current_rows": int(len(curr_df)),
        "features": {},
        "summary": {"total_features": 0, "green": 0, "warning": 0, "critical": 0},
    }

    feature_cols = [c for c in ref_df.columns if c not in [ID_COL, "Attrition"]]

    for col in feature_cols:
        ref_s = ref_df[col]
        curr_s = curr_df[col]

        is_numeric = pd.api.types.is_numeric_dtype(ref_s) and len(ref_s.unique()) > 10

        if is_numeric:
            psi = calculate_psi(ref_s.values, curr_s.values)
            ks_stat, ks_p = stats.ks_2samp(ref_s.dropna(), curr_s.dropna())
            test_type = "Numeric (PSI + KS-Test)"
            stat_metric = float(psi)
            p_val = float(ks_p)
            
            if psi >= 0.25 or ks_p < 0.001:
                status = "CRITICAL"
            elif psi >= 0.10 or ks_p < 0.05:
                status = "WARNING"
            else:
                status = "GREEN"
        else:
            # Categorical / Ordinal Chi-Square Contingency Test
            all_cats = list(set(ref_s.unique()).union(set(curr_s.unique())))
            ref_counts = ref_s.value_counts().reindex(all_cats, fill_value=0)
            curr_counts = curr_s.value_counts().reindex(all_cats, fill_value=0)
            contingency = np.array([ref_counts.values, curr_counts.values])
            try:
                chi2, chi_p, _, _ = stats.chi2_contingency(contingency + 1e-2)
            except Exception:
                chi2, chi_p = 0.0, 1.0

            # Categorical PSI
            ref_pct = (ref_counts + 1e-4) / (len(ref_s) + 1e-4 * len(all_cats))
            curr_pct = (curr_counts + 1e-4) / (len(curr_s) + 1e-4 * len(all_cats))
            psi = float(np.sum((curr_pct - ref_pct) * np.log(curr_pct / ref_pct)))
            
            test_type = "Categorical (Chi2 + PSI)"
            stat_metric = psi
            p_val = float(chi_p)

            if psi >= 0.25 or chi_p < 0.001:
                status = "CRITICAL"
            elif psi >= 0.10 or chi_p < 0.05:
                status = "WARNING"
            else:
                status = "GREEN"

        drift_report["features"][col] = {
            "type": test_type,
            "psi": round(stat_metric, 4),
            "p_value": round(p_val, 6),
            "status": status,
        }
        drift_report["summary"]["total_features"] += 1
        drift_report["summary"][status.lower()] += 1

    return drift_report


# =====================================================================
# 2. SHAP EXPLAINABILITY (Global & Local)
# =====================================================================

def run_shap_analysis(
    pipeline,
    X_raw: pd.DataFrame,
    ids: pd.Series,
    y_prob: np.ndarray,
    artifacts_dir: str = ARTIFACTS_DIR,
):
    """
    Calculates TreeSHAP values for both global insights and individual high-risk cases.
    """
    os.makedirs(artifacts_dir, exist_ok=True)
    print("\n[Explainability] Running SHAP Analysis...")
    fe = pipeline.named_steps["fe"]
    clf = pipeline.named_steps["clf"]

    # Transform input features using pipeline's fitted feature engineer
    X_trans = fe.transform(X_raw)
    feature_names = X_trans.columns.tolist()

    # Stratified representative subsample of 3,000 rows as per design brief for high performance
    np.random.seed(42)
    sample_size = min(3000, len(X_trans))
    sample_indices = np.random.choice(len(X_trans), size=sample_size, replace=False)
    X_sample = X_trans.iloc[sample_indices]

    print(f" -> Computing TreeSHAP on representative subsample ({sample_size} records)...")
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_sample)

    # In binary classification, LightGBM tree explainer returns either array for positive class or list of two classes
    if isinstance(shap_values, list):
        sv = shap_values[1]  # positive class (attrition = Left)
    elif len(shap_values.shape) == 3:
        sv = shap_values[:, :, 1]
    else:
        sv = shap_values

    # 1. GLOBAL SHAP DRIVERS (Top 10)
    mean_abs_shap = np.abs(sv).mean(axis=0)
    driver_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

    top_10_global = driver_df.head(10).to_dict(orient="records")

    # Save ranked CSV & JSON
    driver_df.to_csv(os.path.join(artifacts_dir, "global_shap_drivers.csv"), index=False)
    with open(os.path.join(artifacts_dir, "top_10_global_drivers.json"), "w", encoding="utf-8") as f:
        json.dump(top_10_global, f, indent=2)

    # Save summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_sample, max_display=10, show=False)
    plt.title("Top 10 Global Drivers of Employee Attrition (TreeSHAP)", fontsize=13, pad=15)
    plt.tight_layout()
    summary_plot_path = os.path.join(artifacts_dir, "shap_summary.png")
    plt.savefig(summary_plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f" -> Global SHAP summary plot saved to: {summary_plot_path}")

    # 2. LOCAL SHAP DRIVERS FOR 3 HIGH-RISK EMPLOYEES
    # Find 3 highest predicted attrition probabilities in test set
    high_risk_indices = np.argsort(y_prob)[-3:][::-1]
    local_explanations = []

    for idx in high_risk_indices:
        emp_id = int(ids.iloc[idx]) if ids is not None else int(idx)
        prob = float(y_prob[idx])
        row_trans = X_trans.iloc[[idx]]
        row_sv = explainer.shap_values(row_trans)
        if isinstance(row_sv, list):
            r_sv = row_sv[1][0]
        elif len(row_sv.shape) == 3:
            r_sv = row_sv[0, :, 1]
        else:
            r_sv = row_sv[0]

        # Top 3 drivers for this individual
        top_driver_indices = np.argsort(np.abs(r_sv))[-3:][::-1]
        drivers = []
        for d_idx in top_driver_indices:
            feat_name = feature_names[d_idx]
            feat_val = float(row_trans.iloc[0, d_idx])
            shap_impact = float(r_sv[d_idx])
            risk_direction = "INCREASES Attrition Risk (+)" if shap_impact > 0 else "DECREASES Attrition Risk (-)"
            drivers.append({
                "feature": feat_name,
                "employee_value": round(feat_val, 4),
                "shap_impact": round(shap_impact, 4),
                "direction": risk_direction,
            })

        local_explanations.append({
            "employee_id": emp_id,
            "attrition_probability": round(prob, 4),
            "top_3_drivers": drivers,
        })

    with open(os.path.join(artifacts_dir, "local_high_risk_drivers.json"), "w", encoding="utf-8") as f:
        json.dump(local_explanations, f, indent=2)
    print(f" -> Local SHAP drivers for 3 high-risk employees saved to: {os.path.join(artifacts_dir, 'local_high_risk_drivers.json')}")

    return top_10_global, local_explanations


# =====================================================================
# 3. MAIN EXECUTION
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="HR Attrition Explainability & Drift Detection CLI")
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
        "--model",
        type=str,
        default=os.getenv("MODEL_PATH", os.path.join(ARTIFACTS_DIR, "pipeline.joblib")),
        help="Path to trained pipeline artifact",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=os.getenv("ARTIFACTS_DIR", ARTIFACTS_DIR),
        help="Path to directory for output artifacts",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    artifacts_dir = os.path.abspath(args.artifacts_dir)
    os.makedirs(artifacts_dir, exist_ok=True)
    pipeline_path = os.path.abspath(args.model)

    if not os.path.exists(pipeline_path):
        print(f"Pipeline artifact not found at '{pipeline_path}'. Please run src/train.py first.")
        sys.exit(1)

    train_path = os.path.abspath(args.train)
    test_path = os.path.abspath(args.test)
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"Dataset files not found at '{train_path}' or '{test_path}'.")
        sys.exit(1)

    print("=" * 60)
    print("SUTHERLAND MLOps - EXPLAINABILITY & DRIFT MONITORING")
    print("=" * 60)

    pipeline = joblib.load(pipeline_path)
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train_raw, y_train, _ = prepare_data(train_df)
    X_test_raw, y_test, test_ids = prepare_data(test_df)

    test_probs = pipeline.predict_proba(X_test_raw)[:, 1]

    # 1. RUN SHAP
    top_10, local_cases = run_shap_analysis(
        pipeline, X_test_raw, test_ids, test_probs, artifacts_dir=artifacts_dir
    )

    print("\n--- TOP 5 GLOBAL ATTRITION DRIVERS ---")
    for rank, d in enumerate(top_10[:5], 1):
        print(f"  {rank}. {d['feature']:<30} | Mean |SHAP|: {d['mean_abs_shap']:.4f}")

    print("\n--- SAMPLE HIGH-RISK EMPLOYEE EXPLANATION ---")
    sample_emp = local_cases[0]
    print(f"Employee ID: {sample_emp['employee_id']} | Attrition Probability: {sample_emp['attrition_probability']:.1%}")
    for d in sample_emp["top_3_drivers"]:
        print(f"  • {d['feature']}: value={d['employee_value']} -> {d['direction']} (SHAP: {d['shap_impact']:+.3f})")

    # 2. PRE-LABEL DRIFT CHECKS
    print("\n[Monitoring] Running Pre-Label Statistical Drift Detection...")

    # Check 1: Baseline Check (Untouched test.csv vs train.csv)
    print(" -> Executing Check 1: Untouched Test vs Train Baseline...")
    check1_report = run_drift_analysis(train_df, test_df, label="Check 1: Baseline Untouched Test vs Train")
    print(f"    Result: {check1_report['summary']['green']} Green, {check1_report['summary']['warning']} Warning, {check1_report['summary']['critical']} Critical")

    # Check 2: Simulated Drift Check (Perturbed copy simulating economic & policy shifts)
    print(" -> Executing Check 2: Simulated Production Shift (Severe salary deflation & burnout)...")
    perturbed_df = test_df.copy()
    # Simulate a major compensation cut/market inflation shock (-25% Monthly Income)
    perturbed_df["Monthly Income"] = (perturbed_df["Monthly Income"] * 0.75).astype(int)
    # Simulate policy recall from remote to mandatory in-office + overtime spike
    perturbed_df["Work-Life Balance"] = "Poor"
    perturbed_df["Overtime"] = "Yes"

    check2_report = run_drift_analysis(train_df, perturbed_df, label="Check 2: Simulated Drifted Batch")
    print(f"    Result: {check2_report['summary']['green']} Green, {check2_report['summary']['warning']} Warning, {check2_report['summary']['critical']} Critical")
    print("    Flagged Drifted Features:")
    for feat, res in check2_report["features"].items():
        if res["status"] in ["WARNING", "CRITICAL"]:
            print(f"      [!] {feat:<22} -> Status: {res['status']:<8} (PSI: {res['psi']:.3f}, p-val: {res['p_value']:.4e})")

    # Save comprehensive drift report JSON
    full_drift_report = {
        "drift_thresholds": {
            "psi_green": "< 0.10",
            "psi_warning": "0.10 - 0.25 (triggers data pipeline audit)",
            "psi_critical": ">= 0.25 (triggers operational alert & scheduled model retraining)",
        },
        "check_1_baseline": check1_report,
        "check_2_simulated_drift": check2_report,
    }

    drift_report_path = os.path.join(artifacts_dir, "drift_report.json")
    with open(drift_report_path, "w", encoding="utf-8") as f:
        json.dump(full_drift_report, f, indent=2)
    print(f"\n[Artifact] Drift report successfully exported to: {drift_report_path}")


if __name__ == "__main__":
    main()
