"""
predict.py - Production Batch Scoring CLI.

Deliverable 3 Requirements:
1. Batch CLI Script:
   Loads saved pipeline from artifacts/, validates expected input columns,
   and outputs a scored CSV containing:
   - Employee ID
   - attrition_probability
   - high_risk_flag (using the validated business threshold from metrics.json)
2. Command-Line Arguments:
   --input  : path to input CSV file (default: data/test.csv)
   --output : path to output CSV file (default: artifacts/predictions.csv)
   --threshold : optional custom threshold override (float)
3. Zero Hardcoded Environment Paths:
   Accepts paths via CLI arguments or environment variables, facilitating seamless execution
   inside Docker and GCP Cloud Run Jobs.
"""

import argparse
import json
import os
import sys
import joblib
import pandas as pd

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.features import ID_COL, EXPECTED_FEATURE_COLUMNS, prepare_data

DEFAULT_INPUT = os.getenv("INPUT_PATH", os.path.join("data", "test.csv"))
DEFAULT_OUTPUT = os.getenv("OUTPUT_PATH", os.path.join("artifacts", "predictions.csv"))
DEFAULT_MODEL = os.getenv("MODEL_PATH", os.path.join("artifacts", "pipeline.joblib"))
DEFAULT_METRICS = os.getenv("METRICS_PATH", os.path.join("artifacts", "metrics.json"))


def load_threshold(metrics_path: str) -> float:
    """Read optimal operational threshold from metrics.json, fallback to 0.38 or 0.50."""
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return float(data.get("tuned_model", {}).get("operational_threshold", 0.38))
        except Exception:
            pass
    return 0.38


def parse_args():
    parser = argparse.ArgumentParser(description="Batch Scoring CLI for Employee Attrition Model")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="Path to input CSV")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="Path to destination predictions CSV")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Path to saved pipeline artifact")
    parser.add_argument("--threshold", type=float, default=None, help="Custom probability threshold override")
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve paths
    input_path = os.path.abspath(args.input)
    output_path = os.path.abspath(args.output)
    model_path = os.path.abspath(args.model)

    print("=" * 60)
    print("SUTHERLAND BATCH SCORING SERVICE")
    print("=" * 60)
    print(f"Input file:   {input_path}")
    print(f"Output file:  {output_path}")
    print(f"Model path:   {model_path}")

    if not os.path.exists(input_path):
        print(f"Error: Input file does not exist at {input_path}")
        sys.exit(1)

    if not os.path.exists(model_path):
        print(f"Error: Model pipeline artifact does not exist at {model_path}. Run train.py first.")
        sys.exit(1)

    # Determine threshold
    metrics_path = os.path.abspath(DEFAULT_METRICS)
    threshold = args.threshold if args.threshold is not None else load_threshold(metrics_path)
    print(f"Operational Attrition Threshold: {threshold:.2f}")

    # Load data
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} records for scoring.")

    # Validate expected input feature columns
    missing_cols = [c for c in EXPECTED_FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        print(f"Error: Input schema validation failed! Missing {len(missing_cols)} required column(s): {missing_cols}")
        sys.exit(1)
    print(f"Schema validation passed: All {len(EXPECTED_FEATURE_COLUMNS)} expected feature columns verified.")

    if ID_COL not in df.columns:
        print(f"Warning: '{ID_COL}' column not found in input data. Generating synthetic sequential IDs.")
        df[ID_COL] = range(1, len(df) + 1)

    X_raw, _, employee_ids = prepare_data(df)

    # Load pipeline
    pipeline = joblib.load(model_path)

    # Predict probabilities
    probabilities = pipeline.predict_proba(X_raw)[:, 1]
    high_risk_flags = (probabilities >= threshold).astype(int)

    # Format output DataFrame
    output_df = pd.DataFrame({
        ID_COL: employee_ids,
        "attrition_probability": probabilities.round(4),
        "high_risk_flag": high_risk_flags,
    })

    # Ensure target output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_df.to_csv(output_path, index=False)

    flagged_count = int(output_df["high_risk_flag"].sum())
    flagged_rate = flagged_count / len(output_df)

    print(f"\n[Scoring Complete]")
    print(f"Total Scored:      {len(output_df):,}")
    print(f"High-Risk Flagged: {flagged_count:,} ({flagged_rate:.1%})")
    print(f"Predictions saved: {output_path}")
    print("\nSample Output (First 5 Rows):")
    print(output_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
