"""
features.py - HR Domain Feature Engineering & Leakage-Free Preprocessing Pipeline.

Design Principles:
1. Zero Data Leakage: All fit parameters (medians, means, encodings) are strictly
   computed on training folds and frozen before applying to evaluation/test sets.
2. Domain-Driven Workforce Features:
   - Promotion Stagnation Index: Promotions relative to tenure at company.
   - Compensation Ratio by Role: Employee income relative to peer role median.
   - Burnout Risk Score: Composite interaction of Overtime, Work-Life Balance & Job Satisfaction.
   - Early Tenure Flight Risk: High-risk indicator for early tenure combined with low recognition/satisfaction.
   - Distance vs Remote Strain: Commute penalty mitigated by remote work flexibility.
3. Clean Transformer Architecture: BaseEstimator / TransformerMixin compatible with scikit-learn Pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Define column specifications
ID_COL = "Employee ID"
TARGET_COL = "Attrition"

ORDINAL_MAPPINGS = {
    "Work-Life Balance": {"Poor": 1, "Fair": 2, "Good": 3, "Excellent": 4},
    "Job Satisfaction": {"Low": 1, "Medium": 2, "High": 3, "Very High": 4},
    "Performance Rating": {"Low": 1, "Below Average": 2, "Average": 3, "High": 4},
    "Education Level": {
        "High School": 1,
        "Associate Degree": 2,
        "Bachelor’s Degree": 3,
        "Master’s Degree": 4,
        "PhD": 5,
    },
    "Job Level": {"Entry": 1, "Mid": 2, "Senior": 3},
    "Company Size": {"Small": 1, "Medium": 2, "Large": 3},
    "Company Reputation": {"Poor": 1, "Fair": 2, "Good": 3, "Excellent": 4},
    "Employee Recognition": {"Low": 1, "Medium": 2, "High": 3, "Very High": 4},
}

BINARY_COLS = [
    "Overtime",
    "Remote Work",
    "Leadership Opportunities",
    "Innovation Opportunities",
]

NOMINAL_COLS = ["Gender", "Job Role", "Marital Status"]

NUMERIC_COLS = [
    "Age",
    "Years at Company",
    "Monthly Income",
    "Number of Promotions",
    "Distance from Home",
    "Number of Dependents",
    "Company Tenure",
]

# Complete set of 22 predictive feature columns expected in production batches
EXPECTED_FEATURE_COLUMNS = (
    list(ORDINAL_MAPPINGS.keys()) + BINARY_COLS + NOMINAL_COLS + NUMERIC_COLS
)


class HRFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-free HR Domain Feature Engineering Transformer.
    Calculates reference statistics (e.g., median income per role & job level)
    during fit() strictly on training data, then transforms train/test.
    """

    def __init__(self, add_features: bool = True):
        self.add_features = add_features
        self.role_level_median_income_ = {}
        self.global_median_income_ = None

    def fit(self, X: pd.DataFrame, y=None):
        df = X.copy()
        # Compute reference median monthly income by Job Role and Job Level
        if "Monthly Income" in df.columns and "Job Role" in df.columns and "Job Level" in df.columns:
            group_stats = df.groupby(["Job Role", "Job Level"])["Monthly Income"].median().to_dict()
            self.role_level_median_income_ = group_stats
            self.global_median_income_ = df["Monthly Income"].median()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Clean column names (standardize apostrophes in Master's Degree if present)
        if "Education Level" in df.columns:
            df["Education Level"] = df["Education Level"].str.replace("'", "’", regex=False)

        # Apply Ordinal Encodings
        for col, mapping in ORDINAL_MAPPINGS.items():
            if col in df.columns:
                df[f"{col}_ord"] = df[col].map(mapping).fillna(0).astype(int)

        # Apply Binary Encodings (Yes -> 1, No -> 0)
        for col in BINARY_COLS:
            if col in df.columns:
                df[f"{col}_bin"] = (df[col].astype(str).str.lower() == "yes").astype(int)

        if self.add_features:
            # 1. Promotion Stagnation Index: (Years at Company) / (Promotions + 1)
            # High values mean long tenure with few promotions -> stagnation frustration
            if "Years at Company" in df.columns and "Number of Promotions" in df.columns:
                df["promotion_stagnation_ratio"] = (
                    df["Years at Company"].clip(lower=0)
                    / (df["Number of Promotions"].clip(lower=0) + 1.0)
                )

            # 2. Compensation Ratio Relative to Peer Median:
            # Income / Median(Role, Job Level). Values < 1.0 indicate underpaid relative to internal peers.
            if "Monthly Income" in df.columns and "Job Role" in df.columns and "Job Level" in df.columns:
                keys = list(zip(df["Job Role"], df["Job Level"]))
                peer_medians = pd.Series(
                    [self.role_level_median_income_.get(k, self.global_median_income_) for k in keys],
                    index=df.index,
                )
                df["comp_ratio_to_peer_median"] = df["Monthly Income"] / (peer_medians + 1e-5)

            # 3. Burnout Risk Index:
            # Overtime (1/0) * 2 + (4 - Work-Life Balance) + (4 - Job Satisfaction)
            if "Overtime_bin" in df.columns and "Work-Life Balance_ord" in df.columns and "Job Satisfaction_ord" in df.columns:
                df["burnout_risk_score"] = (
                    df["Overtime_bin"] * 2.5
                    + (4 - df["Work-Life Balance_ord"]) * 1.5
                    + (4 - df["Job Satisfaction_ord"]) * 1.0
                )

            # 4. Early-Tenure Flight Risk:
            # Tenure <= 2 years combined with low recognition or poor onboarding experience
            if "Years at Company" in df.columns and "Employee Recognition_ord" in df.columns:
                is_early_tenure = (df["Years at Company"] <= 2).astype(float)
                low_recognition = (df["Employee Recognition_ord"] <= 2).astype(float)
                df["early_tenure_flight_risk"] = is_early_tenure * low_recognition

            # 5. Commute Strain Index:
            # Commute distance penalizes in-office employees, mitigated by Remote Work
            if "Distance from Home" in df.columns and "Remote Work_bin" in df.columns:
                df["commute_strain_score"] = df["Distance from Home"] * (1.0 - 0.7 * df["Remote Work_bin"])

        # One-Hot Encode Nominal Categoricals
        for col in NOMINAL_COLS:
            if col in df.columns:
                dummies = pd.get_dummies(df[col], prefix=col.lower().replace(" ", "_"), drop_first=True, dtype=int)
                df = pd.concat([df, dummies], axis=1)

        # Drop original raw categorical string columns and identifier
        cols_to_drop = [col for col in list(ORDINAL_MAPPINGS.keys()) + BINARY_COLS + NOMINAL_COLS if col in df.columns]
        if ID_COL in df.columns:
            cols_to_drop.append(ID_COL)
        if TARGET_COL in df.columns:
            cols_to_drop.append(TARGET_COL)

        df = df.drop(columns=cols_to_drop, errors="ignore")
        return df


def prepare_data(df: pd.DataFrame):
    """
    Separates target if present and returns clean features and labels.
    """
    df_copy = df.copy()
    y = None
    if TARGET_COL in df_copy.columns:
        # Attrition: 'Left' -> 1, 'Stayed' -> 0
        y = (df_copy[TARGET_COL].astype(str).str.lower() == "left").astype(int)
    
    employee_ids = df_copy[ID_COL] if ID_COL in df_copy.columns else None
    return df_copy, y, employee_ids
