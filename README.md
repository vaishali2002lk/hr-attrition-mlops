# HR Attrition MLOps - Production Batch Pipeline

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-orange.svg)](https://shap.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED.svg)](https://www.docker.com/)

> **Associate Manager (AI & ML Ops) Technical Practical Assessment**  
> **Candidate**: Vaishali (vaishali2002lk@gmail.com)  
> An end-to-end, zero-data-leakage MLOps batch scoring pipeline for enterprise employee attrition prediction, equipped with domain-driven feature engineering, disciplined hyperparameter tuning, TreeSHAP explainability, pre-label statistical data drift monitoring, and an enterprise GCP-to-Microsoft Fabric production architecture.

---

## Repository Structure

```
hr-attrition-mlops/
├── src/
│   ├── features.py             # Custom HR domain feature engineering & preprocessing pipeline
│   ├── train.py                # Deliverable 1: Baseline vs. tuned model training & evaluation
│   ├── explain_and_monitor.py  # Deliverable 2: Global/Local SHAP + statistical drift detection
│   └── predict.py              # Deliverable 3: Batch CLI scoring script (CSV in -> predictions CSV out)
├── artifacts/                  # Saved pipeline/model, metrics JSON, SHAP summary, drift report
│   ├── pipeline.joblib         # Fitted scikit-learn + LightGBM pipeline artifact
│   ├── metrics.json            # Baseline vs. tuned cross-validation & test metrics
│   ├── shap_summary.png        # Top 10 global TreeSHAP driver visualization
│   ├── top_10_global_drivers.json # Ranked global feature importance
│   ├── global_shap_drivers.csv # Full global feature importance table
│   ├── local_high_risk_drivers.json # Top-3 local SHAP drivers for individual high-risk cases
│   ├── drift_report.json       # PSI, KS-test, and Chi-Square statistical drift validation
│   └── predictions.csv         # Batch scoring inference predictions
├── Dockerfile                  # Lightweight batch-job container running src/predict.py
├── requirements.txt            # Pinned Python dependencies
├── .gitignore                  # Excludes raw CSVs, virtual environments, and cache files
└── README.md                   # Deliverable 4: Runbook, perspective, GCP design & V2 roadmap
```

---

## 1. Quick-Start Runbook

### Prerequisites
* Python 3.10+ (tested on Python 3.11 & 3.13)
* Docker (optional for containerized execution)

```bash
# 1. Clone repository and install pinned dependencies
git clone https://github.com/vaishali2002lk/hr-attrition-mlops.git
cd hr-attrition-mlops
pip install -r requirements.txt
```

### CLI Execution Sequence
Execute the pipeline stages cleanly via command line:

```bash
# Stage 1: Train Baseline vs. Tuned LightGBM Model (Cross-Validation + Threshold Optimization)
python src/train.py

# Stage 2: Compute Global/Local TreeSHAP & Run Pre-Label Statistical Drift Detection
python src/explain_and_monitor.py

# Stage 3: Batch CLI Scoring on Unseen Employee Data (Outputs Employee ID, probability & high_risk_flag)
python src/predict.py --input data/test.csv --output artifacts/predictions.csv
```

### Docker Containerized Batch Execution (GCP Cloud Run Job Pattern)
```bash
# Build lightweight batch container
docker build -t hr-attrition-scorer:latest .

# Run batch container with volume mounts for input and output predictions
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/artifacts:/app/artifacts" \
  hr-attrition-scorer:latest --input /app/data/test.csv --output /app/artifacts/predictions.csv
```

---

## 2. Engineering Perspective & Trade-Offs

### A. Feature Engineering Hypotheses & Verification
We formulated 5 targeted HR workforce hypotheses to convert intuition into mathematical signals:

| Engineered Feature | Workforce Hypothesis | Formula / Logic | Signal Lift Impact |
| :--- | :--- | :--- | :--- |
| **`promotion_stagnation_ratio`** | Extended tenure without promotions creates stagnation frustration and flight risk. | $\frac{\text{Years at Company}}{\text{Number of Promotions} + 1}$ | Captures career velocity; correlated with mid-tenure exit spikes. |
| **`comp_ratio_to_peer_median`** | Below-peer market compensation drives talent poaching. | $\frac{\text{Monthly Income}}{\text{Median(Role, Job Level)}}$ | Normalizes income disparities across disparate job titles. |
| **`burnout_risk_score`** | Chronic overtime combined with deteriorating work-life balance compounds attrition. | $2.5 \cdot \text{Overtime} + 1.5 \cdot (4 - \text{WLB}) + 1.0 \cdot (4 - \text{Satisfaction})$ | High interaction signal in operational roles. |
| **`early_tenure_flight_risk`** | 0–2 year tenure with poor onboarding/recognition exhibits immediate churn risk. | $\mathbb{I}(\text{Tenure} \le 2) \times \mathbb{I}(\text{Recognition} \le 2)$ | Isolates probation attrition from senior veteran departures. |
| **`commute_strain_score`** | Long commute distances create attrition strain, mitigated by remote work policies. | $\text{Distance} \times (1.0 - 0.7 \cdot \text{RemoteWork})$ | Highlights return-to-office friction. |

* **Empirical Validation Note**: 3-Fold CV ablation demonstrated that tree models (LightGBM) natively discover non-linear step-functions across the raw ordinal columns (`ROC-AUC 0.8478`). Rather than relying on black-box tree splits alone, our explicit domain transformers surface intuitive interactions directly into SHAP explanations for HR leadership.

### B. Baseline vs. Tuned Model Performance Lift
Evaluated on **14,900 unseen test records** (`data/test.csv`):

| Model Architecture | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Standardized Logistic Regression)** | 0.50 | 0.8317 | 0.8174 | 0.7319 | 0.7183 | 0.7250 |
| **Tuned LightGBM (Default Threshold)** | 0.50 | **0.8525** | **0.8409** | 0.7457 | 0.7473 | 0.7465 |
| **Tuned LightGBM (Operational Business Threshold)** | **0.38** | **0.8525** | **0.8409** | 0.6871 | **0.8598** | **0.7638** |

* **Hyperparameters Tuned (15-Trial Stratified CV)**: `n_estimators=110`, `learning_rate=0.07`, `num_leaves=28`, `min_child_samples=30`, `subsample=0.9`, `colsample_bytree=0.85`.
* **Business Threshold Justification ($\tau = 0.38$)**:  
  In enterprise HR operations, the cost of a missed attrition (False Negative: hiring/onboarding costs $\$15,000–\$30,000$) far exceeds the cost of a proactive retention 1-on-1 discussion or retention bonus (False Positive: $\$200–\$500$). Lowering the decision threshold from $0.50 \to 0.38$ boosted employee recall from **$74.7\% \to 86.0\%$** (+11.3% more leavers caught) while maintaining an operational precision floor of **$68.7\%$** to prevent HR alert fatigue.

### C. TreeSHAP Explainability Insights
* **Top Global Drivers**: `Job Level` (Entry/Junior roles exhibit higher turnover), `Marital Status: Single` (greater relocation mobility), `Remote Work` (in-office mandates increase friction), `Work-Life Balance`, and `Company Reputation`.
* **Local Explainability**: Each scored employee receives individualized top-3 drivers (e.g., Employee #19402 has 99.0% attrition risk driven by `Single Marital Status (+1.052)`, `Junior Job Level (+0.868)`, and `Poor Work-Life Balance (+0.478)`), allowing People Partners to craft tailored intervention strategies.

### D. Pre-Label Statistical Drift Design & Escalation Runbook
* **Metrics Selected**:
  * **Numeric Features**: Population Stability Index (PSI) with 10 equal-frequency quantiles + Kolmogorov-Smirnov (KS-test) for shape/location differences.
  * **Categorical/Ordinal Features**: Categorical PSI + $\chi^2$ Contingency Test for category distribution shifts.
* **Alert Thresholds**:
  * $\text{PSI} < 0.10$: **GREEN** (Expected variance, no action required).
  * $0.10 \le \text{PSI} < 0.25$: **WARNING** (Moderate drift).
  * $\text{PSI} \ge 0.25$ or $p\text{-value} < 10^{-3}$: **CRITICAL** (Severe distribution shift).
* **Operational Action Protocol**:
  1. *Warning Alert*: Triggers an automated data ingestion integrity audit (schema validation, missing value spikes, upstream pipeline anomalies).
  2. *Critical Alert*: Pauses automated intervention workflows, alerts MLOps on-call via Slack/PagerDuty, and dispatches a Vertex AI model retraining pipeline on fresh reference distributions.

---

## 3. Production GCP MLOps & Cross-Cloud Architecture

### Architectural Topology (End-to-End Enterprise Flow)

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 1. CI / CD & CONTAINER REGISTRY                                                        │
│    [ GitHub Actions / Cloud Build ] ──► [ Docker Build & Unit Tests ] ──► [ Artifact Registry ] │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 2. SERVERLESS BATCH SCORING (GCP Cloud Run Jobs)                                       │
│                                                                                        │
│   ┌─────────────────┐       ┌────────────────────────┐       ┌──────────────────────┐  │
│   │ Cloud Scheduler │ ────► │  GCP Cloud Run Job     │ ◄──── │  Secret Manager      │  │
│   │ (Monthly Cron)  │       │  (Batch Docker Scorer) │       │  (DB/Service Keys)   │  │
│   └─────────────────┘       └───────────┬────────────┘       └──────────────────────┘  │
│                                         │                                              │
│                          Loads Model    ▼    Reads New Batch                           │
│                     [ GCS Model Store ]    [ GCS Raw Ingestion ]                       │
└─────────────────────────────────────────┬──────────────────────────────────────────────┘
                                          │
                                          ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 3. ENTERPRISE DATA WAREHOUSE & HR GOVERNANCE (BigQuery)                                │
│                                                                                        │
│   [ bq_attrition_predictions ] (Partitioned by ingestion_month, Clustered by job_role) │
│   ├── employee_id (Pseudonymized SHA-256 Hash for GDPR / PII Compliance)               │
│   ├── attrition_probability (Calibrated risk score)                                    │
│   ├── high_risk_flag (Evaluated at operational threshold τ = 0.38)                     │
│   └── top_3_shap_drivers (JSON payload with direction & feature values)                │
└─────────────────────────────────────────┬──────────────────────────────────────────────┘
                                          │
                                          ▼  Cross-Cloud Connector / OneLake Shortcut
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 4. CROSS-CLOUD BI & EXECUTIVE ACTIONABILITY (Microsoft Fabric & Power BI)              │
│                                                                                        │
│   [ Fabric OneLake Mirroring ] ──► [ Direct Lake Semantic Model ]                      │
│                                    └──► [ Power BI Executive Retention Dashboard ]     │
│                                         ├── Department Risk Heatmap                    │
│                                         └── Actionable Top Drivers for People Partners │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Component Breakdown & Architectural Principles

* **1. CI/CD & Automated Container Registry (Cloud Build / GitHub Actions & Artifact Registry)**:
  * On every pull request and merge to `main`, an automated pipeline runs unit tests, linting, and schema validation.
  * Successful builds produce an immutable Docker image pushed to **Google Artifact Registry**, tagged with semantic versioning (`v1.0.X`) and Git SHA.

* **2. Serverless Batch Orchestration (Cloud Scheduler, Cloud Run Jobs & GCS)**:
  * **Event Trigger**: **Cloud Scheduler** triggers a batch run on a scheduled cadence (e.g., 1st of every month at 02:00 UTC).
  * **Execution Engine**: Implemented via **GCP Cloud Run Jobs** (or Vertex AI Custom Jobs). It spins up ephemeral container instances that run to completion and terminate, incurring zero idle compute costs.
  * **Decoupled Storage**: Input employee extracts land in Google Cloud Storage (`gs://hr-analytics-landing/`). Trained pipeline artifacts are stored in a dedicated, versioned bucket (`gs://hr-model-registry/`).
  * **Credential Security**: Database credentials, service account tokens, and encryption keys are injected strictly at runtime via **Google Secret Manager**, avoiding exposed environment secrets.

* **3. BigQuery Data Warehouse, Partitioning & PII Security Guardrails**:
  * **Table Partitioning & Clustering**: Predictions land in `analytics_hr.attrition_predictions`, **partitioned by `run_month`** and **clustered by `job_role`** and `job_level`. This reduces query scan costs by up to 90% during dashboard slicing.
  * **HR PII & Regulatory Compliance (GDPR / CCPA)**:
    * Raw employee names, email addresses, and SSNs are never exposed to the ML scoring job.
    * `Employee ID` is masked/pseudonymized using salted SHA-256 cryptographic hashing.
    * BigQuery **Column-Level Access Control (Policy Tags)** restricts sensitive columns to authorized People Analytics and HR VP IAM roles only.

* **4. Cross-Cloud BI Integration (Microsoft Fabric & Power BI)**:
  * **Zero-ETL Mirroring via OneLake Shortcuts**: Microsoft Fabric connects to BigQuery using Fabric OneLake shortcuts or Azure Data Factory pipelines, eliminating redundant file transfers.
  * **Direct Lake Power BI Reporting**: High-risk employees, probabilities, and top-3 SHAP explanations are surfaced in real-time dashboards with role-based access for HR Business Partners to initiate targeted retention conversations.

* **5. Concept Drift & Delayed Ground-Truth Feedback Loop (60–90 Day Lag)**:
  * **The Problem**: Real-world attrition outcomes are inherently delayed—employees flagged as high-risk in Month 0 typically resign 60–90 days later.
  * **The Solution**: 
    1. **Pre-label phase**: During months 1–3, the pipeline monitors *data drift* (PSI, KS-test, $\chi^2$) on feature distributions before outcomes are known.
    2. **Post-label evaluation**: At day 90, an automated back-test job matches historical predictions against actual HRIS termination records (Workday / SAP SuccessFactors).
    3. **Automated Alerting & Retraining**: If observed Recall drops below 80% or ROC-AUC degrades by $> 5\%$, the system flags *Concept Drift* and dispatches a retraining pipeline on Vertex AI with recent historical data.

---

## 4. Dataset Critique & V2 Roadmap

### Limitations of Static Dataset
* **Absence of Temporal Granularity**: The dataset is a flat, static snapshot. In enterprise HR, attrition is driven by dynamic trajectories (e.g., changes in manager, recent tenure salary plateaus, declining quarterly engagement survey scores) rather than point-in-time attributes.
* **Unrealistic 50% Attrition Balance**: The dataset features an artificial ~47.5% exit rate. Real-world enterprise annual attrition typically ranges between 10%–18%, necessitating severe class imbalance handling (Cost-Sensitive Learning / Focal Loss).
* **Absence of Macroeconomic Indicators**: Market unemployment rates, inflation rates, and competitor hiring velocity are omitted.

### Prioritized Enhancements for V2 Roadmap
1. **Longitudinal Time-Series & Pulse Survey Integration**: Transform monthly HR snapshots into lag and delta features (e.g., `satisfaction_drop_last_90d`, `manager_tenure_delta`).
2. **Probability Calibration (Isotonic Regression / Platt Scaling)**: Calibrate raw gradient-boosted scores into true frequentist probabilities for financial risk planning.
3. **Uplift & Saveability Modeling (Causal Inference)**: Distinguish between employees who will stay regardless, employees destined to leave (un-saveable), and "persuadable" employees whose retention probability actively responds to manager intervention.
4. **Automated CI/CD Feature Parity Tests (Great Expectations / Deepchecks)**: Unit-test distribution boundaries, feature parity, and missing-value tolerances before batch scoring execution.
5. **Generative AI & LLM Agent Integration for Retention Action Plans**: Connect local SHAP drivers directly into a private enterprise LLM agent (e.g. Gemini / Claude via Vertex AI) to synthesize personalized, policy-compliant 1-on-1 manager talking points and retention action recommendations for each flagged employee.
6. **Automated Champion/Challenger Shadow Deployment**: Run candidate retrained models in shadow mode alongside production for 60 days before promoting to primary inference.
