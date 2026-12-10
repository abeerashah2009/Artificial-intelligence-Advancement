# Advanced Machine Learning: Fraud Detection and Monitoring

## 1. Project Overview

This project implements an end-to-end machine learning workflow for imbalanced fraud detection.

It covers reproducible data generation, experiment tracking, baseline modelling, imbalanced learning, cost-sensitive thresholds, ensemble methods, Bayesian optimisation, model explainability, probability calibration, containerised model serving, and drift monitoring.

## 2. Technology Stack

- Python 3.12
- NumPy and Pandas
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Optuna
- MLflow
- SHAP
- FastAPI
- Docker
- SQLite

## 3. Project Structure

```text
.
├── data/
├── evidence/
├── models/
├── reports/
├── serving/
├── src/
├── requirements.txt
├── env.sh
├── start_mlflow.sh
└── README.md
```

## 4. Tasks Completed

### Task 1: Reproducible Data and MLflow

- Generated 30,000 synthetic transaction records.
- Used a fixed random seed for reproducibility.
- Created stratified training and test datasets.
- Recorded dataset statistics and missing values.
- Configured MLflow experiment tracking.

Dataset:
- Total rows: 30,000
- Training rows: 24,000
- Test rows: 6,000
- Fraud rate: approximately 3.08%

### Task 2: Baseline Models

- Implemented a majority-class DummyClassifier.
- Trained a Logistic Regression baseline.
- Compared accuracy, ROC-AUC, PR-AUC, precision, and recall.
- Demonstrated why accuracy alone is misleading for imbalanced classification.

### Task 3: Imbalanced Learning and Cost-Sensitive Thresholds

- Compared plain Logistic Regression, class weighting, and SMOTE.
- Used five-fold stratified cross-validation.
- Demonstrated data leakage with an intentionally incorrect SMOTE workflow.
- Implemented a business cost function.
- Optimised the decision threshold using out-of-fold predictions.

### Task 4: Ensemble Methods

Compared:
- Logistic Regression
- Random Forest
- Histogram Gradient Boosting
- XGBoost
- Stacking Classifier

Used three-fold stratified cross-validation and held-out test evaluation.

### Task 5: Bayesian Optimisation and Model Registry

- Used Optuna with a TPE sampler.
- Configured MedianPruner.
- Completed 30 optimisation trials.
- Registered the selected model in MLflow.
- Assigned the champion alias.

Best CV PR-AUC: 0.1700

Test PR-AUC: 0.2316

### Task 6: Explainability and Probability Calibration

- Calculated permutation feature importance.
- Used TreeSHAP contributions.
- Verified SHAP additivity.
- Generated a local transaction explanation.
- Applied isotonic probability calibration.
- Compared Brier scores before and after calibration.

Raw Brier score: 0.063075

Calibrated Brier score: 0.026639

### Task 7: Containerised Model Serving

- Exported the registered champion model.
- Developed a FastAPI prediction service.
- Added health and metadata endpoints.
- Implemented input validation.
- Built a Docker image.
- Tested prediction responses and invalid inputs.
- Compared local model predictions with API predictions.

Docker image: `fraud-api:1.0`

API address: `http://127.0.0.1:8000`

Endpoints:
- `GET /health`
- `GET /metadata`
- `POST /predict`

### Task 8: Drift Monitoring and Retrain Decision

- Implemented numerical and categorical Population Stability Index (PSI).
- Added Kolmogorov-Smirnov tests for numerical features.
- Scored monitoring batches through the live API.
- Compared batch performance with reference performance.
- Logged monitoring results in MLflow.
- Generated JSON monitoring reports.

Control batch:
- Rows: 5,000
- Maximum PSI: 0.003
- Decision: OK

Drift batch:
- Rows: 5,000
- Fraud rate: 4.48%
- Amount PSI: 0.390
- Transaction count PSI: 0.267
- Channel PSI: 0.344
- Decision: RETRAIN

The retrain decision is a monitoring recommendation. Automatic retraining and model promotion are not implemented.

## 5. Champion Model Results

| Metric | Result |
|---|---:|
| Test PR-AUC | 0.2316 |
| Test ROC-AUC | 0.8425 |
| Precision | 0.087 |
| Recall | 0.778 |
| Decision threshold | 0.23 |

## 6. Running the Project

Activate the Python environment:

```bash
source env.sh
```

Start MLflow:

```bash
./start_mlflow.sh
```

MLflow interface:

`http://127.0.0.1:5000`

Check the prediction API:

```bash
curl http://127.0.0.1:8000/health
```

Check model metadata:

```bash
curl http://127.0.0.1:8000/metadata
```

Example prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 235.33,
    "hour": 3,
    "account_age_days": 87,
    "txn_count_24h": 5,
    "distance_from_home_km": 6.41,
    "avg_amount_30d": 67.39,
    "merchant_category": "online_gaming",
    "channel": "web"
  }'
```

## 7. Evidence and Reports

Task evidence is stored in the `evidence/` directory:

- `task1-reproducible-data-mlflow.txt`
- `task2-baseline-models.txt`
- `task3-imbalance-leakage-thresholds.txt`
- `task4-ensemble-methods.txt`
- `task5-optuna-model-registry.txt`
- `task6-explainability-calibration.txt`
- `task7-containerised-model-serving.txt`
- `task8-drift-monitoring.txt`

Machine-readable monitoring and analysis reports are stored in `reports/`.

## 8. Conclusion

This project demonstrates an end-to-end fraud detection workflow, from reproducible synthetic data generation and model development to explainability, API deployment, and production-style drift monitoring.

The implementation emphasises reproducibility, leakage prevention, minority-class evaluation, business cost, model transparency, and monitoring-based retraining decisions.
