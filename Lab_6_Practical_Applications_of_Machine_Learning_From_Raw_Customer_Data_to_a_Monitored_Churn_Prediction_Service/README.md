# Practical Applications of Machine Learning: Customer Churn Prediction

## Project Overview

This project demonstrates an end-to-end machine learning workflow for predicting customer churn at NorthStar Telecom.

The workflow covers data quality auditing, leakage prevention, preprocessing, model comparison, hyperparameter tuning, cost-sensitive threshold selection, model evaluation, explainability, fairness checks, API development, Docker deployment, batch scoring, and drift monitoring.

## Project Objectives

- Audit raw customer data and identify quality issues.
- Detect and prevent target leakage.
- Build a leakage-safe preprocessing pipeline.
- Compare multiple machine learning models.
- Tune a model using cross-validation.
- Select a decision threshold based on business costs.
- Evaluate model performance on an untouched hold-out test set.
- Explain model predictions using permutation importance.
- Check performance across customer subgroups.
- Deploy the model through a validated FastAPI service.
- Containerise the API using Docker.
- Score incoming customer batches and monitor feature drift.

## Technology Stack

- Python 3.12
- NumPy
- Pandas
- Scikit-learn
- Joblib
- FastAPI
- Pydantic
- Uvicorn
- Docker
- Linux / Ubuntu

## Project Structure

```text
.
├── data/
│   ├── raw/
│   ├── processed/
│   └── incoming/
├── src/
│   ├── generate_data.py
│   ├── audit.py
│   ├── features.py
│   ├── train_baseline.py
│   ├── compare_models.py
│   ├── tune.py
│   ├── train_final.py
│   └── monitor.py
├── serve/
│   ├── __init__.py
│   ├── app.py
│   └── requirements.txt
├── models/
│   ├── churn_model.joblib
│   └── metadata.json
├── reports/
│   ├── baseline.json
│   ├── model_comparison.csv
│   ├── tuning.json
│   ├── model_card.md
│   ├── permutation_importance.csv
│   └── drift_report.json
├── run/
├── evidence/
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Tasks Completed

### Task 1 — Data Quality Audit and Leakage Screening

- Generated historical customer data and an incoming batch.
- Identified duplicate records and missing values.
- Examined churn distribution and feature relationships.
- Detected suspicious target leakage in `retention_call_made`.
- Created a cleaned dataset.

### Task 2 — Leakage-Safe Preprocessing and Baselines

- Created a reusable preprocessing pipeline.
- Applied numeric imputation and scaling.
- Applied categorical imputation and one-hot encoding.
- Created a stratified train/test split.
- Compared dummy, logistic regression, and leakage demonstration baselines.
- Excluded the leaky feature from production modelling.

### Task 3 — Cross-Validated Model Comparison

Compared:
- Logistic Regression
- Balanced Logistic Regression
- Random Forest
- Histogram Gradient Boosting
- K-Nearest Neighbours

Used five-fold stratified cross-validation on training data.

### Task 4 — Hyperparameter Tuning and Threshold Selection

- Tuned Histogram Gradient Boosting using randomized search.
- Generated out-of-fold probabilities.
- Compared business costs at different decision thresholds.
- Selected a cost-sensitive decision threshold of `0.09`.

Business cost assumptions:
- False negative: 500
- Customer contact: 50

### Task 5 — Final Evaluation and Explainability

Final model: `HistGradientBoostingClassifier`

Hold-out test results:

| Metric | Result |
|---|---:|
| ROC AUC | 0.7944 |
| PR AUC | 0.5696 |
| Precision | 0.3411 |
| Recall | 0.9563 |
| Contact rate | 0.7219 |
| Decision threshold | 0.09 |

Business cost:
- At selected threshold: 66,750
- At threshold 0.50: 143,000

Also completed permutation feature importance, subgroup evaluation, model metadata, and model card documentation.

### Task 6 — FastAPI Model Serving

Implemented:
- `/health`
- `/model-info`
- `/predict`

Added request validation, batch prediction support, and invalid-input handling.

### Task 7 — Docker Containerisation

- Built `northstar/churn-api:1.0.0`.
- Configured a non-root application user.
- Added a Docker health check.
- Applied a memory limit.
- Verified local and container predictions were identical.

### Task 8 — Batch Scoring and Drift Monitoring

Scored the July incoming batch containing 2,000 records.

Major feature drift detected:

| Feature | PSI | Status |
|---|---:|---|
| monthly_charges | 0.4524 | Major |
| support_calls | 0.5344 | Major |

Prediction monitoring:
- Reference mean probability: 0.2566
- Batch mean probability: 0.4172
- Batch contact rate: 0.8865

Recommendation: `RETRAIN_RECOMMENDED`

The drift report and scored batch were saved for review.

## Running the API

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run locally:

```bash
uvicorn serve.app:app --host 0.0.0.0 --port 8000
```

For the Docker deployment, the service was exposed on host port `8001`.

Check health:

```bash
curl http://localhost:8001/health
```

Check model information:

```bash
curl http://localhost:8001/model-info
```

## Evidence and Reports

The `evidence/` directory contains task-by-task implementation and verification records.

The `reports/` directory contains baseline results, cross-validation comparisons, tuning results, model documentation, feature importance, and drift monitoring output.

## Important Notes and Limitations

- The project uses synthetic customer data.
- The hold-out test set was kept separate from training and model tuning.
- The feature `retention_call_made` was excluded because it represents leakage.
- The selected threshold prioritises recall but results in a high customer contact rate.
- Input drift does not by itself prove concept drift. Labelled outcomes are needed to verify changes in the relationship between customer features and churn.
- Real-world deployment requires validation using actual business data and ongoing monitoring.

## Project Status

Core Tasks 1–8 completed and validated.

Docker API health check passed, required artifacts were verified, and task evidence was saved.
