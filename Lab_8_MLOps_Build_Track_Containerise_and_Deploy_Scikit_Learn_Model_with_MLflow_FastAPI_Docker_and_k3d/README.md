# Loan Default Prediction — End-to-End MLOps Pipeline

## Project Overview

This project implements an end-to-end machine learning operations (MLOps) pipeline for loan default prediction.

It covers data generation and versioning, experiment tracking, model registration, model conversion, API development, containerisation, Kubernetes deployment, monitoring, and production data drift detection.

The project uses a reproducible workflow with versioned datasets, tracked experiments, automated deployment checks, and production monitoring.

## Technology Stack

- **Programming:** Python 3.10
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Versioning:** DVC
- **Experiment Tracking:** MLflow
- **Model Storage:** Joblib
- **Model Conversion:** ONNX
- **API:** FastAPI, Pydantic
- **Testing:** Pytest
- **Containerisation:** Docker, Docker Compose
- **Monitoring:** Prometheus
- **Orchestration:** Kubernetes, k3d
- **Data Drift Detection:** Evidently

## Project Architecture

1. Generate loan application data.
2. Version datasets using DVC.
3. Train and evaluate multiple machine learning models.
4. Track experiments and metrics using MLflow.
5. Register the selected model and assign the champion alias.
6. Export the model and convert it to ONNX.
7. Develop a FastAPI prediction service.
8. Test API endpoints and input validation.
9. Build a non-root Docker image.
10. Deploy the API with Prometheus monitoring.
11. Deploy and manage the service using Kubernetes.
12. Detect production data drift using Evidently.

## Implementation and Results

### 1. Data Versioning with DVC

- Generated 5,000 loan application records.
- Versioned the raw dataset using DVC.
- Configured a local DVC remote.
- Verified data restoration using DVC.
- Generated two production batches containing 2,000 records each.
- Versioned and pushed production batches to the DVC remote.

### 2. Experiment Tracking with MLflow

Trained and evaluated three models:

| Model | ROC AUC |
|---|---:|
| Logistic Regression | 0.7428 |
| Random Forest | 0.7374 |
| XGBoost | 0.7334 |

Logistic Regression achieved the highest ROC AUC and was selected for registration.

### 3. Model Registry and ONNX

- Registered model: `loan-default-classifier`
- Model version: `1`
- Registry alias: `champion`
- Validation status: `approved`
- Exported model using Joblib.
- Converted the model to ONNX.
- Verified prediction parity between Scikit-learn and ONNX Runtime.
- Maximum probability difference: `1.51e-07`.
- ONNX Runtime inference was approximately 11.3 times faster in the recorded benchmark.

### 4. FastAPI Prediction Service

Implemented a REST API with:

- Health endpoint.
- Single and batch prediction support.
- Input validation using Pydantic.
- Default probability predictions.
- Approve/reject decisions.
- Prometheus prediction counters and latency metrics.

**Testing results:** 9 tests passed.

Live API checks confirmed health responses, predictions, and invalid input rejection.

### 5. Docker and Prometheus

- Created a pinned serving requirements file.
- Built Docker image `loan-api:1.0.0`.
- Configured the container to run as non-root user `appuser` (UID 10001).
- Added a Docker health check.
- Created a Docker Compose stack with Prometheus.
- Generated prediction traffic and verified Prometheus metrics.
- Recorded p95 inference latency of approximately 4.95 ms.
- Stopped the Compose stack after verification.

### 6. Kubernetes Deployment

Deployed the prediction service to a local k3d Kubernetes cluster.

Implemented:

- Namespace and ConfigMap.
- Deployment with multiple replicas.
- Kubernetes Service and Ingress.
- Readiness and liveness probes.
- Resource requests and limits.
- Non-root container execution.
- Configuration updates and rollout restarts.
- Rolling updates.
- Failed image deployment and rollback.
- Horizontal scaling to three replicas.

**Final deployment state:**
- Image: `loan-api:1.1.0`
- Replicas: `3/3`
- Health status: `ok`
- Decision threshold: `0.3`

### 7. Production Data Drift Detection

Used Evidently to compare production batches against the original training data.

**Control batch — Week 1**

- Records: 2,000
- Dataset drift: `false`
- Drifted columns: none
- Mean predicted default probability: `0.344`
- Action: No retraining needed.

**Campaign batch — Week 4**

- Records: 2,000
- Dataset drift: `true`
- Share of drifted columns: `0.714`
- Drifted columns:
  - age
  - credit_score
  - employment_years
  - income
  - loan_amount
- Mean predicted default probability: `0.516`
- Action: Retraining recommended; collect new population labels.

At the Kubernetes decision threshold of `0.3`, the model rejected:

**1,737 out of 2,000 applicants (86.85%).**

The analysis is documented in `reports/ANALYSIS.md`.

## Repository Structure

```text
Lab_8_.../
├── app/
│   ├── __init__.py
│   ├── main.py
│   └── model/
├── artifacts/
├── data/
│   ├── raw/
│   └── production/
├── evidence/
├── k8s/
│   └── loan-api.yaml
├── monitoring/
│   └── prometheus.yml
├── reports/
│   └── ANALYSIS.md
├── src/
│   ├── generate_data.py
│   ├── train.py
│   ├── register.py
│   ├── export_model.py
│   └── drift_check.py
├── tests/
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── requirements-serve.txt
├── sample.json
└── README.md
```

Generated model files, HTML reports, and production data are maintained locally or through the relevant data/artifact storage mechanisms and may be excluded from Git.

## Reproducibility and Verification

The project uses DVC for dataset versioning and MLflow for experiment tracking and model registration.

The final validation checklist confirmed:

- DVC cache and remote synchronization.
- MLflow tracking server availability.
- Model registry champion alias.
- Model and ONNX artifact availability.
- Successful API tests.
- Docker image and Compose configuration.
- Kubernetes deployment and API endpoints.
- Week 1 and Week 4 drift results.
- HTML drift report generation.
- Committed production drift analysis.

**Final validation: 21 checks passed, 0 failed.**

## Key Learning Outcomes

- Managing datasets and reproducible ML workflows.
- Tracking experiments and comparing model performance.
- Registering and promoting models.
- Exporting models to portable inference formats.
- Building and testing production APIs.
- Creating secure, non-root Docker containers.
- Monitoring services with Prometheus.
- Deploying and managing applications with Kubernetes.
- Detecting data drift and identifying when retraining should be investigated.

## Project Status

**Completed:** Tasks 1–7.

**Optional extension:** PyTorch challenger model experiment and model promotion comparison.
