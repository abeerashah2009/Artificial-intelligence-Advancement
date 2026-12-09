# Customer Churn Prediction Toolkit

A Python machine learning project that builds an end-to-end customer churn prediction workflow. It covers data generation, cleaning, exploratory data analysis, feature engineering, model training, hyperparameter tuning, threshold optimization, batch inference, and a REST API.

## Project Overview

The toolkit uses a synthetic customer dataset to predict whether a customer is likely to churn.

Key components:

- NumPy numerical operations and vectorization
- Pandas data analysis and cleaning
- Matplotlib visualizations
- Scikit-learn preprocessing pipelines and classification models
- Cross-validation and hyperparameter search
- Out-of-fold threshold selection
- Model persistence with Joblib
- Batch prediction CLI
- FastAPI prediction service
- NumPy-based logistic regression using gradient descent

## Environment

- Python 3.12
- NumPy 1.26.4
- Pandas 2.2.2
- Scikit-learn 1.5.1
- Matplotlib 3.8.4
- FastAPI 0.110.3
- Uvicorn 0.29.0
- Pytest 8.2.2

## Setup

Create and activate the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.lock
pip install -e .
```

## Project Workflow

### 1. Dataset Generation

Generate a synthetic customer dataset containing missing values, duplicate records, inconsistent categories, and outliers.

### 2. Data Analysis and Cleaning

Use Pandas to inspect the dataset, identify data quality issues, normalize categories, handle duplicates, and prepare the processed dataset.

### 3. Exploratory Data Analysis

Generate charts to examine churn patterns, contract categories, customer tenure, monthly charges, and feature correlations.

### 4. Feature Engineering and Model Training

Build preprocessing pipelines for numerical and categorical features. Compare Logistic Regression and Random Forest using stratified cross-validation.

### 5. Hyperparameter Search and Threshold Tuning

Use grid search and out-of-fold training predictions to select a decision threshold targeting a recall of at least 0.75. Keep the test set separate for final evaluation.

### 6. Model Persistence

Save the trained pipeline and metadata with Joblib and JSON.

### 7. Batch Inference

Run predictions on new customer records:

```bash
python -m mlkit.predict --input data/new_customers.csv --output reports/predictions.csv
```

### 8. REST API

Start the local FastAPI service:

```bash
uvicorn mlkit.api:app --host 127.0.0.1 --port 8000
```

Health endpoint:

```text
http://127.0.0.1:8000/health
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

The API provides request validation and churn predictions through the `/predict` endpoint.

## Model Results

The selected model was Logistic Regression with `C=1.0`.

| Metric | Default threshold | Tuned threshold |
|---|---:|---:|
| Threshold | 0.5000 | 0.3769 |
| Accuracy | 0.7620 | 0.7550 |
| Precision | 0.6997 | 0.6399 |
| Recall | 0.6158 | 0.7602 |
| F1-score | 0.6551 | 0.6949 |
| ROC AUC | 0.8203 | 0.8203 |

The tuned threshold improves recall while maintaining the same test ROC AUC.

## NumPy Gradient Descent Comparison

A logistic regression classifier was also implemented using NumPy and full-batch gradient descent.

- NumPy GD test ROC AUC: 0.8207
- Scikit-learn test ROC AUC: 0.8203
- Training loss decreased from 0.526090 to 0.491524.

## Testing and Validation

Run the test suite:

```bash
python -m pytest -q
```

Run the project validation script:

```bash
./validate.sh
```

Final validation result:

- 25 validation checks passed
- 0 validation checks failed
- 17 automated tests passed

## Evidence and Reports

The `evidence/` directory contains task-by-task command outputs, verification results, API checks, model evaluation results, and the final validation report.

Other project outputs include:

- `data/raw/` — generated customer dataset
- `data/processed/` — cleaned customer dataset
- `models/` — saved model and metadata
- `reports/` — metrics and prediction results
- `reports/figures/` — generated charts

## Scope

This project demonstrates a reproducible machine learning workflow and a locally hosted prediction API. It uses synthetic data and is intended for learning and demonstration, not as a production customer decision system.
