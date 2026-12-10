# Machine Learning: Mathematics and Python Implementation

## Overview

This project implements classical machine learning methods from their mathematical foundations and validates the implementations against NumPy, SciPy and scikit-learn.

The practical scenario uses synthetic housing-price and customer-churn datasets, along with the scikit-learn digits dataset for PCA.

## Environment

- Ubuntu 24.04.5 LTS
- Python 3.12.3
- NumPy 1.26.4
- SciPy 1.13.1
- Pandas 2.2.2
- scikit-learn 1.5.1
- Matplotlib 3.8.4
- Joblib 1.4.2
- Pytest 8.2.2

## Project Structure

```text
.
├── data/
├── evidence/
├── mlmath/
├── models/
├── outputs/
├── scripts/
├── tests/
├── requirements.txt
└── README.md
```

## Tasks Implemented

### Task 1 — Data Generation and Diagnostics
- Generated synthetic housing and customer-churn datasets.
- Implemented median imputation.
- Implemented a Standardizer using population standard deviation.
- Examined matrix rank, condition numbers and positive definiteness.

### Task 2 — Ordinary Least Squares
- Implemented the normal equation using `numpy.linalg.solve`.
- Implemented SVD least-squares using `numpy.linalg.lstsq`.
- Evaluated MSE, RMSE and R².
- Examined collinearity and minimum-norm solutions.

### Task 3 — Gradient Descent
- Implemented MSE loss and analytical gradients.
- Verified gradients using numerical differentiation.
- Examined Hessian eigenvalues and learning-rate stability.
- Compared gradient descent with the OLS solution.

### Task 4 — Logistic Regression
- Implemented a numerically stable sigmoid and clipped log loss.
- Implemented logistic-regression loss and gradients.
- Added L2 regularisation without penalising the intercept.
- Compared results with scikit-learn.

### Task 5 — Classification Metrics
- Implemented confusion matrix, accuracy, precision, recall and F1.
- Implemented ROC curve and trapezoidal and rank-based AUC.
- Evaluated a retention threshold targeting recall of at least 0.80.
- Demonstrated the accuracy paradox.

### Task 6 — Bias-Variance and Ridge Regression
- Implemented polynomial features and ridge regression.
- Implemented k-fold cross-validation.
- Compared polynomial degrees and regularisation strengths.
- Examined coefficient shrinkage and model selection.

### Task 7 — Principal Component Analysis
- Implemented PCA using SVD.
- Compared against covariance eigendecomposition and scikit-learn.
- Evaluated explained variance and component selection.
- Verified orthonormality and reconstruction error.

### Task 8 — Production Pipeline and Newton's Method
- Built a scikit-learn preprocessing and logistic-regression pipeline.
- Used GridSearchCV for hyperparameter selection.
- Persisted the trained model with Joblib.
- Created a command-line prediction utility.
- Validated missing and invalid input handling.
- Implemented Newton's method (IRLS) for logistic regression.
- Compared Newton's method with gradient descent and scikit-learn.

## Setup

Create and activate the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Tests

```bash
python -m pytest -q tests
```

## Run Final Validation

```bash
python scripts/validate.py
```

The validation script checks package versions, task outputs, model artifacts, plots and the complete test suite.

## Run the Prediction CLI

Score new customers using the persisted model:

```bash
python scripts/predict_churn.py \
  --input data/new_customers.csv \
  --output outputs/scored.csv
```

Use a custom probability threshold:

```bash
python scripts/predict_churn.py \
  --input data/new_customers.csv \
  --output outputs/scored_r80.csv \
  --threshold 0.4118
```

## Newton Method Extension

Run the Newton-method comparison:

```bash
python scripts/task8_newton.py
```

The implementation reports gradient norms during optimisation and compares the resulting coefficients with gradient descent and scikit-learn.

## Outputs and Evidence

- `outputs/` contains JSON metrics, CSV predictions and generated plots.
- `models/` contains the persisted churn model.
- `evidence/` contains environment details and task-by-task implementation and verification records.

## Validation Status

- Tasks 1–8 implemented.
- Newton-method comparison passed.
- Final validation: 10/10 checks passed.
- Unit tests: 15 passed.
