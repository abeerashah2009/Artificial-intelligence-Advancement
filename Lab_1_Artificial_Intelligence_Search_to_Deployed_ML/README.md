# Artificial Intelligence: Search to Deployed Machine Learning

## Project Overview

This lab demonstrates an end-to-end artificial intelligence and machine learning workflow, from classical search algorithms and synthetic data preparation to model training, evaluation, responsible AI review, and containerised API deployment.

The project uses Python, pandas, scikit-learn, FastAPI and Docker.

## Environment

- Operating System: Ubuntu 24.04.5 LTS
- Python: 3.12
- Docker: 29.10.1
- Docker Compose: 5.8.1
- scikit-learn: 1.3.2
- FastAPI: 0.110.0

## Project Structure

```text
Lab_1_Artificial_Intelligence_Search_to_Deployed_ML/
├── data/
├── evidence/
├── models/
├── reports/
├── service/
│   ├── models/
│   ├── app.py
│   ├── features.py
│   ├── Dockerfile
│   └── requirements.txt
├── src/
├── .venv/
├── requirements.txt
└── README.md
```

## Task 1: Search Algorithms

Implemented and compared:
- Breadth-First Search (BFS)
- Uniform-Cost Search (UCS)
- A* Search using Manhattan distance

Results:

| Algorithm | Path Cost | Nodes Expanded |
|---|---:|---:|
| BFS | 30 | 176 |
| UCS | 30 | 176 |
| A* | 30 | 31 |

All algorithms found an equal-cost path. A* expanded substantially fewer nodes.

Output: `reports/search_results.json`

## Task 2: Data Generation and Audit

Generated synthetic datasets for:
- Loan default prediction
- Customer support ticket classification
- Customer segmentation

Loan dataset audit:
- Raw records: 5,040
- Duplicate records: 40
- Clean records: 5,000
- Overall default rate: 39.8%

Missing values were identified in income, credit score and employment duration.

Output: `data/loans_clean.csv`

## Task 3: Baseline Supervised Learning

Compared a majority-class DummyClassifier with Logistic Regression using the same train/test split.

| Metric | Dummy | Logistic Regression |
|---|---:|---:|
| Accuracy | 0.602 | 0.689 |
| ROC AUC | 0.500 | 0.7415 |
| Recall | 0.000 | 0.5327 |
| F1 | 0.000 | 0.5769 |

Logistic Regression outperformed the baseline.

Model: `models/baseline_logreg.joblib`

## Task 4: Feature Engineering and Model Tuning

Implemented additional financial features:
- Debt-to-income ratio
- Loan-to-income ratio

Conducted a decision-tree overfitting experiment. Maximum validation AUC was achieved at depth 4.

Grid search selected Logistic Regression with C=0.1.

| Metric | Result |
|---|---:|
| Cross-validation ROC AUC | 0.7800 |
| Test ROC AUC | 0.7614 |
| Selected threshold | 0.13 |
| Cost at threshold 0.50 | 976 |
| Cost at selected threshold | 557 |

The tuned threshold reduced the measured business cost on the test set.

Model: `models/loan_model.joblib`

## Task 5: Text Classification

Built a TF-IDF ticket classifier using:
- Multinomial Naive Bayes
- Logistic Regression

Logistic Regression achieved the best cross-validation macro-F1.

| Metric | Result |
|---|---:|
| Naive Bayes CV macro-F1 | 0.9187 |
| Logistic Regression CV macro-F1 | 0.9320 |
| Test accuracy | 0.9225 |
| Test macro-F1 | 0.9226 |

The classifier handles four categories:
- Account
- Billing
- Shipping
- Technical

Misclassified tickets were reviewed to identify ambiguity and overlapping topics.

Model: `models/ticket_clf.joblib`

## Task 6: Customer Segmentation

Applied StandardScaler and K-Means clustering for k values from 2 to 8.

The selected configuration was k=4.

| Metric | Result |
|---|---:|
| Best silhouette score | 0.6681 |
| Adjusted Rand Index | 0.9933 |
| PCA variance explained | 94.3% |

Identified customer personas:
- Occasional big spenders
- Bargain hunters
- Loyal families
- New browsers

An unscaled comparison demonstrated why feature scaling matters for distance-based clustering.

Output: `data/customers_segmented.csv`

## Task 7: Responsible AI and Fairness

Compared a model using gender with a candidate model excluding gender.

| Metric | Original | Gender-excluded |
|---|---:|---:|
| ROC AUC | 0.7614 | 0.7597 |
| Business cost | 557 | 552 |
| Disparate impact | 0.596 | 0.918 |
| Equal opportunity TPR gap | 0.019 | 0.054 |

Removing gender improved approval-rate parity on this synthetic test dataset, while the equal opportunity gap increased.

Additional work included:
- Group-level approval, TPR and FPR analysis
- Permutation feature importance
- Proxy-variable discussion
- Model card and limitations

The candidate model is intended to support human review, not automated rejection. Further testing on representative real-world data is necessary.

Model: `models/loan_model_fair.joblib`

Model card: `reports/model_card.md`

## Task 8: Containerised REST API

Packaged the approved candidate model behind a FastAPI service.

Features:
- `/health` health endpoint
- `/predict` single-applicant prediction
- `/predict/batch` batch prediction
- Pydantic input validation
- Batch size limit of 100
- Model version and scikit-learn version checks
- Docker health check
- Non-root container user

The service includes `features.py` because the serialized model references its feature transformation function.

Docker image:

`loan-risk-api:1.0.0`

Container:

`loan-api`

Port:

`8000`

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model health |
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch predictions |

Example health request:

```bash
curl http://localhost:8000/health
```

Example single prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @service/sample_low.json
```

### Deployment Verification

- Docker image built successfully.
- Container health status: healthy.
- Container runs as UID 10001.
- Health endpoint returned HTTP 200.
- Single prediction returned an approval decision for the low-risk test sample.
- High-risk sample returned a referral decision.
- Batch prediction succeeded.
- Invalid input returned HTTP 422.
- Port conflict was reproduced and documented.

## Final Validation

The final validation script checks 13 conditions across all eight tasks.

Result:

**Passed: 13 / 13**

**ALL CHECKS PASSED**

Validation evidence: `evidence/final-validation.txt`

Run validation with:

```bash
chmod +x validate.sh
./validate.sh
```

## Evidence

The `evidence/` directory contains task-level command outputs, verification results, model evaluation records, API tests, Docker deployment checks and final validation.

## Important Limitations

- Datasets are synthetic and do not represent real applicants or customers.
- Evaluation metrics depend on the generated data and selected test split.
- Fairness results do not establish fairness in real-world lending.
- The API is a demonstration deployment, not a production lending system.
- Human oversight and ongoing monitoring are required before real-world use.

## Technologies

Python | NumPy | pandas | scikit-learn | TF-IDF | K-Means | FastAPI | Pydantic | Docker | Linux

## Conclusion

This project demonstrates a complete AI and machine learning workflow, including search, data preparation, supervised learning, model tuning, NLP classification, clustering, responsible AI evaluation and containerised model serving.

All 13 final validation checks passed.
