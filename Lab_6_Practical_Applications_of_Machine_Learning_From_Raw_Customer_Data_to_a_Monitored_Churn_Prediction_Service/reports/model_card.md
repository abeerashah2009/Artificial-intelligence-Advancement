# Model Card: northstar-churn v1.0.0

## Intended use
Monthly ranking of active NorthStar Telecom customers by churn risk so the retention
team can decide whom to contact. Not for pricing, credit or any decision about
individual eligibility for services.

## Model
- Algorithm: HistGradientBoostingClassifier, params {'l2_regularization': 0.1791236257104365, 'learning_rate': 0.05679563707774164, 'max_iter': 152, 'max_leaf_nodes': 9, 'min_samples_leaf': 69}
- Decision threshold: 0.09 (missed churner=500, contact=50)
- Features: tenure_months, monthly_charges, total_charges, support_calls, senior_citizen, num_products, last_login_days, contract, internet_service, payment_method
- Excluded: retention_call_made (post-outcome leakage), customer_id

## Evaluation (hold-out test set, n=1600)
- ROC AUC 0.7944, PR AUC 0.5696
- At threshold: precision 0.3411, recall 0.9563, contact rate 0.7219
- Business cost at threshold 66750 vs 143000 at 0.5
- Most important features (permutation): contract, monthly_charges, tenure_months

## Subgroup check (senior_citizen)
- senior_citizen=0: {'n': 1348, 'churn_rate': 0.254, 'recall': 0.953, 'contact_rate': 0.721}
- senior_citizen=1: {'n': 252, 'churn_rate': 0.278, 'recall': 0.971, 'contact_rate': 0.726}

## Limitations
- Trained on a synthetic extract; validate on real data before use.
- Assumes every offer costs the same and that contact does not harm loyalty.
- Performance will degrade under distribution drift; monitor PSI monthly.
