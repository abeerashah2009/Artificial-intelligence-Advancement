# Drift analysis week 4

1. Although the generator's formula is unchanged, `loan_amount` is calculated as a random fraction of `income`. The campaign reduces income by multiplying it by 0.75, so the resulting loan amounts also shift downward. Evidently detects this distribution change even though the formula itself remains the same.

2. No. The increase in mean predicted default probability from 0.344 to 0.516 indicates a change in the input population and the model's predictions, not necessarily a loss of predictive accuracy. To measure real performance decay, we need actual repayment/default labels for campaign applicants after the relevant repayment period, then compare metrics such as ROC AUC, precision, recall, and calibration against the control population.

3. The model rejects applicants whose predicted default probability is at least 0.3. On the week-4 batch, 1,737 of 2,000 applicants meet this condition, giving a rejection share of 86.85%.
