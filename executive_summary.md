# Executive Summary: Telecom Churn and Customer Lifetime Value

**For:** Telecom leadership and Finance  
**Data:** 10,242 raw rows; 10,120 unique subscribers after removing 122 exact duplicates. Churn is 25.31%; observed CLV ranges from $50 to $10,139.

## What the data says

### Service experience and billing

Customers with unresolved complaints and shorter tenure are useful retention signals. Prioritize a prompt callback, clear complaint ownership, and an update until the issue is closed. For high-risk customers with high predicted CLV, offer a voluntary one-year contract option or a relevant support/security add-on; avoid automatic discounts. For high-risk, lower-CLV customers, start with low-cost self-service help for billing and complaint resolution. Do not spend on blanket discounts for low-risk, high-value customers.

### Network quality

Network downtime was a weaker churn signal than complaint and contract features in this dataset. Keep network-quality analysis separate: route repeated downtime reports to network operations for investigation, while care teams handle unresolved complaints and billing friction. This is an association in the available data, not proof that network issues never cause churn.

## Model results and segment check

The recommended churn model is a **balanced Random Forest**. Its global cutoff (`0.43`) was selected using training-only validation data, then performance was measured on the untouched test set: **Accuracy 60.57%, Precision 36.09%, Recall 72.46%, F1 48.18%, ROC-AUC 0.6942**. Recall meets the stretch target; accuracy and AUC do not. The balanced Logistic Regression has the highest test AUC (**0.6997**) and F1 (**0.4882**) among the tuned models, but lower recall (**68.95%**).

Performance differs by fiber segment at the global cutoff. Legacy customers (`fiber_cross_sold = No`) achieved **79.79% recall / 0.6862 AUC**; fiber customers (`Yes`) achieved **50.00% recall / 0.6937 AUC**. A fiber cutoff of **0.30**, selected on validation data, raised test recall to **92.86%**, but precision was only **24.53%**. Ranking quality is similar across segments, but the operating point is not: the higher fiber recall brings many more false alarms. Monitor both segments and review the cost of outreach before using different cutoffs.

The recommended CLV model is a **GridSearchCV-tuned Random Forest Regressor**: **R² 0.9625, RMSE $327.78, MAE $250.31** on the test set. It exceeds both regression targets (R² ≥ 0.70; RMSE ≤ $900).

## Retention priorities from the held-out test set

| Priority segment | Customers | Actual churn | Avg. predicted CLV | Recommended action |
|---|---:|---:|---:|---|
| High risk, high CLV | 242 | 31.4% | $2,877 | Care-team escalation and tailored plan/support offer |
| High risk, low CLV | 786 | 37.5% | $628 | Automated complaint follow-up and billing self-service |
| Low risk, high CLV | 770 | 13.2% | $3,521 | Protect service quality; no blanket discount |
| Low risk, low CLV | 226 | 17.3% | $1,079 | Standard lifecycle communications |

Predicted CLV is a customer-value proxy, not a forecast of savings or profit from a retention offer.

## Target-bar verdict and deployment risk

Classification **meets recall only** (target ≥ 62%); accuracy (target ≥ 82%) and ROC-AUC (target ≥ 0.79) fall short. The data does not establish whether the gap is caused by label noise, missing predictors, or other factors, so the model should be used to prioritize human review—not make automatic customer decisions. CLV meets both target bars. Before deployment, validate that billing, complaint, and downtime features are available at scoring time, and monitor drift and recall/precision separately for fiber and legacy customers. Audit outcomes by senior-citizen and gender groups before targeting offers.
