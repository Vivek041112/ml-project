# Viva Cheat-Sheet: Telecom Churn and CLV

## 1. Why these algorithms?

| Algorithm | Task | Why it is included | Test result |
|---|---|---|---|
| Logistic Regression | Churn | Scaled linear baseline; coefficients are relatively easy to explain. | Default AUC 0.6999; balanced/tuned AUC 0.6997 |
| Decision Tree | Churn and CLV | Learns nonlinear split rules and needs no scaling; an unpruned tree can overfit. | Churn AUC 0.5514; CLV R² 0.9275 |
| Random Forest | Churn and CLV | Averages many trees to reduce variance; supplies impurity and permutation importance. | Tuned churn AUC 0.6942; tuned CLV R² 0.9625 |
| K-Nearest Neighbours | Churn and CLV | Distance-based comparison; scaling is important, and many one-hot features make distances less informative. | Churn AUC 0.5849; CLV R² 0.8826 |
| Gaussian Naive Bayes | Churn | Fast probabilistic baseline; assumes features are conditionally independent. | Recall 0.5273; AUC 0.6449 |
| Linear Regression | CLV | Simple, interpretable regression baseline; scaled in a pipeline. | R² 0.9390; RMSE $418.04; MAE $297.78 |

Classification pipelines put `StandardScaler` inside the pipeline for Logistic Regression, KNN, and Naive Bayes, so the scaler is fitted on training data only. Trees do not need scaling.

## 2. What the metrics mean

- **Accuracy:** fraction of all predictions that are correct. It can hide missed churners when about 75% of customers do not churn.
- **Precision:** among customers flagged as likely to churn, the fraction who actually churned. Higher precision means fewer unnecessary retention contacts.
- **Recall:** among actual churners, the fraction the model catches. The tuned Random Forest reaches **72.46%**, above the 62% target.
- **F1:** one score balancing precision and recall. Tuned Random Forest F1 is **48.18%**.
- **ROC-AUC:** how well the model ranks churners above non-churners across cutoffs. `0.5` is random ranking; best test AUC here is **0.6997** (balanced Logistic Regression).
- **R²:** fraction of test-set CLV variation explained by the regression model. Tuned Random Forest R² is **0.9625**.
- **RMSE / MAE:** typical CLV error sizes in currency units. RMSE penalizes large mistakes more; the tuned model gets **$327.78 RMSE** and **$250.31 MAE**.

## 3. Imbalance and threshold choice

Churn is **25.31% Yes vs. 74.69% No**, or about **2.95 non-churners per churner**. A model can appear accurate by mostly predicting No, so I:

1. Used a stratified 80/20 train/test split.
2. Used `class_weight="balanced"` for tuned churn models so missed churners carry more training weight.
3. Selected thresholds on a validation split taken only from the training data. I maximized F1 subject to Recall ≥ 0.62, then refit the selected classifier on the full training split. The test set was used once for final reporting, not for cutoff selection.
4. Selected the Random Forest global cutoff **0.43**. Test results: Accuracy **60.57%**, Precision **36.09%**, Recall **72.46%**, F1 **48.18%**, ROC-AUC **0.6942**. The recall target is met, but accuracy and AUC are not.

For fiber, validation selected a separate cutoff of **0.30**. On the test set, its recall was **92.86%**, but precision was only **24.53%**. That is a high-contact strategy, not an automatic production choice.

## 4. Fiber and legacy segment check

At the global Random Forest cutoff, legacy (`fiber_cross_sold = No`) had **79.79% recall and 0.6862 AUC**; fiber (`Yes`) had **50.00% recall and 0.6937 AUC**. Ranking performance is similar, but the same cutoff does not give similar recall. Fiber-specific calibration improves recall while producing more false positives, so both measures and the cost of outreach need monitoring.

## 5. Leakage and cleaning defense

- Audited the raw file before edits; removed **122 exact duplicate rows** before splitting.
- Parsed currency strings with a regex, normalized category casing/typos with explicit maps, and parsed mixed date formats.
- Replaced negative tenure values with **0 months**, the earliest plausible tenure, rather than turning a negative into a positive duration. Imputed skewed numeric fields with medians and categorical fields with modes.
- Dropped `customer_id` and the raw activation date from model inputs; one-hot encoded categorical predictors and confirmed the 47-feature matrix is numeric.
- For churn, removed both `churn` and `customer_lifetime_value` from predictors. For CLV, removed both `customer_lifetime_value` and `churn`. Thus neither target predicts the other.
- Used an untouched test set for final evaluation. Cross-validated grid search and threshold selection used training-only data.

## 6. Honest target-bar answer and production choice

The churn model **does not** meet Accuracy ≥ 82% or ROC-AUC ≥ 0.79; it **does** meet Recall ≥ 0.62. Available features may omit important behavior, contain noise, or have missing/corrupted values; the data alone cannot prove which explains the gap. The tuned CLV Random Forest meets both targets (R² ≥ 0.70 and RMSE ≤ $900).

I recommend the **balanced, tuned Random Forest for churn** because the business prioritizes finding churners and its recall meets the target. I recommend the **GridSearchCV-tuned Random Forest Regressor for CLV**. Use both as decision support for human-reviewed, CLV-prioritized retention—not as automatic eligibility decisions. Before deployment, check feature availability at scoring time, fiber-segment drift, and recall/false-positive differences by senior-citizen and gender groups.
