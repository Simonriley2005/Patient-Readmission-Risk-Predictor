# Risk Classifier

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Model](#model)
- [Class Imbalance Handling](#class-imbalance-handling)
- [Evaluation](#evaluation)
- [Design Decisions](#design-decisions)
- [Known Limitations](#known-limitations)

---

## Overview

The CARE-AI risk classifier predicts whether a diabetic patient will be readmitted to hospital within 30 days of discharge. It is trained on the UCI Diabetes 130-US Hospitals dataset using XGBoost with cost-sensitive learning to handle severe class imbalance.

The output is a binary label (readmitted within 30 days: yes/no) and a continuous probability score that downstream components can threshold to tune precision/recall trade-offs.

---

## Dataset

**Source:** UCI Diabetes 130-US Hospitals dataset

| Stage | Rows |
|---|---|
| Raw | 101,766 |
| After cleaning | 99,343 |

**Class distribution after cleaning:**

| Class | Label | Count |
|---|---|---|
| Negative | No readmission within 30 days | 88,029 |
| Positive | Readmitted within 30 days | 11,314 |

The positive-to-negative ratio is approximately 1:7.8, making this a significantly imbalanced classification problem.

**Train/test split:** 80/20 stratified by class label

| Split | Negatives | Positives | Total |
|---|---|---|---|
| Training | 70,423 | 9,051 | 79,474 |
| Test | 17,606 | 2,263 | 19,869 |

---

## Preprocessing

### Columns Dropped

The following columns are excluded from training. All exclusions are permanent — they are dropped before any feature engineering.

| Column | Reason |
|---|---|
| `encounter_id` | Row identifier — no predictive signal |
| `patient_nbr` | Patient identifier — no predictive signal |
| `weight` | High missingness — would require imputation that introduces noise |
| `payer_code` | High missingness — would require imputation that introduces noise |
| `medical_specialty` | High missingness — would require imputation that introduces noise |
| `examide` | Near-zero variance — effectively constant across all rows |
| `citoglipton` | Near-zero variance — effectively constant across all rows |

Identifier columns (`encounter_id`, `patient_nbr`) are dropped because any correlation they encode is spurious — they carry no clinical meaning and would cause data leakage if retained. The three high-missingness columns were dropped rather than imputed because the missing rate is too high to produce reliable fill values. The two near-zero-variance columns provide no discriminative power and add noise to tree split decisions.

---

## Model

**Algorithm:** XGBoost `XGBClassifier`

| Hyperparameter | Value |
|---|---|
| `n_estimators` | 400 |
| `max_depth` | 6 |
| `learning_rate` | 0.05 |
| `scale_pos_weight` | 7.78 |

`scale_pos_weight` is derived from the training class counts:

```
scale_pos_weight = negatives / positives = 70,423 / 9,051 = 7.78
```

This instructs XGBoost to penalize misclassifying positive cases approximately 7.78 times more than negative cases, compensating for the imbalance without altering the training data itself.

---

## Class Imbalance Handling

`scale_pos_weight` was chosen over resampling techniques (SMOTE, random oversampling/undersampling) for three reasons:

1. **Preserves the full training distribution.** The model sees all 79,474 real training rows. No information is discarded (undersampling) and no synthetic rows are introduced (SMOTE).

2. **Avoids synthetic data artifacts.** SMOTE generates new positive samples by interpolating between existing ones in feature space. For mixed categorical/numeric clinical data this interpolation is ill-defined — it can create samples that are statistically plausible but clinically nonsensical. `scale_pos_weight` avoids this entirely.

3. **Computationally simpler.** The dataset does not need to be transformed before training. There is no resampling step to tune, no risk of contamination across the train/test boundary, and no additional hyperparameters to validate.

---

## Evaluation

All metrics are computed on the held-out test set (19,869 rows).

### Scores

| Metric | Value |
|---|---|
| ROC-AUC | 0.6673 |
| Precision (positive class) | 0.1898 |
| Recall (positive class) | 0.5068 |
| F1 (positive class) | 0.2762 |

### Confusion Matrix

|  | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | TN = 12,711 | FP = 4,895 |
| **Actual Positive** | FN = 1,116 | TP = 1,147 |

**Reading the confusion matrix:**

- The model correctly identifies 1,147 of the 2,263 true readmissions (recall 0.51).
- It raises 4,895 false alarms — patients flagged as high-risk who were not readmitted within 30 days.
- 1,116 actual readmissions are missed entirely.

The recall/precision trade-off here is intentional. In a clinical screening context, missing a true readmission (false negative) carries a higher cost than a false alarm (false positive). The model is calibrated to favor recall over precision. If the downstream use case has a lower tolerance for false positives, the classification threshold can be raised above 0.5.

---

## Design Decisions

### Why XGBoost over alternatives

**vs. Logistic regression:** XGBoost consistently outperforms logistic regression on tabular clinical data with mixed categorical and numeric features. Logistic regression assumes linear decision boundaries and requires manual feature engineering (interactions, polynomial terms) to capture the non-linear relationships present in this dataset.

**vs. Neural networks:** This dataset has ~80,000 training rows after cleaning — a moderate size where neural networks do not have a meaningful data advantage over tree ensembles. Neural networks also offer no explainability benefit here: SHAP values for neural networks require KernelExplainer, which is a model-agnostic approximation and is orders of magnitude slower than TreeExplainer on XGBoost. The added complexity and training cost of a neural network is not justified.

**vs. Other tree ensembles (Random Forest, LightGBM):** XGBoost was selected because SHAP's `TreeExplainer` works natively with its tree ensemble format. `TreeExplainer` computes exact Shapley values in O(TLD) time per sample (T = number of trees, L = max leaves, D = max depth) without approximation. This is essential for the SHAP-based explanation layer in CARE-AI.

---

## Known Limitations

**Modest discriminative performance.** ROC-AUC of 0.6673 is the realistic ceiling for this task. The UCI Diabetes 130-US Hospitals dataset is widely cited in the literature as difficult to predict beyond approximately 0.70 AUC. The features it contains — demographic data, diagnosis codes, prior visit counts, medication records — capture some readmission signal but omit many of the strongest predictors (post-discharge care access, social determinants of health, discharge disposition quality). Users should not interpret 0.67 AUC as a failure of the model architecture; it reflects the informational limits of the dataset.

**Low positive-class precision.** Precision of 0.19 means that approximately 4 out of every 5 patients flagged as high-risk will not actually be readmitted within 30 days. This false positive rate is a direct consequence of prioritizing recall and of the class imbalance. Any clinical workflow that acts on model flags must account for this — interventions need to be low-cost or the false alarm rate needs to be reduced by raising the classification threshold.

**No cross-validation tuning.** Hyperparameters (`n_estimators`, `max_depth`, `learning_rate`) were not selected via k-fold cross-validation due to compute constraints. The values used are reasonable defaults for this dataset size and task, but a systematic grid or Bayesian search over a held-out validation fold could improve performance. The reported metrics are therefore an honest reflection of a single training run, not an optimized upper bound.

**Static training data.** The model is trained on discharge records from 130 US hospitals collected between 1999 and 2008. It has not been validated on more recent patient populations or hospital systems outside that cohort. Distributional shift — changes in treatment protocols, medication availability, or patient demographics since 2008 — may degrade performance in deployment.
