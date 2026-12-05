# Champion Model Selection & Leakage Governance Policy (Task 03)

## 1. Test Set Isolation Protocol
- The **20% held-out test set** (`n = 200`) produced by `split_train_test(test_size=0.20, random_state=42, stratify=y)` is strictly sealed during exploratory analysis, preprocessing, `GridSearchCV` hyperparameter tuning, and champion model selection.
- Every `Pipeline([("preprocessor", ...), ("classifier", ...)])` fits its imputers, `StandardScaler`, and `OneHotEncoder` **from scratch inside each fold** of the 5-fold `StratifiedKFold` cross-validation loop.

## 2. Asymmetric Error Cost Model
Consistent with EduRisk-AI's cost-sensitive decision framework:
- **False Negative Cost ($C_{\text{FN}} = 5.0$):** Failing to identify a high-risk applicant (`actual = 1, predicted = 0`) carries severe credit-default / unmet-support exposure.
- **False Positive Cost ($C_{\text{FP}} = 1.0$):** Flagging a low-risk applicant (`actual = 0, predicted = 1`) triggers a lightweight human underwriter/advisor review.

$$\text{Weighted Cost} = 5.0 \times \text{FN} + 1.0 \times \text{FP}$$

## 3. Champion Selection Rule (Cross-Validation Only)
1. Tune each classifier via 5-fold `StratifiedKFold` `GridSearchCV` optimizing `roc_auc`.
2. Generate leak-free **5-fold out-of-fold predictions** (`cross_val_predict`) on the 80% training partition (`n = 800`) for each tuned pipeline.
3. Compute out-of-fold `CV Weighted Cost`, `CV ROC-AUC`, and `CV F1-Score`.
4. **Select the Champion Model** as the tuned classifier with the **lowest 5-fold CV Weighted Cost** (breaking ties by highest **5-fold CV ROC-AUC**).
5. Only **after** the champion is locked, evaluate all baseline and tuned models once on the untouched 20% test partition for unbiased final reporting.
