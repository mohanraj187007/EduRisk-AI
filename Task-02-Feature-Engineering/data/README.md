# Task 02 Dataset Provenance & Documentation

## 1. Selected Dataset
- **Dataset:** Statlog (German Credit Data)
- **Public Source:** OpenML Dataset ID `31` (`credit-g`) / UCI Machine Learning Repository (compiled by Prof. Dr. Hans Hofmann, Universität Hamburg)
- **Observations:** 1,000 credit applications
- **Feature Mix:** 20 raw input attributes (**7 numerical**, **13 categorical**) + binary target (`default_risk`: `1` = bad credit / high risk, `0` = good credit / low risk)
- **Class Balance:** 700 Low-Risk (`0`, 70.0%) vs. 300 High-Risk (`1`, 30.0%)

## 2. Why This Dataset Fits Task 02
The Task 01 synthetic student dataset contained only 5 numerical features. Task 02 requires a complex tabular dataset combining heterogeneous numerical scales (e.g., `credit_amount` in thousands vs. `existing_credits` in single digits) and multi-category qualitative attributes (`checking_status`, `credit_history`, `purpose`, `savings_status`, `employment`, `housing`, `job`, etc.) to demonstrate real-world `ColumnTransformer` preprocessing, missing-value imputation, `StandardScaler` normalization, and unknown-safe `OneHotEncoder` encoding.

## 3. Controlled Missingness & Offline Resilience
- **Simulated Realistic Missingness:** The canonical UCI `credit-g` table contains zero missing values. To rigorously exercise and validate numerical median imputation and categorical mode imputation without altering ground-truth labels, `src/data_loader.py` applies a reproducible 4.0% Missing Completely At Random (MCAR) mask (seed `42`) across selected non-target columns.
- **Caching & Offline Fallback:** Upon first fetch from OpenML, the dataset is cached locally to `data/credit_default_raw.csv` alongside `data/dataset_provenance.json`. If OpenML is unreachable in an offline environment, `data_loader.py` logs the fallback explicitly in `dataset_provenance.json` (`source_mode: "offline_synthetic_fallback"`).

## 4. Leakage Prevention Mandate
1. **80/20 Stratified Split First:** `train_test_split(..., test_size=0.20, stratify=y)` executes *before* fitting any imputer, scaler, encoder, correlation matrix, or feature importance estimator.
2. **Training-Only Correlation & Importance:** Correlation matrices, heatmaps, Random Forest importances, and Mutual Information scores are computed exclusively on the 80% training partition.
3. **Row-Wise Domain Feature Engineering:** Derived features (`credit_per_month`, `amount_to_age_ratio`, `installment_to_credits`, `missing_indicator_count`, `age_bracket`) depend solely on values within each individual row and fixed domain thresholds—never on cross-row statistics.
