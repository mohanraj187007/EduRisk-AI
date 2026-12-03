# Model Performance Benchmark & Comparative Analysis

## Test Evaluation Parameters
- **Held-Out Test Sample Size:** 160 students
- **Ground Truth Positive Cases (At-Risk):** 47 (29.4%)
- **Cost Weights:** False Negative = 5.0x | False Positive = 1.0x

---

## 1. Comparative Metrics Table

| Metric | Dummy Baseline (Majority) | Non-ML Transparent Rule | Logistic Regression Pipeline |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 0.7063 | 0.7000 | 0.8688 |
| **Precision** | 0.0000 | 0.4941 | 0.8095 |
| **Recall (Sensitivity)** | 0.0000 | 0.8936 | 0.7234 |
| **F1-Score** | 0.0000 | 0.6364 | 0.7640 |
| **PR-AUC** | N/A | N/A | 0.837 |
| **ROC-AUC** | N/A | N/A | 0.9111 |
| **Brier Score (Loss)** | N/A | N/A | 0.1012 |
| **False Positives (FP)** | 0 | 43 | 8 |
| **False Negatives (FN)** | 47 | 5 | 13 |
| **Total Weighted Cost** | **235.0** | **68.0** | **73.0** |

---

## 2. Why Accuracy Alone Is Deceptive
In an imbalanced academic cohort where ~29% of students are at risk:
- The **Dummy Baseline** achieves **70.6% accuracy** simply by predicting that NO student needs help.
- However, its **Recall is 0.0%** and **FN is 47**, meaning it misses **100%** of struggling students.
- In academic support, missing a student (False Negative) has severe educational and retention ramifications, rendering raw accuracy useless as an operational metric.

---

## 3. Baseline vs. Machine Learning Trade-Off
- The **Non-ML Rule** achieves **89.4% recall** with **zero training cost** and **100% human explainability**, but suffers from **43 false positives** (Precision: 49.4%).
- The **Logistic Regression Pipeline** achieves **72.3% recall** while improving Precision to **81.0%** and reducing false alarms to **8**, reducing weighted operational cost to **73.0**.
- **Conclusion:** ML is justified **ONLY IF** the institution has the data infrastructure to support monitoring and requires the improved precision to avoid overwhelming tutoring center capacity. Otherwise, the rule baseline remains a robust, safe fallback.

---

## 4. Decision Threshold Sensitivity Scan (Logistic Regression)

| Threshold | Precision | Recall | F1-Score | FP | FN | Total Weighted Cost |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.20 | 0.5455 | 0.8936 | 0.6774 | 35 | 5 | 60.0 |
| 0.30 | 0.6308 | 0.8723 | 0.7321 | 24 | 6 | 54.0 |
| 0.40 | 0.7170 | 0.8085 | 0.7600 | 15 | 9 | 60.0 |
| 0.50 | 0.8095 | 0.7234 | 0.7640 | 8 | 13 | 73.0 |
| 0.60 | 0.8919 | 0.7021 | 0.7857 | 4 | 14 | 74.0 |
| 0.70 | 0.9310 | 0.5745 | 0.7105 | 2 | 20 | 102.0 |
| 0.80 | 0.9524 | 0.4255 | 0.5882 | 1 | 27 | 136.0 |
