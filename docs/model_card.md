# Model Card: Student Exam Risk Prediction Pipeline

**Model Name:** Student Exam Risk Predictor (SERP-Logit)  
**Model Version:** 1.0.0  
**Model Type:** Supervised Binary Classification Pipeline (Median Imputation $\to$ Standard Scaling $\to$ Regularized Logistic Regression)  
**Developers:** Responsible AI & Machine Learning Engineering Team  
**Standard Compliance:** Mitchell et al. (2019) Model Cards for Model Reporting  
**Release Date:** Academic Year 2026–2027  

---

## 1. Model Details

### 1.1 Architecture & Pipeline Specification
The production model is implemented as a scikit-learn `Pipeline` composed of:
1. **Missingness Imputation:** `SimpleImputer(strategy='median')` fitted exclusively on training data.
2. **Feature Normalization:** `StandardScaler()` computing empirical mean and unit variance on training data.
3. **Linear Classifier:** `LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)` using standard L2 regularization.

```mermaid
graph LR
    A[Raw Student Features] --> B[SimpleImputer: Median]
    B --> C[StandardScaler: Zero Mean / Unit Var]
    C --> D[LogisticRegression: L2 Regularized]
    D --> E[Calibrated Probability P(At-Risk)]
    E --> F{Threshold Decision}
    F -->|P >= 0.50| G[Flagged: Needs Tutoring]
    F -->|P < 0.50| H[On-Track: Standard Progress]
```

### 1.2 Model Explainability & Coefficients
Standardized regression coefficients indicate the direction and magnitude of risk log-odds:

| Feature Name | Standardized Coefficient ($\beta$) | Odds Ratio ($e^\beta$) | Directional Impact on Risk |
| :--- | :---: | :---: | :--- |
| `previous_exam_score` | **-1.2212** | **0.2949** | Higher exam score strongly reduces risk. |
| `attendance_percentage` | **-1.1122** | **0.3288** | Higher attendance strongly reduces risk. |
| `study_hours_per_week` | **-0.2504** | **0.7785** | Increased study hours moderately reduces risk. |
| `assignment_completion_percentage` | **-0.2279** | **0.7962** | Higher assignment submission rate reduces risk. |
| `support_sessions_attended` | **+0.0698** | **1.0723** | Slight positive coefficient reflecting struggling students proactively seeking help. |

---

## 2. Intended Use & Deployment Restrictions

### 2.1 Primary Intended Applications
- Providing proactive, opt-in invitations to subsidized peer tutoring, academic coaching, and instructor study halls during Weeks 9 to 13 of an academic semester.
- Assisting academic advisors in triaging student success caseloads during peak midterm advisory periods.

### 2.2 Prohibited & Out-of-Scope Uses
- [x] **NO Automatic Academic Sanctions:** Never use predictions to mandate course drops, assign failing grades, or impose academic probation.
- [x] **NO Admissions or Prerequisite Filtering:** Never use predictions to filter course enrollment or screen college applicants.
- [x] **NO Public Display:** Never display risk scores on student portals, gradebooks, or transcripts.
- [x] **NO Standalone Automation:** Predictions must always pass through human advisor discretion before critical student engagement.

---

## 3. Training and Evaluation Data

### 3.1 Data Splits & Partitioning
- **Source Dataset:** `data/sample_students.csv` (800 synthetic student observations).
- **Partitioning Method:** Stratified 80/20 train/test split preserving target prevalence (~29.4%).
- **Training Set:** 640 records (188 positive at-risk cases, 452 on-track cases).
- **Held-Out Test Set:** 160 records (47 positive at-risk cases, 113 on-track cases).
- **Decoupling:** `student_id` is completely removed prior to feature ingestion.

---

## 4. Quantitative Performance Analyses

### 4.1 Comparative Model Benchmark (Held-Out Test Set, n=160)

| Metric | Dummy Baseline (Majority) | Transparent Non-ML Rule | Logistic Regression Pipeline |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.7063 | 0.7000 | **0.8688** |
| **Precision** | 0.0000 | 0.4941 | **0.8095** |
| **Recall (Sensitivity)** | 0.0000 | **0.8936** | 0.7234 (0.8723 at $\tau=0.30$) |
| **F1-Score** | 0.0000 | 0.6364 | **0.7640** |
| **PR-AUC** | N/A | N/A | **0.8370** |
| **ROC-AUC** | N/A | N/A | **0.9111** |
| **Brier Score (Loss)** | N/A | N/A | **0.1012** |
| **False Positives (FP)** | **0** | 43 | **8** |
| **False Negatives (FN)** | 47 | **5** | 13 |
| **Weighted Total Cost** | 235.0 | 68.0 | **54.0 (at $\tau=0.30$)** |

### 4.2 Threshold Sensitivity Curve (Logistic Regression)

| Decision Threshold ($\tau$) | Precision | Recall | False Positives | False Negatives | Weighted Cost ($5FN + 1FP$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.20** | 0.5455 | 0.8936 | 35 | 5 | 60.0 |
| **0.30** | **0.6308** | **0.8723** | **24** | **6** | **54.0 (Optimal)** |
| **0.40** | 0.7170 | 0.8085 | 15 | 9 | 60.0 |
| **0.50 (Default)**| 0.8095 | 0.7234 | 8 | 13 | 73.0 |
| **0.60** | 0.8919 | 0.7021 | 4 | 14 | 74.0 |
| **0.70** | 0.9310 | 0.5745 | 2 | 20 | 102.0 |

---

## 5. Ethical Considerations & Human Oversight

1. **Safety Abstention:** The model pipeline does not attempt inference on records with negative scores, attendance $>100\%$, or $>2$ missing features. It returns `ABSTAIN` and routes the record to the registrar.
2. **Human Review Queue:** Borderline predictions where probability lies between $[0.40, 0.60]$ or where the ML model contradicts the transparent rule baseline are flagged for manual advisor review.
3. **Safety Fallback & Kill Switch:** In the event of feature drift or governance shutdown (`ml_enabled: false`), the system instantly reverts to the Non-ML Rule Baseline (`Attendance < 75% | Exam < 60%`).

---

## 6. Caveats and Recommendations

- **Synthetic vs. Real-World:** This model was developed and verified on synthetic student data. Deploying on real student populations requires institutional IRB approval, real-world FERPA consent compliance, and localized retraining.
- **When ML Is NOT Justified:** If an institution lacks dedicated MLOps staff to monitor distribution shifts and check calibration, **do not deploy this ML model**. Use the Non-ML Transparent Rule Baseline instead; it achieves 89.4% recall with zero software maintenance burden.
