# Responsible Data Card: Student Exam Risk Prediction Dataset

**Dataset Title:** Synthetic Student Academic Engagement and Exam Risk Benchmark  
**Dataset Version:** 1.0.0 (Release: 2026-Q1)  
**Primary Artifact:** `data/sample_students.csv`  
**Dataset Owners:** Responsible ML Engineering Team & Academic Research Ethics Board  
**Licensing & Distribution:** Internal Academic Research & Educational Demonstration License (MIT / CC-BY-NC 4.0)  

---

## 1. Dataset Purpose

### 1.1 Decisions This Dataset May Support
- **Supportive Academic Triage:** Identifying students enrolled in foundational gateway STEM/humanities courses who may benefit from voluntary supplemental tutoring, peer study groups, and office-hour workshops 4–6 weeks prior to final examinations.
- **Resource Allocation Forecasting:** Estimating the aggregate demand for tutoring center staffing and study hall reservation slots across department sections.
- **Responsible AI Benchmarking:** Serving as a reproducible testbed for evaluating data quality validation, non-ML baseline comparisons, fairness auditing, and automated rollback architectures.

### 1.2 Decisions This Dataset Must NOT Make
- **NO Punitive or Disciplinary Actions:** The dataset must never be used to initiate academic probation, course dismissal, or disciplinary hearings.
- **NO Financial Aid or Scholarship Impact:** Model outputs derived from this data cannot influence scholarship eligibility, tuition waivers, or loan distribution.
- **NO Automated Admissions or Prerequisite Blocking:** Cannot be used to prevent students from registering for subsequent advanced coursework.
- **NO Permanent Record Annotations:** Risk indicators must never be recorded on official student transcripts or shared with future employers.

---

## 2. Provenance and Permission

### 2.1 Creation and Generation Methodology
- **Fully Synthetic Provenance:** The dataset was generated algorithmically using `src/generate_data.py` (fixed pseudo-random seed: `42`).
- **Zero Real-World PII:** Absolutely no human student records, transcripts, or personal identifying information were collected, ingested, or simulated.
- **Latent Engagement Simulation:** Continuous features simulate realistic academic distributions (attendance, prior midterm score, assignment submission percentage, weekly study hours) sampled with correlated multivariate distributions ($z \sim \mathcal{N}(0, 1)$) and realistic logistic risk outcome generation.

### 2.2 Permissions and Access Control
- **Authorized Users:** Academic Advisors, Peer Tutoring Coordinators, Course Instructors, and designated Educational Data Analysts.
- **Access Control Model:** Role-Based Access Control (RBAC). Data files are hosted within a secured institutional repository directory with read-only access for training jobs.
- **Privacy Framework Alignment:** Meets the compliance standards of FERPA (Family Educational Rights and Privacy Act) and GDPR Article 22 principles by design through total absence of personal identifiers.

---

## 3. Population and Representation

### 3.1 Represented Cohort Profile
- **Sample Size:** 800 synthetic undergraduate student observations across lower-division lecture courses.
- **Target Distribution:**
  - **On-Track Students (`0`):** 565 students (70.625%)
  - **At-Risk Students (`1`):** 235 students (29.375%)
- **Academic Context:** Simulates high-enrollment introductory lecture courses (e.g., Introductory Calculus, General Chemistry, Economics) where student-to-instructor ratios exceed 100:1.

### 3.2 Missing Groups & Sampling Limitations
- **Exclusion of Non-Traditional Modalities:** Does not represent purely asynchronous distance education, self-paced competency modules, or executive continuing education.
- **Transfer & Audit Students:** Transfer students with unrecorded prior institutional GPAs may exhibit artificial missingness in earlier academic indicators.
- **Socio-Economic Factors:** Intentionally excludes parental education level, household income, employment status, and commuter status to avoid encoding systemic demographic disparities.

---

## 4. Features and Target

### 4.1 Feature Catalog & Data Dictionary

| Column Name | Type | Range / Domain | Null % | Description | Sensitive Proxy Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `student_id` | String | `STU_1000`–`STU_1799` | 0.0% | Synthetic sequential token. **Exempt from model training.** | **Zero** (Random synthetic token) |
| `attendance_percentage` | Float | 0.0 – 100.0% | 0.0% | Cumulative lecture and lab attendance rate up to Week 8 cutoff. | Low (May correlate with health or transportation) |
| `previous_exam_score` | Float | 0.0 – 100.0 | 0.0% | Standardized percentage score on Midterm Examination 1. | Low (Direct subject competency measure) |
| `assignment_completion_percentage` | Float | 0.0 – 100.0% | 2.88% | Percentage of mandatory problem sets submitted on time by Week 8. | Low (LMS submission telemetry) |
| `study_hours_per_week` | Float | 0.0 – 60.0 | 2.25% | Self-reported or study-hall logged weekly academic preparation hours. | Low-Moderate (Self-reporting variance) |
| `support_sessions_attended` | Integer | 0 – 25 | 0.0% | Count of voluntary tutoring or office-hour check-ins attended by Week 8. | Low (Help-seeking behavioral metric) |
| **`exam_outcome`** | **Binary** | **`{0, 1}`** | **0.0%** | **Target Label:** `1` = Scored < 60% on final exam; `0` = Scored $\ge$ 60%. | Target outcome |

### 4.2 Leakage Analysis & Prevention
- **Temporal Cutoff Enforcement:** All feature observations are strictly timestamped prior to **Week 8, Sunday 23:59:59**.
- **No Target Leakage:** Any downstream variables—such as final examination attendance, end-of-term homework submissions, or extra-credit points awarded during finals week—are strictly prohibited from appearing in the feature set.
- **Pipeline Decoupling:** Preprocessing imputers (`SimpleImputer`) and feature scalers (`StandardScaler`) are fitted exclusively on training splits to prevent data leakage from validation/test sets.

---

## 5. Quality Checks

### 5.1 Verification Checklist

| Quality Dimension | Standard / Threshold | Audit Result | Status |
| :--- | :--- | :--- | :--- |
| **Record Completeness** | Target label missingness = 0% | 0 nulls detected in `exam_outcome` | **PASSED** |
| **Critical Features** | `attendance_percentage`, `previous_exam_score` missingness = 0% | 0 nulls detected in critical columns | **PASSED** |
| **Permissible Missingness** | Non-critical features (`study_hours`, `assignment_completion`) < 10% | 2.25% and 2.88% missing (MCAR pattern) | **PASSED** |
| **Value Boundaries** | Percentages $\in [0, 100]$, study hours $\in [0, 60]$, sessions $\in [0, 25]$ | 0 values outside physical constraints | **PASSED** |
| **Entity Uniqueness** | `student_id` duplicate count = 0 | 800 distinct IDs across 800 rows | **PASSED** |
| **Train/Test Isolation** | Stratified 80/20 split with fixed random seed (42) | 640 train / 160 test (prevalence 29.4% identical) | **PASSED** |

---

## 6. Risks and Safeguards

### 6.1 Identified Risks & Operational Mitigations

```mermaid
graph TD
    R1[False Positives: Stigma & Tutor Overload] --> S1[Opt-in Positive Framing & Advisor Discretion]
    R2[False Negatives: Struggling Students Missed] --> S2[Low Threshold Tuning 0.30 & Heuristic Rule]
    R3[Data Drift & Concept Shift] --> S3[Automated KS-Test Drift Detection Alpha=0.01]
    R4[Automation Bias & Blind Trust] --> S4[Mandatory Human Review Queue 0.40 to 0.60]
    R5[Corrupted / Adversarial Inputs] --> S5[Safe Abstention Engine with Error Logging]
```

1. **Stigmatization & Self-Fulfilling Prophecy (False Positives):**
   - *Risk:* Labeling a student "at risk" may induce anxiety, imposter syndrome, or faculty deficit thinking.
   - *Safeguard:* Outreach communications are strictly asset-framed (*"Congratulations on your progress! You are eligible for exclusive midterm review workshops"*). Risk scores are confidential and never displayed to peers.
2. **Resource Misallocation (False Negatives):**
   - *Risk:* Missing a struggling student means they receive zero proactive support and fail.
   - *Safeguard:* Threshold is calibrated to prioritize recall ($\ge 80\%$), backed by the transparent rule baseline.
3. **Overreliance on Automation (Automation Bias):**
   - *Risk:* Advisors accepting algorithmic predictions without reviewing holistic context.
   - *Safeguard:* System forces human review whenever prediction confidence falls within $[0.40, 0.60]$ or conflicts with the rule baseline.
4. **Input Corruption & Adversarial Shift:**
   - *Risk:* Malformed data (e.g., negative scores, attendance > 100%) producing confident erroneous predictions.
   - *Safeguard:* The `AbstentionEngine` refuses inference and escalates directly to human counseling.

---

## 7. Intended Evaluation

Before deploying any model in production, the system must undergo the following evaluation battery:

1. **Non-ML Baseline Comparison:**
   - The ML model must demonstrate statistically meaningful improvements in precision and cost reduction over the rule baseline (`Attendance < 75% | Exam < 60%`).
2. **Performance Metrics on Held-Out Test Set:**
   - Primary metric: Recall ($\ge 80\%$) and Precision-Recall AUC (PR-AUC).
   - Secondary metric: Precision ($\ge 70\%$) and F1-score.
   - Rejection of Raw Accuracy: Accuracy is explicitly rejected as a sole operational metric due to class imbalance.
3. **Probability Calibration:**
   - Verification via Brier Score ($\le 0.12$) to ensure predicted probabilities correspond to true risk proportions.
4. **Subgroup Parity Audit:**
   - Evaluating Disparate Impact Ratio across cohorts against the Four-Fifths (80%) Rule ($DIR \ge 0.80$).
   - Equal Opportunity Difference ($EOD \le 0.15$) to ensure equal sensitivity across student segments.
5. **Emergency Rollback Validation:**
   - Verified functionality of `CircuitBreaker` to seamlessly revert to the non-ML rule baseline if drift alarms or validation anomalies trip.
