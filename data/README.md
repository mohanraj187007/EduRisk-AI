# Dataset Documentation: Synthetic Student Academic Risk Dataset

## 1. Overview & Provenance
- **Dataset File:** `sample_students.csv`
- **Total Records:** 800 synthetic observations
- **Target Label:** `exam_outcome` (Binary: `1` = At-Risk / Needs Support, `0` = On-Track)
- **Class Balance:** ~70.6% On-Track (`0`), ~29.4% At-Risk (`1`)
- **Generation Method:** Synthetic probabilistic generation using latent engagement factors and logistic sampling (`src/generate_data.py`, seed: `42`).

---

## 2. Responsible AI & Privacy Guarantee
> [!IMPORTANT]
> **Zero Real Student PII:** This dataset contains **NO** real human student information. 
> There are no names, addresses, emails, telephone numbers, racial/ethnic classifications, socio-economic markers (e.g. zip codes, family income), or disability status.
> All student identifiers (`student_id`) are random synthetic alphanumeric strings formatted as `STU_XXXX`.

---

## 3. Data Dictionary

| Column Name | Data Type | Permissible Range | Missingness Rate | Description |
| :--- | :--- | :--- | :--- | :--- |
| `student_id` | String | `STU_1000`–`STU_1799` | 0.0% | Synthetic anonymous identifier. **Strictly excluded from model training.** |
| `attendance_percentage` | Float | 0.0 – 100.0% | 0.0% | Cumulative class attendance rate up to the Week 8 prediction cutoff. |
| `previous_exam_score` | Float | 0.0 – 100.0 | 0.0% | Score achieved on the preceding assessment / midterm exam. |
| `assignment_completion_percentage` | Float | 0.0 – 100.0% | ~2.5% | Percentage of weekly problem sets submitted on time by Week 8. |
| `study_hours_per_week` | Float | 0.0 – 60.0 | ~4.0% | Self-reported or LMS-logged weekly academic study hours. |
| `support_sessions_attended` | Integer | 0 – 25 | 0.0% | Number of voluntary peer tutoring or office hour sessions attended. |
| `exam_outcome` | Integer | {0, 1} | 0.0% | **Target variable**: `1` indicates student scored below passing threshold (<60%) on subsequent exam. |

---

## 4. Temporal Alignment & Leakage Prevention
To prevent **target leakage** and **temporal lookahead bias**:
- All feature values reflect behavior recorded strictly **up to the Week 8 decision cutoff**.
- No post-Week 8 interventions, end-of-term evaluations, or final exam scores are included as features.
- Future grades after the action window are prohibited from being introduced as inputs.

---

## 5. Missing Data Pattern
- Missingness in `study_hours_per_week` simulates voluntary survey non-response (Missing Completely At Random / Missing at Random).
- Missingness in `assignment_completion_percentage` simulates LMS synchronization lag for transfer or audit students.
- Both missing features are imputed strictly within preprocessing pipelines using training-set median values to avoid information leakage.

---

## 6. Prohibited Uses
- **NO Punitive Action:** This data and any derived models must **never** be used to deny course registration, withhold scholarship funds, or mandate academic probation.
- **NO Permanent Transcript Tagging:** Risk classifications must not be appended to official transcripts or shared across cohorts.
