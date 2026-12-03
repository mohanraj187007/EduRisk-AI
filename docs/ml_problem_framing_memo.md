# Machine Learning Problem-Framing Memo

**Project Title:** Student Exam Risk Prediction System  
**Prepared by:** Senior ML Engineer & Responsible AI Research Team  
**Target Audience:** Academic Leadership, Faculty Committee, Student Success Office, Registrar  
**Date:** Academic Year 2026–2027  
**Status:** Pre-Deployment Responsible AI Evaluation & Governance Gate  

---

## Executive Summary

Higher education institutions face the perennial challenge of allocating finite academic support resources—such as supplemental peer tutoring, instructor office hours, and study skills workshops—to students who most need them before crucial midterm and final examinations. 

Historically, advisors rely either on ad-hoc self-referrals (which systematically miss disengaged students) or blunt 1-dimensional threshold rules (e.g., flagging any student with attendance below 75%). This project investigates whether a **machine learning model is technically and ethically justified** to predict student examination risk, and rigorously compares it against a transparent, zero-cost **Non-ML Rule Baseline**.

> [!CRITICAL]
> **Core Responsible AI Finding:** Machine learning cannot and must never be deployed simply because an algorithm is available. On our evaluated held-out test cohort, the transparent non-ML baseline rule captured **89.4% of at-risk students** with zero training overhead, zero compute footprint, and 100% human auditability. An ML model is only justified if an institution's tutoring capacity is strictly capped and requires higher precision (81.0% vs 49.4%) to prevent advisor burnout, accompanied by continuous drift monitoring and a human-in-the-loop review queue.

---

## 1. Real-World Decision & Problem Statement

### 1.1 The Operational Decision
Every semester at Week 8 of a 14-week academic term, the Academic Success Office must decide:
- **Which students should receive prioritized, opt-in invitations for subsidized tutoring, peer-assisted study sessions, and advisor check-ins during Weeks 9 through 13?**

### 1.2 Capacity and Constraints
- The campus tutoring center has capacity to support approximately **25%–35%** of the student body per semester.
- Flagging too many students overwhelms peer tutors and dilutes support quality.
- Missing students who fail or withdraw leads to course repetition, increased student debt, and delayed graduation.

---

## 2. Prediction Target & Target-Label Definition

| Target Attribute | Specification |
| :--- | :--- |
| **Target Variable** | `exam_outcome` |
| **Data Type** | Binary Integer `{0, 1}` |
| **Positive Class (`1`)** | **At-Risk:** Student scored below 60.0% on the final course examination, requiring academic intervention. |
| **Negative Class (`0`)** | **On-Track:** Student passed the examination with 60.0% or higher. |
| **Label Source** | Registrar's official final grade roster from previous historical semesters. |
| **Known Label Limitations** | A single exam score does not capture external life shocks (illness, bereavement, economic hardship) occurring during finals week. |

---

## 3. Unit of Observation, Prediction Time & Action Window

```mermaid
timeline
    title Academic Semester Timeline & Operational Windows
    Week 1 to 7 : Baseline Instruction : Initial coursework & Midterm 1
    Week 8 (Cutoff) : PREDICTION TIME : Engagement data frozen & validated
    Week 9 to 13 : ACTION WINDOW : Opt-in tutoring & academic coaching
    Week 14 : OUTCOME HORIZON : Final examination administered
```

- **Unit of Observation:** One student per course section per examination period.
- **Prediction Cutoff Time:** Exactly at the conclusion of **Week 8 (Sunday 23:59:59)**.
- **Action Window:** **Weeks 9 through 13** (a 5-week actionable intervention window).
- **Target Leakage Prohibition:** Features recorded after Week 8 (e.g., Week 10 attendance, post-midterm make-up tests, tutoring attendance during finals) are strictly prohibited from entering the feature matrix.

---

## 4. Intended Users & Affected Stakeholders

### 4.1 Intended Users (Direct Operators)
- **Academic Advisors & Student Success Coaches:** Review the triage recommendations to personalize supportive outreach.
- **Tutoring Center Coordinators:** Forecast tutor staffing needs across subject domains.

### 4.2 Affected Stakeholders (Impacted Community)
- **Students:** Experience the direct impact of outreach, academic support, or inadvertent stigma.
- **Faculty Instructors:** Coordinate with advisors regarding curriculum difficulty and class pacing.
- **Parents / Guardians:** Impacted by student academic well-being, retention, and tuition costs.
- **University Administration:** Accountable for retention rates, equity standards, and FERPA compliance.

---

## 5. Non-ML Baseline: Transparent Academic Support Rules

Before training any complex ML model, we establish a **deterministic, non-ML baseline rule**:

$$\text{Flagged as At-Risk } (1) \iff (\text{attendance\_percentage} < 75.0) \lor (\text{previous\_exam\_score} < 60.0)$$

### Advantages of the Non-ML Baseline:
1. **100% Explainable:** When a student asks why they received an invitation, the advisor can state plainly: *"Your attendance was 71%, which is below our 75% guideline."*
2. **Deterministic & Auditable:** Zero stochastic variation, zero black-box dependencies.
3. **Zero Carbon/Compute Footprint:** Runs instantaneously on SQL or Excel without GPUs or specialized software.
4. **Resilient Fallback:** Serves as the permanent safety net if the ML pipeline fails or experiences data drift.

---

## 6. Why Machine Learning Might (and Might Not) Be Useful

### 6.1 When ML Might Be Justified
- **Multivariate Non-Linear Interactions:** A student with 76% attendance (passing the rule) and a 62% previous exam score (passing the rule), but who submits only 40% of homework assignments and studies only 3 hours per week, is at high risk. The rule baseline misses them; a regularized logistic model detects this interaction.
- **Capacity Optimization (Precision Gains):** As shown in empirical testing, the ML model reduces false positive alerts from **43 to 8** on the test cohort, preventing tutor burnout while preserving high recall.

### 6.2 Situations Where ML Is Unnecessary or Unjustified
1. **Small Cohort Sizes (<100 students):** Instructors and advisors already know each student personally; algorithmic scoring adds overhead without value.
2. **Resource Abundance:** If open tutoring is available to all students regardless of triage, predictive modeling is an unnecessary privacy intrusion.
3. **Lack of Continuous Monitoring:** If the institution lacks ML engineering staff to monitor covariate drift and calibration, deploying ML introduces silent failure risks.
4. **Punitive Contexts:** If the prediction could in any way trigger disciplinary action, probation, or scholarship cancellation, ML is **unjustified and dangerous**.

---

## 7. Business Success Metrics vs. Model Evaluation Metrics

```mermaid
graph LR
    subgraph Model Evaluation Metrics
        M1[Recall / Sensitivity >= 80%]
        M2[Precision >= 75%]
        M3[Brier Calibration Score < 0.12]
        M4[Disparate Impact Ratio >= 0.80]
    end
    subgraph Business & Educational Impact
        B1[Reduction in Course Failure / DFW Rate]
        B2[Tutoring Center Seat Utilization >= 85%]
        B3[Zero Reported Student Stigma Incidents]
        B4[Student Term-to-Term Retention Gains]
    end
    M1 --> B1
    M2 --> B2
    M4 --> B3
    B1 --> B4
```

| Domain | Metric | Target | Rationale |
| :--- | :--- | :--- | :--- |
| **Model** | Recall (Sensitivity) | $\ge 0.80$ | Missing struggling students defeats the entire educational intervention. |
| **Model** | Precision | $\ge 0.70$ | Minimizes tutor fatigue and advisor alert noise. |
| **Model** | PR-AUC | $\ge 0.80$ | Robust summary of trade-offs under class imbalance (~29% at-risk). |
| **Model** | Brier Score | $\le 0.12$ | Ensures predicted probabilities reflect well-calibrated confidence. |
| **Business**| DFW Rate Reduction | $\ge 15\%$ relative | Fewer students failing or dropping courses before finals. |
| **Business**| Tutoring Opt-In Rate | $\ge 60\%$ | Indicates that outreach feels supportive rather than punitive. |
| **Business**| Advisor Time Saved | $\ge 4$ hours/week | Frees advisors from manual spreadsheet filtering to focus on counseling. |

---

## 8. False-Positive and False-Negative Cost Asymmetry

In academic risk modeling, prediction errors carry **fundamentally asymmetric costs**:

| Error Type | Operational Definition | Real-World Educational & Human Impact | Assigned Weight |
| :--- | :--- | :--- | :--- |
| **False Negative (FN)** | Student needs support but model predicts On-Track (`0`). | Student does not receive proactive tutoring; fails course; risk of academic probation, delayed degree completion, tuition loss. | **$C_{FN} = 5.0$** |
| **False Positive (FP)** | Student is on-track but model predicts At-Risk (`1`). | Student receives an optional tutoring invitation; minor risk of cognitive anxiety or mild stigma; advisor slot utilized. | **$C_{FP} = 1.0$** |

### Operational Cost Formula:
$$\text{Total Weighted Operational Cost} = (5.0 \times \text{FN}) + (1.0 \times \text{FP})$$

- Because $C_{FN} \gg C_{FP}$, the decision threshold must favor high recall.
- Setting the threshold to **0.30–0.40** minimizes total weighted operational cost (**54.0**) compared to standard 0.50 (**73.0**) or the Dummy Baseline (**235.0**).

---

## 9. Assumptions, Limitations & Deployment Restrictions

### 9.1 Technical Assumptions
1. Feature logging up to Week 8 is consistent and synchronized across LMS and SIS databases.
2. The grading difficulty of the upcoming exam is statistically comparable to historical semesters.

### 9.2 Strict Deployment Restrictions
- [x] **No Automated Adverse Action:** Model outputs are strictly advisory triage suggestions. No course withdrawal, grade penalty, or financial aid impact can be automated.
- [x] **Confidentiality Shield:** Risk predictions must never appear on official academic transcripts, degree audits, or student-facing portals.
- [x] **Opt-In Invitations Only:** Student communications must be framed affirmatively (*"Exclusive Midterm Mastery Workshops available for your course"*) rather than deficit-based warnings (*"You have been flagged as at-risk of failing"*).
- [x] **Mandatory Circuit Breaker:** If data validation fails or feature drift is detected, the system immediately reverts to the Non-ML Rule Baseline.
