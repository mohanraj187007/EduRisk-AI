# Responsible AI Risk Register: Student Exam Risk Prediction System

**Document Version:** 1.0.0  
**Governance Framework:** NIST AI Risk Management Framework (AI RMF 1.0) & IEEE 7000 Ethical Life Cycle  
**Owner:** AI Ethics Board & Lead ML Systems Engineer  
**Last Audit Date:** Academic Year 2026–2027  

---

## 1. Risk Evaluation Matrix

| Likelihood \ Severity | Negligible (1) | Moderate (2) | Major (3) | Critical (4) |
| :--- | :---: | :---: | :---: | :---: |
| **High (3)** | Medium | High | **CRITICAL** | **CRITICAL** |
| **Medium (2)** | Low | Medium | High | **CRITICAL** |
| **Low (1)** | Low | Low | Medium | High |

---

## 2. Comprehensive Risk Register

| Risk ID | Risk Category & Description | Likelihood | Severity | Affected Stakeholders | Preventative & Corrective Mitigations | Continuous Monitoring Method | Risk Owner | Residual Risk |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| **RSK-01** | **Privacy & PII Leakage:** Accidental exposure of student identity, grades, or personal contact info through model logs or files. | Low | Critical | Enrolled Students, University Registrar | 1. Zero real PII in dataset.<br>2. Synthetic sequential tokens (`STU_XXXX`) decoupled from SIS.<br>3. Student ID strictly excluded from feature matrix. | Static code security scans (GitGuardian, Bandit), directory permission audits. | Chief Information Security Officer (CISO) | **Low** |
| **RSK-02** | **Biased / Disparate Predictions:** Systematic under-identification or over-identification of specific student demographic cohorts. | Medium | Major | First-Generation Students, Minoritized Cohorts | 1. Zero direct demographic features used.<br>2. Subgroup fairness auditing evaluating Four-Fifths (80%) Rule.<br>3. Continuous sensitivity checks. | Pre-deployment Disparate Impact Ratio audit (`SubgroupFairnessAuditor`), termly advisory reviews. | Responsible AI Lead & Equity Committee | **Low** |
| **RSK-03** | **Inaccurate Ground Truth Labels:** Semester final exam scores distorted by unforeseen illness, emergency, or cheating scandals. | Medium | Moderate | Students, Faculty Instructors | 1. Use of multi-semester historical datasets.<br>2. Soft probability calibration rather than hard binary assumptions.<br>3. Human review queue for borderline cases. | Brier calibration score tracking, faculty feedback loops on semester exam difficulty. | Academic Assessment Director | **Low** |
| **RSK-04** | **Data Leakage & Lookahead Bias:** Inclusion of post-Week 8 features (e.g. final homework, post-cutoff attendance) inflating test metrics. | Low | Major | Academic Advisors, Tutoring Center | 1. Strict Week 8 timestamp cutoff enforcement.<br>2. Preprocessing pipeline fitted exclusively on training splits.<br>3. Pipeline integration tests. | Automated feature timestamp assertion in CI/CD pipeline (`tests/test_data_validation.py`). | Lead ML Engineer | **Negligible** |
| **RSK-05** | **Model & Covariate Drift:** Shifts in student study habits, curriculum changes, or grading scales rendering model obsolete. | High | Major | Tutors, Advisors, Students | 1. Two-sample Kolmogorov-Smirnov distribution test on incoming batches.<br>2. Automated circuit breaker tripping on $\alpha=0.01$ drift. | Weekly KS-statistic tracking (`DistributionShiftDetector`) on all numerical feature vectors. | MLOps Engineer | **Low** |
| **RSK-06** | **Automation Bias & Advisor Overreliance:** Advisors treating algorithmic risk scores as absolute truth without consulting the student. | High | Major | Students, Academic Counselors | 1. Mandatory Human Review Queue for probabilities $[0.40, 0.60]$.<br>2. Mandatory advisor interview before any specialized tutoring assignment. | Advisor override tracking, mandatory qualitative notes required for each triage decision. | Director of Academic Advising | **Moderate** |
| **RSK-07** | **Misuse of Predictions for Punitive Ends:** Department leadership utilizing risk classifications to cancel scholarships or mandate probation. | Low | Critical | Vulnerable Students, Financial Aid Office | 1. Explicit university policy prohibiting punitive use.<br>2. Risk scores prohibited from transcripts or permanent records.<br>3. Legal terms of service. | Annual audit of academic probation rosters against ML triage queues. | Vice Provost for Academic Affairs | **Low** |
| **RSK-08** | **System Failure & Silent Service Outage:** ML pipeline crashes, database locks, or corrupted data stalls academic intervention window. | Medium | Moderate | Tutoring Center, Students | 1. Safe Abstention Engine on invalid records.<br>2. Instantaneous deterministic fallback to Non-ML Rule Baseline.<br>3. Configurable kill-switch. | Automated uptime health checks, error logging on abstentions (`predict.py`). | DevOps / Infrastructure Lead | **Negligible** |

---

## 3. Residual Risk Summary & Acceptance Thresholds

```mermaid
pie title Residual Risk Distribution Post-Mitigation
    "Negligible": 25
    "Low": 62.5
    "Moderate": 12.5
```

- **Accepted Residual Risks:** Only **RSK-06 (Automation Bias)** carries a **Moderate** residual risk due to human psychological factors. This is mitigated through mandatory counselor training, required override justifications, and active advisor spot-checks.
- **Circuit Breaker Policy:** If any **Critical** or **High** risk manifests during live operations, the `CircuitBreaker` in `src/responsible_ai.py` trips immediately, forcing an instant rollback to the transparent non-ML baseline rule.
