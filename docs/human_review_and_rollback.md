# Human Review, Monitoring & Emergency Rollback Standard Operating Procedure (SOP)

**Document Code:** SOP-RAI-004  
**Classification:** Operational Governance Protocol  
**Authorized Roles:** Lead ML Engineer, Academic Advising Director, Student Ombudsperson  
**Effective Date:** Academic Year 2026–2027  

---

## 1. System Operating Philosophy: Human-in-the-Loop (HITL)

The Student Exam Risk Prediction System is explicitly designed as a **Decision Support System (DSS)**, never an autonomous decision-making engine.

```mermaid
graph TD
    A[Incoming Student Record] --> B{Data Validation Gate}
    B -->|Out of Range / Corrupted| C[ABSTAIN: Route to Registrar]
    B -->|Valid Data| D{Governance Check}
    D -->|ML Disabled / Breaker Tripped| E[Non-ML Transparent Rule Baseline]
    D -->|ML Enabled| F[Run ML Pipeline]
    F --> G{Triage Gate}
    G -->|P in 0.40 to 0.60 OR Model/Rule Conflict| H[HUMAN REVIEW QUEUE: Advisor Review]
    G -->|P >= 0.50 & High Confidence| I[Automated Positive Outreach Draft]
    G -->|P < 0.40 & High Confidence| J[Standard Academic Progress]
    H --> K[Advisor 1-on-1 Student Consultation]
```

> [!IMPORTANT]
> **Cardinal Rule:** No student shall ever receive adverse educational action, grade deduction, enrollment denial, or academic probation based on algorithmic scoring. All outputs are strictly opt-in invitations for supportive academic resources.

---

## 2. Abstention Protocol (Refusal to Predict)

### 2.1 Trigger Conditions
The system's `AbstentionEngine` (`src/responsible_ai.py`) unconditionally refuses to predict under the following conditions:
1. **Critical Feature Nullity:** `attendance_percentage` or `previous_exam_score` is missing.
2. **Excessive Feature Sparsity:** More than 2 features out of 5 are null or unrecorded.
3. **Out-of-Bounds Physical Metrics:**
   - `attendance_percentage` $< 0.0\%$ or $> 100.0\%$
   - `previous_exam_score` $< 0.0$ or $> 100.0$
   - `assignment_completion_percentage` $< 0.0\%$ or $> 100.0\%$
   - `study_hours_per_week` $< 0.0$ or $> 60.0$
   - `support_sessions_attended` $< 0$ or $> 25$

### 2.2 Operational Action Upon Abstention
- Output status is set to `ABSTAINED` with a machine-readable explanation string.
- Record is routed to the Registrar / SIS Support Team to investigate data corruption or LMS sync failures.
- Student is assigned to manual counselor outreach without algorithmic bias.

---

## 3. Human Review Queue (Triage Protocol)

### 3.1 Routing Criteria
A student prediction is automatically routed to the **Human Academic Review Queue** if:
- **Uncertainty Interval:** The predicted risk probability lies in the margin:
  $$0.40 \le P(\text{At-Risk}) \le 0.60$$
- **Rule/Model Disagreement:** The Logistic Regression model predicts `0` (On-Track) while the Non-ML Rule Baseline flags `1` (At-Risk), or vice-versa.

### 3.2 Advisor Review Workflow
1. **Caseload Assignment:** Review queue items are distributed daily to designated academic advisors.
2. **Contextual Evaluation:** Advisors review qualitative context not captured in the LMS (e.g., student illness, family emergencies, participation in varsity athletics).
3. **Action Determination:**
   - **Approve Tutoring Invitation:** Advisor dispatches personalized, supportive email.
   - **Suppress Alert:** Advisor logs reason for override (e.g., *"Student was ill during Midterm 1 but has caught up with lab exercises"*).
   - **Flag for Counseling:** Advisor refers student to university health or accessibility services.

---

## 4. Continuous Production Monitoring

| Monitoring Domain | Telemetry Metric | Alarm Threshold | Inspection Frequency | Responsible Owner |
| :--- | :--- | :---: | :---: | :--- |
| **Data Quality** | Feature Missingness Rate | $> 10.0\%$ in any feature | Daily batch run | Data Platform Engineer |
| **Covariate Shift** | Two-Sample KS-Test ($p$-value) | $p < 0.01$ on any continuous feature | Weekly | MLOps Engineer |
| **Prediction Drift** | Positive Prediction Rate | Diverges $\pm 10\%$ from historical 29.4% | Weekly | Lead ML Engineer |
| **Human Queue Load** | Percentage of records routed to queue | $> 25\%$ of cohort | Daily | Advising Operations Lead |
| **Advisor Override Rate** | Advisors overturning model recommendation | $> 35\%$ over 3 consecutive weeks | Bi-weekly | AI Governance Lead |

---

## 5. Emergency Rollback Protocol & Kill Switch

### 5.1 Rollback Criteria
An immediate rollback from Machine Learning to the **Non-ML Transparent Rule Baseline** is mandated if:
1. **Covariate Drift Alarm:** The `DistributionShiftDetector` flags statistically significant drift ($p < 0.01$) across two or more core features.
2. **Abstention Surge:** More than $5\%$ of incoming student records trigger the `AbstentionEngine` due to schema or range violations.
3. **Fairness Disparity:** Subgroup disparate impact ratio drops below the 80% Four-Fifths threshold ($DIR < 0.80$).
4. **Advising Override Spike:** Advisors override $> 35\%$ of predictions, indicating model degradation.

### 5.2 Executing the Rollback (The Kill Switch)
The system includes a zero-downtime software circuit breaker:

#### Step 1: Update Configuration
In `config/project_config.yaml`, set `ml_enabled` to `false`:
```yaml
governance:
  ml_enabled: false
```

#### Step 2: Instant Runtime Fallback
When `ml_enabled: false`:
- All subsequent calls to `predict_student()` immediately bypass the ML pipeline.
- All decisions are computed deterministically using `RuleBasedBaseline`:
  $$\text{Flagged} \iff (\text{Attendance} < 75.0\%) \lor (\text{Previous Exam} < 60.0)$$
- Predictions are logged as `COMPLETED_BASELINE_FALLBACK` with human-readable explanations.
- Zero server restarts or redeployments required.

#### Step 3: Post-Rollback Post-Mortem
1. MLOps freezes the current pipeline artifacts and logs.
2. Data platform engineers trace data ingestion pipelines for LMS telemetry errors.
3. Model developers retrain and revalidate the pipeline on refreshed, audited semester data.
4. AI Ethics Committee conducts formal sign-off before re-enabling `ml_enabled: true`.
