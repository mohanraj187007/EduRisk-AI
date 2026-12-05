"""
Interactive Responsible AI Dashboard for Student Academic Risk Prediction System.

Uses the actual trained scikit-learn pipeline, validation suite, non-ML baseline,
and governance engines without fake predictions or hardcoded metrics.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import src

_TASK02_SRC = Path(__file__).resolve().parent / "Task-02-Feature-Engineering" / "src"
_TASK03_SRC = Path(__file__).resolve().parent / "Task-03-Supervised-Modeling" / "src"
_TASK04_SRC = Path(__file__).resolve().parent / "Task-04-Deep-Learning-NLP" / "src"
_TASK05_SRC = Path(__file__).resolve().parent / "Task-05-REST-API-Capstone" / "src"
for _extra_src in (_TASK02_SRC, _TASK03_SRC, _TASK04_SRC, _TASK05_SRC):
    if _extra_src.exists() and str(_extra_src) not in src.__path__:
        src.__path__.append(str(_extra_src))

from src.baseline import RuleBasedBaseline
from src.data_validation import DataValidator, load_config
from src.evaluate_model import evaluate_all_models
from src.predict import StudentRiskPredictor
from src.responsible_ai import DistributionShiftDetector, SubgroupFairnessAuditor
from src.train_model import train_models

st.set_page_config(
    page_title="Student Academic Risk Prediction | Responsible AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
    }
    .status-card {
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        border-left: 6px solid;
        margin-bottom: 1rem;
    }
    .status-ontrack {
        background-color: rgba(16, 185, 129, 0.10);
        border-left-color: #10b981;
    }
    .status-atrisk {
        background-color: rgba(245, 158, 11, 0.12);
        border-left-color: #f59e0b;
    }
    .status-review {
        background-color: rgba(99, 102, 241, 0.12);
        border-left-color: #6366f1;
    }
    .status-abstain {
        background-color: rgba(239, 68, 68, 0.12);
        border-left-color: #ef4444;
    }
    .status-fallback {
        background-color: rgba(14, 165, 233, 0.12);
        border-left-color: #0ea5e9;
    }
    .status-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .rec-item {
        padding: 0.7rem 0.95rem;
        border-radius: 8px;
        background-color: rgba(148, 163, 184, 0.10);
        border: 1px solid rgba(148, 163, 184, 0.22);
        margin-bottom: 0.55rem;
    }
    .ethical-note {
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
        background-color: rgba(15, 118, 110, 0.10);
        border: 1px solid rgba(15, 118, 110, 0.30);
        font-size: 0.9rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

FEATURE_LABELS = {
    "attendance_percentage": "Attendance (%)",
    "previous_exam_score": "Previous Exam Score",
    "assignment_completion_percentage": "Assignment Completion (%)",
    "study_hours_per_week": "Study Hours / Week",
    "support_sessions_attended": "Support Sessions Attended",
}


@st.cache_data(show_spinner=False)
def get_config() -> Dict[str, Any]:
    return load_config("config/project_config.yaml")


@st.cache_data(show_spinner=False)
def get_dataset(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def ensure_artifacts_exist(config: Dict[str, Any]) -> None:
    """Train and evaluate only if serialized artifacts are missing."""
    reports_dir = config.get("data", {}).get("reports_dir", "reports")
    model_path = os.path.join(reports_dir, "model_pipeline.joblib")
    split_path = os.path.join(reports_dir, "train_test_data.joblib")
    summary_path = os.path.join(reports_dir, "evaluation_summary.json")
    comp_path = os.path.join(reports_dir, "model_comparison.md")

    if not (os.path.exists(model_path) and os.path.exists(split_path)):
        train_models(config)
    if not (os.path.exists(summary_path) and os.path.exists(comp_path)):
        evaluate_all_models(config)


@st.cache_resource(show_spinner=False)
def get_predictor_artifacts() -> Dict[str, Any]:
    config = get_config()
    ensure_artifacts_exist(config)
    reports_dir = config.get("data", {}).get("reports_dir", "reports")
    split_data = joblib.load(os.path.join(reports_dir, "train_test_data.joblib"))
    model_pipeline = joblib.load(os.path.join(reports_dir, "model_pipeline.joblib"))
    return {
        "split_data": split_data,
        "model_pipeline": model_pipeline,
    }


@st.cache_data(show_spinner=False)
def get_evaluation_summary() -> Dict[str, Any]:
    config = get_config()
    ensure_artifacts_exist(config)
    reports_dir = config.get("data", {}).get("reports_dir", "reports")
    summary_path = os.path.join(reports_dir, "evaluation_summary.json")
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def read_text_file(path: str) -> str:
    if not os.path.exists(path):
        return f"File not found: `{path}`"
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def clean_markdown_for_streamlit(md_text: str) -> str:
    """Replace mermaid fenced blocks with clean architecture notes for Streamlit rendering."""
    pattern = re.compile(r"```mermaid\s*(.*?)```", re.DOTALL)

    def _repl(match: re.Match) -> str:
        body = match.group(1).strip()
        return f"> **Governance Flow / Diagram Specification:**\n> ```text\n> " + body.replace("\n", "\n> ") + "\n> ```"

    return pattern.sub(_repl, md_text)


def build_recommendations(
    record: Dict[str, Any], decision: Dict[str, Any], config: Dict[str, Any]
) -> List[Dict[str, str]]:
    """
    Generate personalized, asset-framed academic support recommendations
    grounded directly in the student's actual metrics, baseline rules, and decision status.
    """
    recommendations: List[Dict[str, str]] = []
    status = decision.get("status")
    att_th = config.get("baseline_rules", {}).get("attendance_threshold", 75.0)
    exam_th = config.get("baseline_rules", {}).get("previous_exam_score_threshold", 60.0)

    if status == "ABSTAINED":
        recommendations.append(
            {
                "title": "Data Integrity Verification (Registrar / Advisor Check)",
                "detail": (
                    "Automated assessment was safely refused because one or more inputs were missing or outside valid bounds. "
                    "Please verify LMS attendance sync and gradebook entries before conducting advisor outreach."
                ),
            }
        )
        return recommendations

    if decision.get("human_review_required"):
        recommendations.append(
            {
                "title": "Human Academic Advisor 1-on-1 Consultation",
                "detail": (
                    "This profile sits in the uncertainty review band or shows a difference between the ML model and the transparent rule baseline. "
                    "An advisor should review qualitative context (course load, health, or recent progress) before dispatching formal outreach."
                ),
            }
        )

    att = record.get("attendance_percentage")
    exam = record.get("previous_exam_score")
    assign = record.get("assignment_completion_percentage")
    study = record.get("study_hours_per_week")
    sessions = record.get("support_sessions_attended")

    if att is not None and not pd.isna(att) and float(att) < att_th:
        recommendations.append(
            {
                "title": "Class Participation & Attendance Support",
                "detail": (
                    f"Attendance ({float(att):.1f}%) is below the {att_th:.0f}% benchmark. "
                    "Offer flexible office-hour recaps, lecture-capture resources, and a supportive scheduling check-in."
                ),
            }
        )

    if exam is not None and not pd.isna(exam) and float(exam) < exam_th:
        recommendations.append(
            {
                "title": "Opt-In Concept Mastery & Midterm Review Workshop",
                "detail": (
                    f"Previous exam score ({float(exam):.1f}) is below {exam_th:.0f}. "
                    "Invite the student to targeted foundational problem-solving workshops and guided exam-reflection sessions."
                ),
            }
        )

    if assign is not None and not pd.isna(assign) and float(assign) < 75.0:
        recommendations.append(
            {
                "title": "Assignment Pacing & Weekly Milestone Coaching",
                "detail": (
                    f"Assignment completion ({float(assign):.1f}%) indicates room to strengthen weekly submission cadence. "
                    "Share peer study-hall hours and structured assignment checklist templates."
                ),
            }
        )

    if study is not None and not pd.isna(study) and float(study) < 10.0:
        recommendations.append(
            {
                "title": "Structured Study Planning & Learning Lab Access",
                "detail": (
                    f"Reported study time ({float(study):.1f} hrs/week) may benefit from guided time-blocking. "
                    "Recommend drop-in academic coaching to build sustainable weekly study routines."
                ),
            }
        )

    if sessions is not None and not pd.isna(sessions) and int(sessions) == 0:
        recommendations.append(
            {
                "title": "Peer Tutoring & Office Hours Invitation",
                "detail": (
                    "No support sessions logged yet. Send a welcoming, asset-framed invitation highlighting "
                    "free peer tutoring and small-group review sessions."
                ),
            }
        )

    if not recommendations:
        if decision.get("risk_prediction") == 1:
            recommendations.append(
                {
                    "title": "Proactive Opt-In Academic Enrichment",
                    "detail": (
                        "Combined engagement signals suggest the student may benefit from voluntary midterm preparation "
                        "workshops and supplemental instruction."
                    ),
                }
            )
        else:
            recommendations.append(
                {
                    "title": "Standard Academic Progress & Recognition",
                    "detail": (
                        "Engagement and prior assessment indicators are strong. Continue standard coursework and "
                        "keep optional peer-mentoring or enrichment opportunities open."
                    ),
                }
            )

    return recommendations


def compute_feature_contributions(
    model_pipeline: Any, feature_cols: List[str], record: Dict[str, Any]
) -> Optional[pd.DataFrame]:
    """Extract actual standardized feature contributions from the trained LogisticRegression pipeline."""
    if model_pipeline is None:
        return None
    row_df = pd.DataFrame([{col: record.get(col, np.nan) for col in feature_cols}])
    imputer = model_pipeline.named_steps["imputer"]
    scaler = model_pipeline.named_steps["scaler"]
    classifier = model_pipeline.named_steps["classifier"]

    x_imp = imputer.transform(row_df)
    x_scaled = scaler.transform(x_imp)
    coefs = classifier.coef_[0]
    contribs = x_scaled[0] * coefs

    contrib_df = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS.get(c, c) for c in feature_cols],
            "Log-Odds Contribution": contribs,
            "Direction": ["Increases Risk Signal" if v > 0 else "Protective / On-Track Signal" for v in contribs],
        }
    ).sort_values("Log-Odds Contribution", key=lambda s: s.abs(), ascending=True)
    return contrib_df


def render_probability_gauge(
    prob: Optional[float], threshold: float, lower_rev: float, upper_rev: float
) -> go.Figure:
    val = (prob * 100.0) if prob is not None else 0.0
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Estimated Risk Probability" if prob is not None else "ML Probability Unavailable"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#0f172a"},
                "steps": [
                    {"range": [0, lower_rev * 100], "color": "rgba(16, 185, 129, 0.28)"},
                    {"range": [lower_rev * 100, upper_rev * 100], "color": "rgba(99, 102, 241, 0.28)"},
                    {"range": [upper_rev * 100, 100], "color": "rgba(245, 158, 11, 0.32)"},
                ],
                "threshold": {
                    "line": {"color": "#dc2626", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render_confusion_matrix_figure(cm_dict: Dict[str, int], title: str) -> go.Figure:
    z = [
        [cm_dict["true_negative"], cm_dict["false_positive"]],
        [cm_dict["false_negative"], cm_dict["true_positive"]],
    ]
    text = [
        [f"TN: {cm_dict['true_negative']}", f"FP: {cm_dict['false_positive']}"],
        [f"FN: {cm_dict['false_negative']}", f"TP: {cm_dict['true_positive']}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted On-Track (0)", "Predicted At-Risk (1)"],
            y=["Actual On-Track (0)", "Actual At-Risk (1)"],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 15},
            colorscale="Teal",
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        height=340,
        margin=dict(l=20, r=20, t=50, b=20),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def main() -> None:
    with st.sidebar:
        st.subheader("EduRisk-AI Tasks")
        active_task = st.radio(
            "Select Module",
            options=[
                "Task 01: Problem Framing & Risk Triage",
                "Task 02: Feature Engineering & Preprocessing",
                "Task 03: Supervised Modeling & Tuning",
                "Task 04: Deep Learning & NLP Sentiment",
                "Task 05: REST API & Capstone",
            ],
            index=0,
            label_visibility="collapsed",
        )

    if active_task == "Task 02: Feature Engineering & Preprocessing":
        from src.dashboard_page import render_task02_page

        render_task02_page()
        return

    if active_task == "Task 03: Supervised Modeling & Tuning":
        from src.task03_dashboard import render_task03_page

        render_task03_page()
        return

    if active_task == "Task 04: Deep Learning & NLP Sentiment":
        from src.task04_dashboard import render_task04_page

        render_task04_page()
        return

    if active_task == "Task 05: REST API & Capstone":
        from src.task05_dashboard import render_task05_page

        render_task05_page()
        return

    config = get_config()
    artifacts = get_predictor_artifacts()
    eval_summary = get_evaluation_summary()
    df = get_dataset(config["data"]["raw_csv_path"])
    feature_cols = config["data"]["feature_columns"]
    target_col = config["data"]["target_column"]
    gov = config.get("governance", {})

    # Header Banner
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>🎓 Student Academic Risk Prediction &amp; Responsible AI Dashboard</h1>
            <p>
                Supportive Early-Warning Triage System &bull; Model: <strong>{config['model']['algorithm']}</strong>
                &bull; Non-ML Fallback: <strong>Attendance &lt; {config['baseline_rules']['attendance_threshold']}% OR Exam &lt; {config['baseline_rules']['previous_exam_score_threshold']}%</strong>
                &bull; Version {config['project']['version']}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Governance & Controls
    with st.sidebar:
        st.divider()
        st.header("Governance & Controls")
        ml_config_enabled = bool(gov.get("ml_enabled", True))
        simulate_breaker = st.toggle(
            "Simulate Emergency Circuit Breaker",
            value=not ml_config_enabled,
            help=(
                "Demonstrates instant zero-downtime fallback to the transparent Non-ML Rule Baseline "
                "without modifying config/project_config.yaml."
            ),
        )
        if simulate_breaker:
            st.warning("Circuit Breaker ACTIVE: Routing inference to Non-ML Rule Baseline.")
        else:
            st.success("ML Pipeline AUTHORIZED (with HITL Review & Safety Abstention active).")

        st.divider()
        st.subheader("Active Policy Thresholds")
        st.metric("Classification Threshold", f"{gov.get('classification_threshold', 0.50):.2f}")
        st.metric(
            "Human Review Band",
            f"{gov.get('human_review_lower_threshold', 0.40):.2f} – {gov.get('human_review_upper_threshold', 0.60):.2f}",
        )
        st.metric("Max Missing Features", f"{gov.get('max_allowed_missing_features', 2)} / {len(feature_cols)}")
        st.metric(
            "Asymmetric Cost Ratio",
            f"FN {config['costs']['cost_false_negative']:.0f}x : FP {config['costs']['cost_false_positive']:.0f}x",
        )

        st.divider()
        st.markdown(
            '<div class="ethical-note"><strong>Ethical Mandate:</strong> Outputs are strictly opt-in, '
            "asset-framed academic support invitations—never automated grades, sanctions, or probation triggers.</div>",
            unsafe_allow_html=True,
        )

    # Instantiate predictor safely for current session
    predictor = StudentRiskPredictor(config)
    if simulate_breaker:
        predictor.circuit_breaker.trip_breaker("Operator simulated emergency fallback via dashboard")

    tab_predict, tab_data, tab_eval, tab_gov = st.tabs(
        [
            "🎯 Student Risk Prediction",
            "📊 Dataset Overview & Analytics",
            "📈 Model Performance & Baseline Comparison",
            "🛡️ Governance, Data Card & Risk Register",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE STUDENT PREDICTION
    # =========================================================================
    with tab_predict:
        st.subheader("Interactive Student Support Triage")
        st.caption(
            "Enter student engagement indicators up to the Week 8 cutoff. Predictions execute directly through "
            "`StudentRiskPredictor.predict_student()` using the trained `model_pipeline.joblib` and governance gates."
        )

        # Initialize preset session state defaults
        defaults = {
            "inp_id": "STU_9001",
            "inp_att": 84.0,
            "inp_exam": 76.0,
            "inp_assign": 88.0,
            "inp_study": 15.0,
            "inp_sess": 2,
            "miss_assign": False,
            "miss_study": False,
            "adv_mode": False,
        }
        for k, v in defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        st.markdown("**Quick Test Profiles:**")
        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        if p_col1.button("On-Track Profile", width="stretch"):
            st.session_state.update(
                {
                    "inp_id": "STU_9001",
                    "inp_att": 94.0,
                    "inp_exam": 86.5,
                    "inp_assign": 98.0,
                    "inp_study": 18.0,
                    "inp_sess": 1,
                    "miss_assign": False,
                    "miss_study": False,
                    "adv_mode": False,
                }
            )
            st.rerun()
        if p_col2.button("At-Risk Profile", width="stretch"):
            st.session_state.update(
                {
                    "inp_id": "STU_9002",
                    "inp_att": 52.0,
                    "inp_exam": 44.0,
                    "inp_assign": 40.0,
                    "inp_study": 4.5,
                    "inp_sess": 0,
                    "miss_assign": False,
                    "miss_study": False,
                    "adv_mode": False,
                }
            )
            st.rerun()
        if p_col3.button("Borderline / Review Profile", width="stretch"):
            st.session_state.update(
                {
                    "inp_id": "STU_9003",
                    "inp_att": 73.5,
                    "inp_exam": 62.0,
                    "inp_assign": 76.0,
                    "inp_study": 12.0,
                    "inp_sess": 3,
                    "miss_assign": False,
                    "miss_study": False,
                    "adv_mode": False,
                }
            )
            st.rerun()
        if p_col4.button("Corrupted Input (Abstain)", width="stretch"):
            st.session_state.update(
                {
                    "inp_id": "STU_9004",
                    "inp_att": 145.0,
                    "inp_exam": -10.0,
                    "inp_assign": 50.0,
                    "inp_study": 10.0,
                    "inp_sess": 2,
                    "miss_assign": True,
                    "miss_study": True,
                    "adv_mode": True,
                }
            )
            st.rerun()

        adv_mode = st.checkbox(
            "Enable out-of-range / missing feature testing (demonstrates Safety Abstention Engine)",
            key="adv_mode",
        )

        # Clamp values when switching back from adversarial mode to slider mode
        if not adv_mode:
            st.session_state["inp_att"] = float(min(max(st.session_state["inp_att"], 0.0), 100.0))
            st.session_state["inp_exam"] = float(min(max(st.session_state["inp_exam"], 0.0), 100.0))
            st.session_state["inp_assign"] = float(min(max(st.session_state["inp_assign"], 0.0), 100.0))
            st.session_state["inp_study"] = float(min(max(st.session_state["inp_study"], 0.0), 60.0))
            st.session_state["inp_sess"] = int(min(max(st.session_state["inp_sess"], 0), 25))

        with st.form("student_prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                student_id = st.text_input("Student ID (excluded from ML features)", key="inp_id")
                if adv_mode:
                    attendance = st.number_input(
                        "Attendance Percentage (Valid: 0–100%)",
                        min_value=-50.0,
                        max_value=200.0,
                        step=0.5,
                        key="inp_att",
                    )
                else:
                    attendance = st.slider(
                        "Attendance Percentage (%)",
                        min_value=0.0,
                        max_value=100.0,
                        step=0.5,
                        key="inp_att",
                    )
            with c2:
                if adv_mode:
                    prev_exam = st.number_input(
                        "Previous Exam Score (Valid: 0–100)",
                        min_value=-50.0,
                        max_value=150.0,
                        step=0.5,
                        key="inp_exam",
                    )
                else:
                    prev_exam = st.slider(
                        "Previous Exam Score",
                        min_value=0.0,
                        max_value=100.0,
                        step=0.5,
                        key="inp_exam",
                    )

                if adv_mode:
                    assign_comp = st.number_input(
                        "Assignment Completion % (Valid: 0–100%)",
                        min_value=-50.0,
                        max_value=150.0,
                        step=0.5,
                        key="inp_assign",
                    )
                    miss_assign = st.checkbox("Mark Assignment Completion as Missing", key="miss_assign")
                else:
                    assign_comp = st.slider(
                        "Assignment Completion (%)",
                        min_value=0.0,
                        max_value=100.0,
                        step=0.5,
                        key="inp_assign",
                    )
                    miss_assign = False
            with c3:
                if adv_mode:
                    study_hours = st.number_input(
                        "Study Hours per Week (Valid: 0–60)",
                        min_value=-20.0,
                        max_value=120.0,
                        step=0.5,
                        key="inp_study",
                    )
                    miss_study = st.checkbox("Mark Study Hours as Missing", key="miss_study")
                else:
                    study_hours = st.slider(
                        "Study Hours per Week",
                        min_value=0.0,
                        max_value=60.0,
                        step=0.5,
                        key="inp_study",
                    )
                    miss_study = False

                if adv_mode:
                    support_sessions = st.number_input(
                        "Support Sessions Attended (Valid: 0–25)",
                        min_value=-5,
                        max_value=50,
                        step=1,
                        key="inp_sess",
                    )
                else:
                    support_sessions = st.slider(
                        "Support Sessions Attended",
                        min_value=0,
                        max_value=25,
                        step=1,
                        key="inp_sess",
                    )

            submitted = st.form_submit_button("Run Academic Risk Assessment", type="primary", width="stretch")

        record = {
            "student_id": student_id or "ANONYMOUS",
            "attendance_percentage": attendance,
            "previous_exam_score": prev_exam,
            "assignment_completion_percentage": None if miss_assign else assign_comp,
            "study_hours_per_week": None if miss_study else study_hours,
            "support_sessions_attended": support_sessions,
        }

        # Always display live result for current record (and re-run immediately on submit)
        _ = submitted
        decision = predictor.predict_student(record)
        rule_pred, rule_rationale = predictor.baseline.predict_record(record)

        res_left, res_right = st.columns([1.35, 1.0])

        with res_left:
            status = decision["status"]
            if status == "ABSTAINED":
                st.markdown(
                    f"""
                    <div class="status-card status-abstain">
                        <div class="status-title">🛑 SAFETY ABSTENTION — Automated Prediction Refused</div>
                        <div><strong>Action:</strong> {decision['recommended_action']}</div>
                        <div style="margin-top:0.35rem;">{decision['rationale']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif status == "COMPLETED_BASELINE_FALLBACK":
                label = "At-Risk (Support Recommended)" if decision["risk_prediction"] == 1 else "On-Track"
                st.markdown(
                    f"""
                    <div class="status-card status-fallback">
                        <div class="status-title">🔁 BASELINE FALLBACK — {label}</div>
                        <div><strong>Model Used:</strong> {decision['model_used']}</div>
                        <div><strong>Action:</strong> {decision['recommended_action']}</div>
                        <div style="margin-top:0.35rem;">{decision['rationale']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif decision["human_review_required"]:
                ml_tag = "At-Risk Signal" if decision["risk_prediction"] == 1 else "On-Track Signal"
                reasons_html = "".join(f"<li>{r}</li>" for r in decision.get("review_reasons", []))
                st.markdown(
                    f"""
                    <div class="status-card status-review">
                        <div class="status-title">🧑‍🏫 HUMAN REVIEW REQUIRED ({ml_tag})</div>
                        <div><strong>Risk Probability:</strong> {decision['risk_probability']:.1%} &bull;
                        <strong>Action:</strong> {decision['recommended_action']}</div>
                        <ul style="margin:0.4rem 0 0 1.2rem;">{reasons_html}</ul>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif decision["risk_prediction"] == 1:
                st.markdown(
                    f"""
                    <div class="status-card status-atrisk">
                        <div class="status-title">⚠️ AT-RISK — Opt-In Academic Support Recommended</div>
                        <div><strong>Risk Probability:</strong> {decision['risk_probability']:.1%} &bull;
                        <strong>Action:</strong> {decision['recommended_action']}</div>
                        <div style="margin-top:0.35rem;">{decision['rationale']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="status-card status-ontrack">
                        <div class="status-title">✅ ON-TRACK — Standard Academic Progress</div>
                        <div><strong>Risk Probability:</strong> {decision['risk_probability']:.1%} &bull;
                        <strong>Action:</strong> {decision['recommended_action']}</div>
                        <div style="margin-top:0.35rem;">{decision['rationale']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Comparison Box: ML vs Non-ML Rule Baseline
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "ML Outcome",
                "Abstained"
                if decision["risk_prediction"] is None
                else ("At-Risk (1)" if decision["risk_prediction"] == 1 else "On-Track (0)"),
            )
            m2.metric(
                "Risk Probability",
                f"{decision['risk_probability']:.1%}" if decision["risk_probability"] is not None else "N/A",
            )
            m3.metric(
                "Non-ML Rule Baseline",
                "At-Risk (1)" if rule_pred == 1 else "On-Track (0)",
            )
            st.caption(f"**Rule Baseline Rationale:** {rule_rationale}")

            # Personalized Asset-Framed Recommendations
            st.markdown("#### Personalized Academic Support Recommendations")
            recs = build_recommendations(record, decision, config)
            for rec in recs:
                st.markdown(
                    f'<div class="rec-item"><strong>{rec["title"]}</strong><br/>{rec["detail"]}</div>',
                    unsafe_allow_html=True,
                )

        with res_right:
            gauge_fig = render_probability_gauge(
                prob=decision.get("risk_probability"),
                threshold=gov.get("classification_threshold", 0.50),
                lower_rev=gov.get("human_review_lower_threshold", 0.40),
                upper_rev=gov.get("human_review_upper_threshold", 0.60),
            )
            st.plotly_chart(gauge_fig, width="stretch")
            st.caption(
                "Green: Low Risk (<40%) | Indigo: Human Review Band (40%–60%) | Amber: Elevated Risk (>60%) | Red Line: Decision Threshold"
            )

            if decision["status"] == "COMPLETED" and predictor.model_pipeline is not None:
                contrib_df = compute_feature_contributions(predictor.model_pipeline, feature_cols, record)
                if contrib_df is not None:
                    fig_contrib = px.bar(
                        contrib_df,
                        x="Log-Odds Contribution",
                        y="Feature",
                        color="Direction",
                        orientation="h",
                        title="Model Feature Contributions (Standardized Log-Odds)",
                        color_discrete_map={
                            "Increases Risk Signal": "#f59e0b",
                            "Protective / On-Track Signal": "#10b981",
                        },
                    )
                    fig_contrib.update_layout(
                        height=300,
                        margin=dict(l=10, r=10, t=45, b=10),
                        legend=dict(orientation="h", yanchor="bottom", y=-0.35),
                    )
                    st.plotly_chart(fig_contrib, width="stretch")

        with st.expander("Inspect Structured JSON Decision Packet"):
            st.json(decision)

    # =========================================================================
    # TAB 2: DATASET OVERVIEW & STUDENT ANALYTICS
    # =========================================================================
    with tab_data:
        st.subheader("Synthetic Student Cohort Overview & Validation Audit")
        validator = DataValidator(config)
        val_report = validator.validate_dataset(df, is_training=True)

        at_risk_count = int((df[target_col] == 1).sum())
        on_track_count = int((df[target_col] == 0).sum())
        prevalence = float(df[target_col].mean())
        total_nulls = sum(v["null_count"] for v in val_report["missingness_summary"].values())

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Students", f"{len(df):,}")
        k2.metric("On-Track (0)", f"{on_track_count:,}", f"{1 - prevalence:.1%}")
        k3.metric("At-Risk (1)", f"{at_risk_count:,}", f"{prevalence:.1%}")
        k4.metric("Schema Validation", "PASSED" if val_report["is_valid"] else "FAILED")
        k5.metric("Total Missing Cells", f"{total_nulls}")

        df_viz = df.copy()
        df_viz["Outcome"] = df_viz[target_col].map({0: "On-Track (0)", 1: "At-Risk (1)"})

        c_left, c_right = st.columns([1.0, 1.4])
        with c_left:
            outcome_counts = df_viz["Outcome"].value_counts().reset_index()
            outcome_counts.columns = ["Outcome", "Count"]
            fig_pie = px.pie(
                outcome_counts,
                names="Outcome",
                values="Count",
                hole=0.52,
                title="Cohort Outcome Distribution (Class Balance)",
                color="Outcome",
                color_discrete_map={"On-Track (0)": "#10b981", "At-Risk (1)": "#f59e0b"},
            )
            fig_pie.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_pie, width="stretch")

        with c_right:
            fig_scatter = px.scatter(
                df_viz,
                x="attendance_percentage",
                y="previous_exam_score",
                color="Outcome",
                hover_data=["student_id", "assignment_completion_percentage", "study_hours_per_week"],
                title="Attendance vs. Previous Exam Score (with Non-ML Rule Thresholds)",
                color_discrete_map={"On-Track (0)": "#10b981", "At-Risk (1)": "#f59e0b"},
                opacity=0.78,
            )
            fig_scatter.add_vline(
                x=config["baseline_rules"]["attendance_threshold"],
                line_dash="dash",
                line_color="#ef4444",
                annotation_text=f"Att < {config['baseline_rules']['attendance_threshold']}%",
            )
            fig_scatter.add_hline(
                y=config["baseline_rules"]["previous_exam_score_threshold"],
                line_dash="dash",
                line_color="#ef4444",
                annotation_text=f"Exam < {config['baseline_rules']['previous_exam_score_threshold']}%",
            )
            fig_scatter.update_layout(height=360, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_scatter, width="stretch")

        f_left, f_right = st.columns([1.2, 1.0])
        with f_left:
            selected_feat = st.selectbox(
                "Explore Feature Distribution by Outcome",
                options=feature_cols,
                format_func=lambda x: FEATURE_LABELS.get(x, x),
            )
            fig_hist = px.histogram(
                df_viz,
                x=selected_feat,
                color="Outcome",
                barmode="overlay",
                marginal="box",
                nbins=28,
                title=f"Distribution of {FEATURE_LABELS.get(selected_feat, selected_feat)}",
                color_discrete_map={"On-Track (0)": "#10b981", "At-Risk (1)": "#f59e0b"},
                opacity=0.72,
            )
            fig_hist.update_layout(height=390, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_hist, width="stretch")

        with f_right:
            corr_cols = feature_cols + [target_col]
            corr_matrix = df[corr_cols].corr().round(3)
            corr_labels = [FEATURE_LABELS.get(c, "Exam Outcome (At-Risk)") for c in corr_cols]
            fig_corr = px.imshow(
                corr_matrix.values,
                x=corr_labels,
                y=corr_labels,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature & Target Correlation Matrix",
            )
            fig_corr.update_layout(height=430, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_corr, width="stretch")

        st.markdown("#### Missingness & Summary Statistics")
        miss_df = pd.DataFrame(
            [
                {
                    "Feature": FEATURE_LABELS.get(feat, feat),
                    "Null Count": stats["null_count"],
                    "Null %": f"{stats['null_percentage']:.2f}%",
                    "Mean": round(float(df[feat].mean()), 2),
                    "Median": round(float(df[feat].median()), 2),
                    "Std Dev": round(float(df[feat].std()), 2),
                    "Min": round(float(df[feat].min()), 2),
                    "Max": round(float(df[feat].max()), 2),
                }
                for feat, stats in val_report["missingness_summary"].items()
            ]
        )
        st.dataframe(miss_df, width="stretch", hide_index=True)

        with st.expander("Explore Cohort Records (Sample Dataset)"):
            outcome_filter = st.multiselect(
                "Filter by Outcome",
                options=["On-Track (0)", "At-Risk (1)"],
                default=["On-Track (0)", "At-Risk (1)"],
            )
            filtered_df = df_viz[df_viz["Outcome"].isin(outcome_filter)]
            st.dataframe(filtered_df, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 3: MODEL PERFORMANCE & ML VS BASELINE COMPARISON
    # =========================================================================
    with tab_eval:
        st.subheader("Empirical Benchmark Results (Held-Out Test Partition)")
        st.caption(
            f"Evaluated on {eval_summary['test_sample_count']} held-out students "
            f"({eval_summary['at_risk_positive_cases']} at-risk cases, {eval_summary['prevalence_rate']:.1%} prevalence) "
            f"using artifacts generated by `src/evaluate_model.py`."
        )

        lr_mod = eval_summary["models"]["logistic_regression"]
        rule_mod = eval_summary["models"]["rule_based_baseline"]
        dummy_mod = eval_summary["models"]["dummy_classifier"]
        lr_m = lr_mod["metrics"]
        rule_m = rule_mod["metrics"]
        dummy_m = dummy_mod["metrics"]

        # Primary ML KPIs
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("ML Accuracy", f"{lr_m['accuracy']:.2%}")
        m2.metric("ML Precision", f"{lr_m['precision']:.2%}", f"{lr_m['precision'] - rule_m['precision']:+.1%} vs Rule")
        m3.metric("ML Recall", f"{lr_m['recall']:.2%}", f"{lr_m['recall'] - rule_m['recall']:+.1%} vs Rule")
        m4.metric("ML F1-Score", f"{lr_m['f1_score']:.2%}", f"{lr_m['f1_score'] - rule_m['f1_score']:+.1%} vs Rule")
        roc_txt = f"{lr_m['roc_auc']:.3f}" if lr_m.get("roc_auc") is not None else "N/A"
        pr_txt = f"{lr_m['pr_auc']:.3f}" if lr_m.get("pr_auc") is not None else "N/A"
        brier_txt = f"{lr_m['brier_score']:.4f}" if lr_m.get("brier_score") is not None else "N/A"
        m5.metric("ROC-AUC / PR-AUC", f"{roc_txt} / {pr_txt}")
        m6.metric("Brier Score", brier_txt)

        # Comparison Bar Charts
        comp_rows = []
        for label, m in [
            ("Dummy Baseline (Majority)", dummy_m),
            ("Non-ML Transparent Rule", rule_m),
            ("Logistic Regression (ML)", lr_m),
        ]:
            for metric_key, metric_label in [
                ("accuracy", "Accuracy"),
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("f1_score", "F1-Score"),
            ]:
                comp_rows.append({"Model": label, "Metric": metric_label, "Score": m[metric_key]})
        comp_df = pd.DataFrame(comp_rows)

        c1, c2 = st.columns(2)
        with c1:
            fig_comp = px.bar(
                comp_df,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                text_auto=".2f",
                title="ML vs. Non-ML Baselines: Core Classification Metrics",
                color_discrete_map={
                    "Dummy Baseline (Majority)": "#94a3b8",
                    "Non-ML Transparent Rule": "#0ea5e9",
                    "Logistic Regression (ML)": "#0f766e",
                },
            )
            fig_comp.update_layout(yaxis_range=[0, 1.08], height=390, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_comp, width="stretch")

        with c2:
            cost_df = pd.DataFrame(
                [
                    {
                        "Model": "Dummy Baseline",
                        "False Positives (1x)": dummy_m["confusion_matrix"]["false_positive"],
                        "False Negatives (5x)": dummy_m["confusion_matrix"]["false_negative"],
                        "Total Weighted Cost": dummy_m["total_cost"],
                    },
                    {
                        "Model": "Non-ML Rule",
                        "False Positives (1x)": rule_m["confusion_matrix"]["false_positive"],
                        "False Negatives (5x)": rule_m["confusion_matrix"]["false_negative"],
                        "Total Weighted Cost": rule_m["total_cost"],
                    },
                    {
                        "Model": "Logistic Regression",
                        "False Positives (1x)": lr_m["confusion_matrix"]["false_positive"],
                        "False Negatives (5x)": lr_m["confusion_matrix"]["false_negative"],
                        "Total Weighted Cost": lr_m["total_cost"],
                    },
                ]
            )
            fig_cost = px.bar(
                cost_df,
                x="Model",
                y=["False Positives (1x)", "False Negatives (5x)", "Total Weighted Cost"],
                barmode="group",
                text_auto=True,
                title="Asymmetric Error Breakdown & Weighted Operational Cost",
            )
            fig_cost.update_layout(height=390, margin=dict(l=15, r=15, t=50, b=15))
            st.plotly_chart(fig_cost, width="stretch")

        # Confusion Matrices
        st.markdown("#### Confusion Matrices (Test Split)")
        cm_cols = st.columns(3)
        with cm_cols[0]:
            st.plotly_chart(
                render_confusion_matrix_figure(lr_m["confusion_matrix"], "Logistic Regression (ML)"),
                width="stretch",
            )
        with cm_cols[1]:
            st.plotly_chart(
                render_confusion_matrix_figure(rule_m["confusion_matrix"], "Non-ML Transparent Rule"),
                width="stretch",
            )
        with cm_cols[2]:
            st.plotly_chart(
                render_confusion_matrix_figure(dummy_m["confusion_matrix"], "Dummy Majority Baseline"),
                width="stretch",
            )

        # Threshold Sensitivity Analysis
        st.markdown("#### Decision Threshold Sensitivity Analysis (Logistic Regression)")
        scan_df = pd.DataFrame(eval_summary["threshold_sensitivity_analysis"])
        t_left, t_right = st.columns([1.3, 1.0])
        with t_left:
            fig_scan = go.Figure()
            fig_scan.add_trace(
                go.Scatter(x=scan_df["threshold"], y=scan_df["precision"], mode="lines+markers", name="Precision")
            )
            fig_scan.add_trace(
                go.Scatter(x=scan_df["threshold"], y=scan_df["recall"], mode="lines+markers", name="Recall")
            )
            fig_scan.add_trace(
                go.Scatter(x=scan_df["threshold"], y=scan_df["f1_score"], mode="lines+markers", name="F1-Score")
            )
            fig_scan.update_layout(
                title="Precision / Recall / F1 Trade-Off Across Classification Thresholds",
                xaxis_title="Classification Threshold",
                yaxis_title="Score",
                yaxis_range=[0, 1.05],
                height=360,
                margin=dict(l=15, r=15, t=50, b=15),
            )
            st.plotly_chart(fig_scan, width="stretch")

        with t_right:
            fig_tcost = px.line(
                scan_df,
                x="threshold",
                y="total_cost",
                markers=True,
                title="Total Weighted Operational Cost by Threshold",
            )
            min_row = scan_df.loc[scan_df["total_cost"].idxmin()]
            fig_tcost.add_annotation(
                x=min_row["threshold"],
                y=min_row["total_cost"],
                text=f"Min Cost: {min_row['total_cost']:.1f} @ {min_row['threshold']:.2f}",
                showarrow=True,
                arrowhead=2,
            )
            fig_tcost.update_layout(
                xaxis_title="Classification Threshold",
                yaxis_title="Total Weighted Cost (5×FN + 1×FP)",
                height=360,
                margin=dict(l=15, r=15, t=50, b=15),
            )
            st.plotly_chart(fig_tcost, width="stretch")

        st.dataframe(scan_df, width="stretch", hide_index=True)

        # Live Fairness & Drift Telemetry on Actual Train/Test Split
        with st.expander("Live Subgroup Fairness & Covariate Drift Telemetry (Computed on Held-Out Split)"):
            split_data = artifacts["split_data"]
            model_pipeline = artifacts["model_pipeline"]
            X_train = split_data["X_train"]
            X_test = split_data["X_test"]
            y_test = split_data["y_test"].values
            y_prob_test = model_pipeline.predict_proba(X_test)[:, 1]
            y_pred_test = (y_prob_test >= gov.get("classification_threshold", 0.50)).astype(int)

            # Audit across attendance-defined engagement cohorts (non-demographic operational segments)
            att_cohorts = np.where(X_test["attendance_percentage"].values < 75.0, 0, 1)
            fairness_audit = SubgroupFairnessAuditor.audit_subgroup_parity(
                y_test,
                y_pred_test,
                att_cohorts,
                group_names=["Lower Attendance (<75%)", "Higher Attendance (>=75%)"],
            )
            drift_detector = DistributionShiftDetector(X_train, alpha=0.01)
            drift_report = drift_detector.check_drift(X_test, features=feature_cols)

            f1, f2 = st.columns(2)
            with f1:
                st.markdown("**Engagement Cohort Parity Check (`SubgroupFairnessAuditor`)**")
                st.json(fairness_audit)
            with f2:
                st.markdown("**Train vs. Test KS-Test Covariate Drift (`DistributionShiftDetector`)**")
                st.json(drift_report)

        # Downloadable Evaluation Reports
        st.markdown("#### Downloadable Evaluation Reports")
        reports_dir = config.get("data", {}).get("reports_dir", "reports")
        md_report = read_text_file(os.path.join(reports_dir, "model_comparison.md"))
        json_report = json.dumps(eval_summary, indent=2)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                label="Download Benchmark Comparison Report (.md)",
                data=md_report,
                file_name="model_comparison.md",
                mime="text/markdown",
                width="stretch",
            )
        with dl2:
            st.download_button(
                label="Download Full Evaluation Metrics (.json)",
                data=json_report,
                file_name="evaluation_summary.json",
                mime="application/json",
                width="stretch",
            )

    # =========================================================================
    # TAB 4: GOVERNANCE, RESPONSIBLE DATA CARD & RISK REGISTER
    # =========================================================================
    with tab_gov:
        st.subheader("Responsible AI Governance, Data Card & Risk Register")

        st.markdown("#### Human-Review Conditions & Safety Rules (Live from `config/project_config.yaml`)")
        g1, g2, g3 = st.columns(3)
        g1.info(
            f"**Human Review Uncertainty Band:**\n\n"
            f"`{gov.get('human_review_lower_threshold', 0.40):.2f} <= P(At-Risk) <= {gov.get('human_review_upper_threshold', 0.60):.2f}`\n\n"
            "Any borderline probability is routed to an academic advisor before outreach."
        )
        g2.info(
            "**Model / Rule Conflict Trigger:**\n\n"
            "If Logistic Regression and the Non-ML Rule Baseline disagree (`Attendance < "
            f"{config['baseline_rules']['attendance_threshold']}%` or `Exam < {config['baseline_rules']['previous_exam_score_threshold']}%`), "
            "human review is mandatory."
        )
        g3.info(
            "**Safe Abstention Rules:**\n\n"
            f"Refuses automated prediction when critical features (`attendance_percentage`, `previous_exam_score`) are missing, "
            f"more than `{gov.get('max_allowed_missing_features', 2)}` features are null, or values violate physical bounds."
        )

        rules_df = pd.DataFrame(
            [
                {
                    "Feature": FEATURE_LABELS.get(feat, feat),
                    "Column": feat,
                    "Min": r["min"],
                    "Max": r["max"],
                    "Critical (Zero Nulls Allowed)": "Yes" if r.get("critical") else "No",
                }
                for feat, r in config.get("validation_rules", {}).items()
            ]
        )
        st.dataframe(rules_df, width="stretch", hide_index=True)

        doc_tab1, doc_tab2, doc_tab3 = st.tabs(
            ["Responsible Data Card", "NIST AI RMF Risk Register", "Human Review & Rollback SOP"]
        )
        with doc_tab1:
            st.markdown(clean_markdown_for_streamlit(read_text_file("docs/responsible_data_card.md")))
        with doc_tab2:
            st.markdown(clean_markdown_for_streamlit(read_text_file("docs/risk_register.md")))
        with doc_tab3:
            st.markdown(clean_markdown_for_streamlit(read_text_file("docs/human_review_and_rollback.md")))


if __name__ == "__main__":
    main()
