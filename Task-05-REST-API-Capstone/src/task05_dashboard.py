"""
Interactive Streamlit Page for Task 05: Real-Time ML Inference REST API & Capstone.

Connects to the running FastAPI microservice (`GET /health`, `GET /model/info`,
`POST /predict`, `POST /predict/batch`) and presents the full 5-Task Capstone summary.
"""

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import plotly.express as px
import streamlit as st

from src.api_config import TASK05_ROOT, load_api_config, register_task05_packages

register_task05_packages()


def _http_json(url: str, method: str = "GET", payload: Any = None, timeout: float = 5.0) -> Tuple[int, Any]:
    """Perform lightweight HTTP JSON request to the FastAPI backend."""
    data_bytes = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data_bytes = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"detail": body}
        return int(exc.code), parsed
    except Exception as exc:
        return 0, {"detail": f"Could not reach FastAPI server at {url}: {exc}"}


def render_task05_page() -> None:
    """Render Task 05 REST API Client & Capstone Summary inside Streamlit."""
    cfg = load_api_config()
    default_url = f"http://{cfg['service']['host']}:{cfg['service']['port']}"

    st.markdown(
        """
        <div class="hero-banner">
            <h1>🚀 Task 05: Real-Time ML Inference REST API &amp; EduRisk-AI Capstone</h1>
            <p>
                FastAPI Microservice (<code>/health</code>, <code>/model/info</code>, <code>/predict</code>, <code>/predict/batch</code>)
                &bull; Serving Task 03 Champion Pipeline &bull; Dockerized Non-Root Deployment &amp; 5-Task Capstone
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.divider()
        st.subheader("Task 05 FastAPI Connection")
        api_base_url = st.text_input("FastAPI Base URL", value=default_url).rstrip("/")
        st.caption(f"Swagger Docs: {api_base_url}/docs")

    status_code, health_data = _http_json(f"{api_base_url}/health", method="GET")
    if status_code == 200 and health_data.get("model_loaded"):
        st.success(
            f"Connected to FastAPI (`{health_data['status']}`) | "
            f"Champion: **{health_data['champion_model']}** | Version: `{health_data['model_version']}`"
        )
    elif status_code == 200:
        st.warning(f"FastAPI reachable (`{health_data['status']}`), but model is not loaded: {health_data.get('message')}")
    else:
        st.error(
            f"FastAPI server not reachable at `{api_base_url}`. Start it via:\n"
            "`cd Task-05-REST-API-Capstone; ..\\.venv\\Scripts\\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000`"
        )

    tab_single, tab_batch, tab_info, tab_capstone = st.tabs(
        [
            "⚡ Live POST /predict",
            "📦 Batch POST /predict/batch",
            "🔍 GET /model/info & Swagger",
            "🎓 5-Task Capstone Report",
        ]
    )

    # -------------------------------------------------------------------------
    # SUB-TAB 1: SINGLE PREDICTION VIA REST API
    # -------------------------------------------------------------------------
    with tab_single:
        st.subheader("Real-Time Inference via `POST /predict`")
        with st.form("task05_api_predict_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                app_id = st.text_input("Applicant ID", value="APP_5001")
                checking = st.selectbox("Checking Status", ["<0", "0<=X<200", ">=200", "no checking"])
                duration = st.number_input("Duration (months)", min_value=1.0, max_value=120.0, value=24.0)
                amount = st.number_input("Credit Amount", min_value=100.0, max_value=100000.0, value=3250.0)
                age = st.number_input("Age", min_value=18.0, max_value=100.0, value=32.0)
            with c2:
                history = st.selectbox(
                    "Credit History",
                    ["existing paid", "critical/other existing credit", "delayed previously", "all paid", "no credits/all paid"],
                )
                purpose = st.selectbox(
                    "Purpose",
                    ["radio/tv", "new car", "furniture/equipment", "used car", "business", "education", "repairs", "unseen_demo_purpose"],
                )
                savings = st.selectbox("Savings Status", ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"])
                employment = st.selectbox("Employment", ["1<=X<4", ">=7", "4<=X<7", "<1", "unemployed"])
                installment = st.slider("Installment Commitment", 1.0, 4.0, 3.0, step=1.0)
            with c3:
                housing = st.selectbox("Housing", ["own", "rent", "for free"])
                job = st.selectbox("Job", ["skilled", "unskilled resident", "high qualif/self emp/mgmt", "unemp/unskilled non res"])
                personal_status = st.selectbox("Personal Status", ["male single", "female div/dep/mar", "male mar/wid", "male div/sep"])
                other_parties = st.selectbox("Other Parties", ["none", "guarantor", "co applicant"])
                miss_opt = st.checkbox("Simulate Missing Optional Fields (employment & credit_amount = null)")

            call_api = st.form_submit_button("Send POST /predict Request", type="primary", width="stretch")

        if call_api:
            payload = {
                "applicant_id": app_id or None,
                "checking_status": checking,
                "duration": float(duration),
                "credit_history": history,
                "purpose": purpose,
                "credit_amount": None if miss_opt else float(amount),
                "savings_status": savings,
                "employment": None if miss_opt else employment,
                "installment_commitment": float(installment),
                "personal_status": personal_status,
                "other_parties": other_parties,
                "residence_since": 2.0,
                "property_magnitude": "car",
                "age": float(age),
                "other_payment_plans": "none",
                "housing": housing,
                "existing_credits": 1.0,
                "job": job,
                "num_dependents": 1.0,
                "own_telephone": "yes",
                "foreign_worker": "yes",
            }
            code, res = _http_json(f"{api_base_url}/predict", method="POST", payload=payload)
            if code == 200:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("HTTP / Class", f"{code} | {res['predicted_label']}")
                m2.metric("Confidence", f"{res['confidence']:.1%}")
                m3.metric("Human Review", "REQUIRED" if res["human_review_required"] else "Not Required")
                m4.metric("API Latency", f"{res['latency_ms']:.2f} ms")

                prob_df = pd.DataFrame(
                    [
                        {"Outcome": "Low Risk (0)", "Probability": res["probabilities"]["low_risk"]},
                        {"Outcome": "High Risk (1)", "Probability": res["probabilities"]["high_risk"]},
                    ]
                )
                fig_p = px.bar(
                    prob_df,
                    x="Outcome",
                    y="Probability",
                    color="Outcome",
                    text_auto=".1%",
                    title="Live API Prediction Probabilities",
                    color_discrete_map={"Low Risk (0)": "#10b981", "High Risk (1)": "#f59e0b"},
                )
                fig_p.update_layout(yaxis_range=[0, 1.05], height=300, showlegend=False)
                st.plotly_chart(fig_p, width="stretch")
                st.info(f"**Human-Review Rationale:** {res['human_review_reason']}")
                with st.expander("Raw JSON Response from FastAPI"):
                    st.json(res)
            else:
                st.error(f"API returned HTTP {code}: {res}")

    # -------------------------------------------------------------------------
    # SUB-TAB 2: BATCH INFERENCE VIA REST API
    # -------------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Scoring via `POST /predict/batch`")
        default_batch = {
            "records": [
                {
                    "applicant_id": "BATCH_01",
                    "checking_status": "no checking",
                    "duration": 12.0,
                    "credit_history": "critical/other existing credit",
                    "purpose": "radio/tv",
                    "credit_amount": 1500.0,
                    "savings_status": ">=1000",
                    "employment": ">=7",
                    "installment_commitment": 2.0,
                    "personal_status": "male single",
                    "other_parties": "none",
                    "residence_since": 4.0,
                    "property_magnitude": "real estate",
                    "age": 46.0,
                    "other_payment_plans": "none",
                    "housing": "own",
                    "existing_credits": 2.0,
                    "job": "skilled",
                    "num_dependents": 1.0,
                    "own_telephone": "yes",
                    "foreign_worker": "yes",
                },
                {
                    "applicant_id": "BATCH_02",
                    "checking_status": "<0",
                    "duration": 48.0,
                    "credit_history": "delayed previously",
                    "purpose": "new car",
                    "credit_amount": None,
                    "savings_status": "<100",
                    "employment": None,
                    "installment_commitment": 4.0,
                    "personal_status": "male single",
                    "other_parties": "none",
                    "residence_since": 1.0,
                    "property_magnitude": "no known property",
                    "age": 23.0,
                    "other_payment_plans": "bank",
                    "housing": "rent",
                    "existing_credits": 1.0,
                    "job": "unskilled resident",
                    "num_dependents": 1.0,
                    "own_telephone": "none",
                    "foreign_worker": "yes",
                },
            ]
        }
        batch_text = st.text_area("Batch JSON Payload", value=json.dumps(default_batch, indent=2), height=260)
        if st.button("Send POST /predict/batch Request", type="primary"):
            try:
                parsed_batch = json.loads(batch_text)
                code, res = _http_json(f"{api_base_url}/predict/batch", method="POST", payload=parsed_batch)
                if code == 200:
                    st.success(
                        f"Scored {res['count']} records in {res['total_latency_ms']:.2f} ms | "
                        f"Human Review Flagged: {res['human_review_flagged_count']}"
                    )
                    rows = [
                        {
                            "applicant_id": p["applicant_id"],
                            "predicted_label": p["predicted_label"],
                            "P(low_risk)": p["probabilities"]["low_risk"],
                            "P(high_risk)": p["probabilities"]["high_risk"],
                            "confidence": p["confidence"],
                            "human_review_required": p["human_review_required"],
                            "imputed_fields": p["missing_features_imputed"],
                        }
                        for p in res["predictions"]
                    ]
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                else:
                    st.error(f"Batch API returned HTTP {code}: {res}")
            except json.JSONDecodeError as exc:
                st.error(f"Invalid JSON syntax: {exc}")

    # -------------------------------------------------------------------------
    # SUB-TAB 3: MODEL INFO & SWAGGER
    # -------------------------------------------------------------------------
    with tab_info:
        st.subheader("Active Model Metadata (`GET /model/info`)")
        code, info_data = _http_json(f"{api_base_url}/model/info", method="GET")
        if code == 200:
            st.json(info_data)
        else:
            st.warning(f"HTTP {code}: {info_data}")

        st.markdown(
            f"- **Interactive Swagger UI:** [{api_base_url}/docs]({api_base_url}/docs)\n"
            f"- **ReDoc UI:** [{api_base_url}/redoc]({api_base_url}/redoc)\n"
            f"- **OpenAPI Schema:** [{api_base_url}/openapi.json]({api_base_url}/openapi.json)"
        )

    # -------------------------------------------------------------------------
    # SUB-TAB 4: CAPSTONE REPORT
    # -------------------------------------------------------------------------
    with tab_capstone:
        report_path = Path(TASK05_ROOT) / "docs" / "CAPSTONE_REPORT.md"
        if report_path.exists():
            st.markdown(report_path.read_text(encoding="utf-8"))
        else:
            st.info("Capstone report not found.")
