"""Streamlit Enterprise Cybersecurity Dashboard for the DPDP Privacy Gateway."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="DPDP Privacy Gateway | Enterprise LLM Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Enterprise Cybersecurity Theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    .cyber-card {
        background: linear-gradient(145deg, #111827, #0f172a);
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
    }
    .cyber-metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .cyber-metric-val {
        font-size: 1.75rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .badge-ok {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
        font-size: 0.82rem;
        font-weight: 600;
    }
    .badge-block {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        font-size: 0.82rem;
        font-weight: 600;
    }
    .badge-warn {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.4);
        font-size: 0.82rem;
        font-weight: 600;
    }
    .pane-box {
        background-color: #0f172a;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px;
        min-height: 260px;
        white-space: pre-wrap;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.85rem;
        color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str, params: Dict[str, Any] = None) -> Any:
    resp = requests.get(f"{BACKEND_URL}{path}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: Dict[str, Any] = None) -> requests.Response:
    return requests.post(f"{BACKEND_URL}{path}", json=payload or {}, timeout=60)


def api_put(path: str, payload: Dict[str, Any]) -> requests.Response:
    return requests.put(f"{BACKEND_URL}{path}", json=payload, timeout=30)


def load_sample_documents() -> List[Dict[str, Any]]:
    path = Path("data/synthetic_dataset.json")
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


# ---------------------------------------------------------------------------
# Sidebar Navigation & Health Status
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🛡️ DPDP Privacy Gateway")
st.sidebar.caption("MineArena PS-02 • Enterprise LLM Security")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Privacy Gateway",
        "Audit Logs",
        "Privacy Policies",
        "Testing & Metrics",
    ],
)

health_data: Dict[str, Any] = {}
backend_online = False
try:
    health_data = api_get("/api/health")
    backend_online = True
except Exception as exc:
    st.sidebar.error(f"Backend offline ({BACKEND_URL}): {exc}")

if backend_online:
    st.sidebar.markdown("---")
    st.sidebar.markdown("**System Telemetry**")
    if health_data.get("spacy_available"):
        st.sidebar.success("Local NER: spaCy + Presidio Active")
    else:
        st.sidebar.warning("Local NER: Regex Fallback (install en_core_web_sm)")

    if health_data.get("gemini_configured"):
        st.sidebar.success("Gemini SDK: Configured")
    else:
        st.sidebar.warning("Gemini SDK: GEMINI_API_KEY not set")


# ---------------------------------------------------------------------------
# A. Dashboard
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.title("🛡️ Enterprise LLM Privacy Gateway — Overview")
    st.caption(
        "DPDP-Ready local PII detection, purpose-based policy enforcement, "
        "leakage verification, and local reinsertion."
    )

    if not backend_online:
        st.error("FastAPI backend is not reachable. Start it with `uvicorn backend.main:app --port 8000`.")
        st.stop()

    metrics_resp = api_get("/api/metrics")
    live = metrics_resp.get("live_gateway", {})

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    cards = [
        (c1, "Total Requests", live.get("total_requests", 0)),
        (c2, "PII Entities Detected", live.get("total_entities_detected", 0)),
        (c3, "Masked Entities", live.get("total_entities_masked", 0)),
        (c4, "Blocked Requests", live.get("blocked_requests", 0)),
        (c5, "PII Leakage Count", live.get("total_leakage_count", 0)),
        (c6, "Avg Latency (ms)", live.get("avg_latency_ms", 0.0)),
    ]
    for col, label, val in cards:
        with col:
            st.markdown(
                f'<div class="cyber-card">'
                f'<div class="cyber-metric-label">{label}</div>'
                f'<div class="cyber-metric-val">{val}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("### Pipeline Architecture")
    st.info(
        "**Input** → **Local Detect (Presidio + spaCy + Indian Regex)** → "
        "**Classify** → **Purpose Policy Check** → **Mask / Format-Preserving Tokenize** → "
        "**Leakage Gate** → **Gemini (`google-genai`)** → **Local Reinsertion** → **Zero-PII Audit Log**"
    )

    audit_resp = api_get("/api/audit", params={"limit": 10})
    logs = audit_resp.get("logs", [])
    st.markdown("### Recent Gateway Activity (Zero-PII)")
    if logs:
        df = pd.DataFrame(logs)[
            [
                "request_id",
                "timestamp",
                "document_type",
                "purpose",
                "status",
                "entities_detected",
                "entities_masked",
                "leakage_count",
                "latency_ms",
            ]
        ]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No gateway requests processed yet. Open the **Privacy Gateway** tab to test a document.")


# ---------------------------------------------------------------------------
# B & C. Privacy Gateway + Three Side-by-Side Outputs
# ---------------------------------------------------------------------------
elif page == "Privacy Gateway":
    st.title("🔐 Privacy Gateway")
    st.caption("Sanitize enterprise documents locally before invoking Gemini.")

    if not backend_online:
        st.error("FastAPI backend is not reachable.")
        st.stop()

    samples = load_sample_documents()
    sample_options = ["Custom Input"] + [
        f"{s['id']} — {s['document_type']}" for s in samples[:12]
    ]
    selected_sample = st.selectbox("Load Synthetic Sample Document", sample_options)

    default_text = (
        "Applicant Name: Aarav Sharma\n"
        "Residential Address: Flat 402, Lotus Residency, Indiranagar, Bengaluru, Karnataka 560038\n"
        "Aadhaar Number: 2345 6789 0123\n"
        "PAN: ABCDE1234F\n"
        "GSTIN: 29ABCDE1234F1Z5\n"
        "Mobile: +91-98765-43210 | Email: aarav.sharma@example.in\n"
        "Aarav Sharma is applying for an MSME working capital loan of INR 15,00,000."
    )
    default_doc_type = "Loan Application"

    if selected_sample != "Custom Input":
        idx = sample_options.index(selected_sample) - 1
        default_text = samples[idx]["text"]
        default_doc_type = samples[idx]["document_type"]

    col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
    doc_types = [
        "Loan Application",
        "KYC Document",
        "Customer Support Ticket",
        "Insurance Claim",
        "Other",
    ]
    doc_idx = doc_types.index(default_doc_type) if default_doc_type in doc_types else 0

    with col_cfg1:
        document_type = st.selectbox("Document Type", doc_types, index=doc_idx)
    with col_cfg2:
        purpose = st.selectbox(
            "Processing Purpose",
            health_data.get(
                "supported_purposes",
                [
                    "Loan processing",
                    "KYC verification",
                    "Customer support",
                    "Insurance claims",
                    "Marketing",
                ],
            ),
        )
    with col_cfg3:
        task = st.selectbox("LLM Task", ["Summarize", "Extract"])
    with col_cfg4:
        mode_label = st.selectbox(
            "Masking Mode",
            ["Typed Placeholders (<PERSON_1>)", "Format-Preserving Tokenization"],
        )
        masking_mode = (
            "format_preserving"
            if mode_label.startswith("Format-Preserving")
            else "placeholder"
        )

    input_text = st.text_area("Enterprise Document Input", value=default_text, height=180)

    if st.button("🚀 Process Through Privacy Gateway", type="primary", use_container_width=True):
        if not input_text.strip():
            st.warning("Please enter document text to process.")
        else:
            with st.spinner("Running local PII detection, policy check, masking, and Gemini..."):
                resp = api_post(
                    "/api/process",
                    {
                        "text": input_text,
                        "document_type": document_type,
                        "purpose": purpose,
                        "task": task,
                        "masking_mode": masking_mode,
                    },
                )
                data = resp.json()

            status = data.get("status", "UNKNOWN")

            # Status Banners
            if status == "BLOCKED_BY_POLICY":
                st.error(
                    f"⛔ **POLICY-BLOCKED ({purpose})**: {data.get('blocked_reason')}"
                )
            elif status == "BLOCKED_LEAKAGE":
                st.error(
                    f"🚨 **LEAKAGE GATE BLOCKED**: {data.get('blocked_reason')}"
                )
            elif status == "LLM_ERROR":
                st.warning(
                    f"⚠️ **Gemini Unavailable**: {data.get('error')} — "
                    "Local detection, masking, and leakage verification succeeded."
                )
            elif status == "SUCCESS":
                st.success(
                    f"✅ **Gateway Pipeline Complete** • Provider: `{data.get('llm_provider')}` • "
                    f"Latency: `{data.get('latency_ms')} ms`"
                )

            # Security & Mapping Telemetry Row
            st.markdown("### Security Verification & Mapping Status")
            m1, m2, m3, m4 = st.columns(4)
            sec = data.get("security_verification", {})
            map_status = data.get("placeholder_mapping_status", {})
            reins = data.get("reinsertion_status", {})

            with m1:
                st.markdown("**Detected Entity Types**")
                types = data.get("detected_entity_types", [])
                st.write(", ".join(f"`{t}`" for t in types) if types else "None")
            with m2:
                st.markdown("**Placeholder Mapping Status**")
                st.write(
                    f"Mode: `{map_status.get('mode', masking_mode)}` • "
                    f"Tokens: `{map_status.get('total_placeholders', 0)}`"
                )
                if map_status.get("placeholders"):
                    st.caption(", ".join(map_status["placeholders"]))
            with m3:
                st.markdown("**Leakage Verification**")
                if sec.get("passed", False):
                    st.markdown('<span class="badge-ok">VERIFIED: 0 LEAKAGE</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="badge-block">LEAKAGE DETECTED</span>', unsafe_allow_html=True)
            with m4:
                st.markdown("**Local Reinsertion**")
                acc = reins.get("accuracy", 0.0)
                st.write(f"Accuracy: `{acc * 100:.1f}%`")
                if reins.get("missing_placeholders"):
                    st.caption(f"Dropped by LLM: {', '.join(reins['missing_placeholders'])}")

            # Three Side-by-Side Output Sections
            st.markdown("### Gateway Inspection (Side-by-Side)")
            col_left, col_mid, col_right = st.columns(3)

            with col_left:
                st.markdown("#### 1. Original Input (Local Only)")
                st.markdown(
                    f'<div class="pane-box">{data.get("original_text", input_text)}</div>',
                    unsafe_allow_html=True,
                )

            with col_mid:
                st.markdown("#### 2. Exact Sanitized Outbound Payload")
                outbound = data.get("outbound_payload") or data.get("sanitized_text", "")
                st.markdown(
                    f'<div class="pane-box">{outbound}</div>',
                    unsafe_allow_html=True,
                )

            with col_right:
                st.markdown("#### 3. Final Gemini Response (Reinserted)")
                final_out = data.get("final_response") or data.get("error") or data.get("blocked_reason", "")
                st.markdown(
                    f'<div class="pane-box">{final_out}</div>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# D. Audit Logs
# ---------------------------------------------------------------------------
elif page == "Audit Logs":
    st.title("📜 Zero-PII Audit Logs")
    st.caption(
        "Immutable compliance trail stored in SQLite. "
        "Original documents and PII mappings are NEVER persisted."
    )

    if not backend_online:
        st.error("FastAPI backend is not reachable.")
        st.stop()

    limit = st.slider("Records to display", 10, 200, 50)
    audit_resp = api_get("/api/audit", params={"limit": limit})
    logs = audit_resp.get("logs", [])

    if not logs:
        st.info("No audit records found yet.")
    else:
        df = pd.DataFrame(logs)
        display_cols = [
            "request_id",
            "timestamp",
            "purpose",
            "document_type",
            "status",
            "entity_types",
            "llm_provider",
            "leakage_count",
            "latency_ms",
            "sanitized_payload",
        ]
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

        with st.expander("Inspect Latest Sanitized Outbound Payload"):
            latest = logs[0]
            st.write(f"**Request ID:** `{latest['request_id']}` | **Timestamp:** `{latest['timestamp']}`")
            st.write(f"**Entity Types:** `{', '.join(latest['entity_types'])}` | **Provider:** `{latest['llm_provider']}`")
            st.code(latest["sanitized_payload"], language="text")


# ---------------------------------------------------------------------------
# E. Privacy Policies
# ---------------------------------------------------------------------------
elif page == "Privacy Policies":
    st.title("⚖️ Purpose-Based DPDP Privacy Policies")
    st.caption(
        "Configure per-entity actions (`mask`, `redact`, `block`, `allow`) for each enterprise processing purpose."
    )

    if not backend_online:
        st.error("FastAPI backend is not reachable.")
        st.stop()

    pol_data = api_get("/api/policies")
    purposes = pol_data.get("purposes", [])
    entity_types = pol_data.get("entity_types", [])
    policies = pol_data.get("policies", {})

    selected_purpose = st.selectbox("Select Processing Purpose", purposes)
    current_rules = policies.get(selected_purpose, {})

    actions = ["mask", "redact", "block", "allow"]
    updated_rules: Dict[str, str] = {}

    st.markdown(f"#### Rules for `{selected_purpose}`")
    cols = st.columns(3)
    for idx, ent in enumerate(entity_types):
        with cols[idx % 3]:
            cur = current_rules.get(ent, "mask")
            updated_rules[ent] = st.selectbox(
                ent,
                actions,
                index=actions.index(cur) if cur in actions else 0,
                key=f"pol_{selected_purpose}_{ent}",
            )

    b1, b2 = st.columns([1, 1])
    with b1:
        if st.button("💾 Save Policy Changes", type="primary", use_container_width=True):
            res = api_put(f"/api/policies/{selected_purpose}", {"rules": updated_rules})
            if res.status_code == 200:
                st.success(f"Updated policy for '{selected_purpose}'.")
            else:
                st.error(f"Failed to update policy: {res.text}")
    with b2:
        if st.button("🔄 Reset All Policies to DPDP Defaults", use_container_width=True):
            res = api_post("/api/policies/reset")
            if res.status_code == 200:
                st.success("All policies reset to defaults.")
                st.rerun()


# ---------------------------------------------------------------------------
# F. Testing & Metrics
# ---------------------------------------------------------------------------
elif page == "Testing & Metrics":
    st.title("📊 Evaluation Metrics & Security Benchmark")
    st.caption("Evaluated locally against the 50-document labeled synthetic Indian dataset.")

    if not backend_online:
        st.error("FastAPI backend is not reachable.")
        st.stop()

    refresh = st.button("🔄 Re-run Synthetic Dataset Evaluation", type="primary")
    metrics_data = api_get("/api/metrics", params={"refresh_eval": str(refresh).lower()})
    ev = metrics_data.get("evaluation", {})

    if not ev.get("dataset_found"):
        st.error(ev.get("error", "Dataset not found."))
        st.stop()

    c1, c2, c3, c4, c5 = st.columns(5)
    summary_cards = [
        (c1, "Overall Precision", f"{ev.get('overall_precision', 0)*100:.2f}%"),
        (c2, "Overall Recall", f"{ev.get('overall_recall', 0)*100:.2f}%"),
        (c3, "Reinsertion Accuracy", f"{ev.get('reinsertion_accuracy', 0)*100:.2f}%"),
        (c4, "PII Leakage Count", ev.get("pii_leakage_count", 0)),
        (c5, "Avg Gateway Latency", f"{ev.get('avg_gateway_latency_ms', 0)} ms"),
    ]
    for col, label, val in summary_cards:
        with col:
            st.markdown(
                f'<div class="cyber-card">'
                f'<div class="cyber-metric-label">{label}</div>'
                f'<div class="cyber-metric-val">{val}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown(f"### Per-Entity Detection Performance ({ev.get('documents_evaluated', 0)} Synthetic Documents)")
    per_ent = ev.get("per_entity", {})
    rows = []
    for ent_type, stats in per_ent.items():
        rows.append(
            {
                "Entity Type": ent_type,
                "TP": stats["tp"],
                "FP": stats["fp"],
                "FN": stats["fn"],
                "Precision": stats["precision"],
                "Recall": stats["recall"],
                "F1 Score": stats["f1"],
            }
        )
    df_metrics = pd.DataFrame(rows)
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    st.bar_chart(df_metrics.set_index("Entity Type")[["Precision", "Recall", "F1 Score"]])
