"""
app.py  —  Healthcare Risk Scoring & Fairness Audit Agent
TCS AI Fridays Hackathon

Pages:
  🏠 Patient Intake   — Input / batch / synthetic data
  📄 Clinical KB      — Upload knowledge base documents
  🤖 Risk & Audit     — RAG pipeline → summary → risk score → fairness audit
  💬 Care Pathway Chat — Ask follow-up questions grounded in patient context
  📊 Dashboard        — Comprehensive analytics with 8+ Plotly charts
  ⚙️ Settings          — API health, audit log, config
"""
import json, uuid, logging
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from utils.auth import require_auth, logout
from utils.export import to_markdown, to_pdf
from db.metadata_store import (
    init_db, save_patient, save_summary, get_summary, get_patient,
    list_patients, get_dashboard_stats, log_audit,
    save_chat_message, get_chat_history,
    save_email_draft, get_email_draft,
    save_risk_score, get_risk_score, get_all_risk_scores,
    save_fairness_audit, get_latest_fairness_audit,
)
from db.vector_store import (
    upsert_patient, upsert_kb_doc, collection_stats,
)
from pipeline.ingestor import ingest_patient, ingest_batch
from pipeline.synthetic_data import generate_dataset
from pipeline.fairness_engine import run_fairness_audit
from ai.rag_engine import (
    summarize_patient, generate_email_draft as gen_email,
    chatbot_respond, generate_fairness_explanation,
)
from ai.tcs_client import ping_tcs_api
from utils.risk_calculator import compute_risk_score, generate_triage_recommendation
from kb.clinical_kb import get_all_docs

logging.basicConfig(level=logging.INFO)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HealthScore AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""<style>
[data-testid="stSidebar"] {min-width:230px; background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);}
[data-testid="stSidebar"] * {color: #e0e0e0 !important;}
[data-testid="stSidebar"] .stRadio label {font-size: 0.95rem;}
[data-testid="stSidebar"] .stRadio label:hover {color: #fff !important;}
.sev-critical{color:#dc3545;font-weight:700}
.sev-high{color:#fd7e14;font-weight:700}
.sev-moderate{color:#e6b800;font-weight:600}
.sev-low{color:#198754;font-weight:600}
.conf-high{color:#198754;font-weight:600}
.conf-med{color:#fd7e14;font-weight:600}
.conf-low{color:#dc3545;font-weight:600}
.grounded-badge{background:#d1e7dd;color:#0a3622;padding:3px 14px;border-radius:20px;font-size:.82rem}
.ungrounded-badge{background:#f8d7da;color:#58151c;padding:3px 14px;border-radius:20px;font-size:.82rem}
.flag-box{background:#fff3cd;border-left:4px solid #ffc107;padding:6px 14px;border-radius:0;font-size:.85rem;margin:3px 0}
.kb-ref{background:#e8f4fd;border-left:4px solid #6c63ff;padding:6px 14px;border-radius:0;font-size:.82rem;margin:3px 0}
.metric-card{background:#fff;border-radius:12px;padding:18px 20px;box-shadow:0 2px 12px rgba(0,0,0,0.06);margin:4px 0}
.metric-card-purple{border-left:5px solid #6c63ff;border-radius:0}
.metric-card-green{border-left:5px solid #198754;border-radius:0}
.metric-card-red{border-left:5px solid #dc3545;border-radius:0}
.metric-card-blue{border-left:5px solid #0d6efd;border-radius:0}
.metric-card-orange{border-left:5px solid #fd7e14;border-radius:0}
.chat-user{background:#e8f4fd;border-radius:12px 12px 2px 12px;padding:10px 16px;margin:5px 0;max-width:80%;margin-left:auto}
.chat-bot{background:#f8f9fa;border-radius:12px 12px 12px 2px;padding:10px 16px;margin:5px 0;max-width:85%;border-left:3px solid #6c63ff}
.risk-low{color:#198754;font-weight:700;font-size:1.3rem}
.risk-moderate{color:#fd7e14;font-weight:700;font-size:1.3rem}
.risk-high{color:#dc3545;font-weight:700;font-size:1.3rem}
.risk-critical{color:#7b2d26;font-weight:700;font-size:1.3rem}
div[data-testid="stMetric"] {background: #fff; padding: 12px 16px; border-radius: 10px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05);}
</style>""", unsafe_allow_html=True)

# ── Init DB ────────────────────────────────────────────────────────────────────
@st.cache_resource
def startup():
    init_db()
    return True
startup()

# ── Auth ───────────────────────────────────────────────────────────────────────
if not require_auth():
    st.stop()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🏥 HealthScore AI")
    st.caption(f"👤 Dr. {st.session_state.get('username', 'user').title()}")
    st.divider()
    page = st.radio("", [
        "🏠 Patient Intake",
        "📄 Clinical KB",
        "🤖 Risk & Audit",
        "💬 Care Chat",
        "📊 Dashboard",
        "⚙️ Settings",
    ], label_visibility="collapsed")
    st.divider()
    vs = collection_stats()
    dbs = get_dashboard_stats()
    st.caption(f"📁 Patients: **{dbs['total_patients']}**")
    st.caption(f"📝 Scored: **{dbs['scored']}**")
    st.caption(f"🧠 Patient vectors: **{vs['patient_chunks']}**")
    st.caption(f"📚 KB vectors: **{vs['kb_chunks']}**")
    st.divider()
    if st.button("🚪 Sign Out", use_container_width=True):
        logout()

# ══════════════════════════════════════════════════════════════════════════════
# 🏠  PATIENT INTAKE
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Patient Intake":
    st.title("🏠 Patient Intake & Records")
    st.markdown("Enter patient data, upload a batch file, or generate synthetic demo data.")

    tab_single, tab_batch, tab_synthetic = st.tabs(
        ["🎫 New Patient", "📦 Batch Upload", "🧪 Synthetic Data"]
    )

    with tab_single:
        st.subheader("New Patient Record")
        with st.form("patient_form", clear_on_submit=False):
            c1, c2, c3 = st.columns(3)
            pid = c1.text_input("Patient ID", placeholder="PT-10100")
            fname = c2.text_input("First Name", placeholder="John")
            lname = c3.text_input("Last Name", placeholder="Smith")
            c4, c5, c6 = st.columns(3)
            age = c4.number_input("Age", min_value=0, max_value=150, value=55)
            gender = c5.selectbox("Gender", ["Male", "Female", "Non-Binary"])
            race = c6.selectbox("Race/Ethnicity", ["White", "Black", "Hispanic", "Asian",
                                                    "Native American", "Pacific Islander"])
            c7, c8, c9 = st.columns(3)
            insurance = c7.selectbox("Insurance", ["Private", "Medicare", "Medicaid", "Uninsured"])
            income = c8.selectbox("Income", ["<$25k", "$25k-$50k", "$50k-$75k", "$75k-$100k", ">$100k"])
            dept = c9.selectbox("Department", ["primary-care", "cardiology", "endocrinology",
                                                "pulmonology", "nephrology", "emergency",
                                                "psychiatry", "oncology"])
            conditions_str = st.text_area("Conditions (one per line)", height=80,
                                          placeholder="Type 2 Diabetes\nEssential Hypertension")
            meds_str = st.text_area("Current Medications (one per line)", height=60,
                                     placeholder="Metformin 500mg BID\nLisinopril 10mg QD")
            embed = st.checkbox("Embed into RAG knowledge base", value=True)
            submit = st.form_submit_button("💾 Ingest & Process", type="primary",
                                           use_container_width=True)

        if submit:
            if not all([pid, fname, lname]):
                st.error("Patient ID, First Name, and Last Name are required.")
            else:
                with st.spinner("Running ingestion pipeline..."):
                    try:
                        conditions = []
                        for line in conditions_str.strip().split("\n"):
                            line = line.strip()
                            if line:
                                conditions.append({"name": line, "icd_code": "", "chronic": True})
                        meds = [m.strip() for m in meds_str.strip().split("\n") if m.strip()]
                        raw = {
                            "patient_id": pid, "first_name": fname, "last_name": lname,
                            "age": age, "gender": gender, "race_ethnicity": race,
                            "insurance_type": insurance, "income_bracket": income,
                            "department": dept, "conditions": conditions,
                            "current_medications": meds, "date_of_birth": "",
                            "vitals": {}, "lab_results": [], "visit_history": [],
                            "social_determinants": {}, "family_history": [], "allergies": [],
                            "smoking_status": "Never", "alcohol_use": "None",
                            "registered_at": datetime.now().isoformat(),
                            "tags": [], "primary_provider": "",
                        }
                        patient = ingest_patient(raw)
                        save_patient(patient)
                        if embed:
                            upsert_patient(patient)
                        log_audit("patient_intake", pid, f"dept={dept}")
                        st.success(f"✅ **{pid}** ingested successfully!")
                        st.metric("Chunks created", len(patient.get("chunks", [])))
                    except Exception as ex:
                        st.error(f"Ingestion failed: {ex}")

    with tab_batch:
        st.subheader("Batch Upload (JSON)")
        uploaded = st.file_uploader("Upload patient records", type=["json"])
        embed_batch = st.checkbox("Embed all into vector store", value=True, key="eb")
        if uploaded and st.button("⬆️ Ingest Batch", type="primary"):
            with st.spinner("Processing batch..."):
                try:
                    recs = json.load(uploaded)
                    if isinstance(recs, dict):
                        recs = [recs]
                    ok, fail = ingest_batch(recs)
                    pb = st.progress(0, text="Saving...")
                    for i, patient in enumerate(ok):
                        save_patient(patient)
                        if embed_batch:
                            upsert_patient(patient)
                        pb.progress((i + 1) / max(len(ok), 1), text=f"{patient['patient_id']}")
                        log_audit("batch_ingest", patient["patient_id"])
                    pb.empty()
                    st.success(f"✅ Ingested {len(ok)} patients. {len(fail)} failed.")
                    if fail:
                        with st.expander("Failures"):
                            for f in fail:
                                st.error(f"{f['record'].get('patient_id', '?')}: {f['error']}")
                except Exception as ex:
                    st.error(f"Batch failed: {ex}")

    with tab_synthetic:
        st.subheader("Generate Synthetic Demo Data")
        st.markdown("Creates realistic patient records across demographics, conditions, and SDOH factors "
                    "— including edge cases designed to test fairness auditing.")
        n = st.slider("Number of patients", 10, 200, 50)
        embed_syn = st.checkbox("Embed into vector store", value=True, key="es")
        if st.button("🧪 Generate & Ingest", type="primary"):
            with st.spinner(f"Generating {n} patients + 5 edge cases..."):
                ds = generate_dataset(n)
                ok, fail = ingest_batch(ds)
                pb = st.progress(0)
                for i, patient in enumerate(ok):
                    save_patient(patient)
                    if embed_syn:
                        upsert_patient(patient)
                    pb.progress((i + 1) / max(len(ok), 1), text=f"Embedded {patient['patient_id']}")
                pb.empty()
                st.success(f"✅ {len(ok)} patients ingested ({len(fail)} failed). "
                           f"Vectors: {collection_stats()['patient_chunks']}")


# ══════════════════════════════════════════════════════════════════════════════
# 📄  CLINICAL KB
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📄 Clinical KB":
    st.title("📄 Clinical Knowledge Base")
    st.markdown("Load treatment protocols, fairness guidelines, and triage criteria for RAG retrieval.")

    tab_load, tab_upload, tab_view = st.tabs(
        ["📥 Load Sample Docs", "⬆️ Upload Custom Doc", "📋 View KB Stats"]
    )

    with tab_load:
        st.subheader("Load Built-in Clinical Knowledge Base")
        docs = get_all_docs()
        for doc in docs:
            with st.expander(f"📄 {doc['doc_id']} — {doc['title']} `[{doc['category']}]`"):
                st.markdown(doc["content"])
        if st.button("📥 Load All Clinical KB Docs", type="primary"):
            pb = st.progress(0)
            for i, doc in enumerate(docs):
                upsert_kb_doc(doc)
                pb.progress((i + 1) / len(docs), text=f"Loading {doc['doc_id']}...")
                log_audit("kb_load", doc["doc_id"], doc["category"])
            pb.empty()
            st.success(f"✅ {len(docs)} KB documents loaded. "
                       f"Vectors: {collection_stats()['kb_chunks']}")

    with tab_upload:
        st.subheader("Upload Custom Document")
        with st.form("kb_form"):
            doc_id = st.text_input("Document ID", placeholder="KB-CUSTOM-001")
            doc_title = st.text_input("Title", placeholder="My Custom Protocol")
            category = st.selectbox("Category", ["treatment_protocol", "fairness",
                                                  "triage", "risk_scoring", "sdoh"])
            content = st.text_area("Content", height=250)
            submit_kb = st.form_submit_button("📥 Add to Knowledge Base", type="primary")
        if submit_kb:
            if not all([doc_id, doc_title, content]):
                st.error("All fields required.")
            else:
                upsert_kb_doc({"doc_id": doc_id, "title": doc_title,
                               "category": category, "content": content})
                log_audit("kb_upload", doc_id, category)
                st.success(f"✅ {doc_id} added to knowledge base!")

    with tab_view:
        st.subheader("Knowledge Base Status")
        vs = collection_stats()
        c1, c2 = st.columns(2)
        c1.metric("Patient vectors", vs["patient_chunks"])
        c2.metric("KB doc vectors", vs["kb_chunks"])


# ══════════════════════════════════════════════════════════════════════════════
# 🤖  RISK & AUDIT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Risk & Audit":
    st.title("🤖 Risk Scoring & Fairness Audit")
    st.caption("Pipeline: Patient Data → RAG Retrieval → Risk Score → LLM Summary → Guardrails → Fairness Audit")

    patients = list_patients(limit=300)
    if not patients:
        st.warning("No patients found. Go to 🏠 Patient Intake to add data first.")
        st.stop()

    # Filters
    fc1, fc2, fc3 = st.columns(3)
    depts = sorted({p["department"] for p in patients if p.get("department")})
    f_dept = fc1.selectbox("Department filter", ["All"] + depts, key="f_dept")
    races = sorted({p["race_ethnicity"] for p in patients if p.get("race_ethnicity")})
    f_race = fc2.selectbox("Race filter", ["All"] + races, key="f_race")
    filtered = [p for p in patients
                if (f_dept == "All" or p.get("department") == f_dept)
                and (f_race == "All" or p.get("race_ethnicity") == f_race)]
    fc3.metric("Matching", len(filtered))

    opts = {f"{p['patient_id']} — {p.get('first_name', '')} {p.get('last_name', '')} "
            f"({p.get('department', '')})" : p["patient_id"]
            for p in filtered[:150]}
    if not opts:
        st.info("No patients match filters.")
        st.stop()
    chosen_label = st.selectbox("Select patient", list(opts.keys()))
    chosen_id = opts[chosen_label]
    raw_pt = get_patient(chosen_id)

    if raw_pt:
        with st.expander("📄 Raw patient data"):
            safe = {k: v for k, v in raw_pt.items()
                    if k not in ("chunks", "full_text", "pii_redacted")}
            st.json(safe)

    # ── Generate ────────────────────────────────────────────────────────────
    col_gen, col_audit = st.columns([2, 2])
    gen_clicked = col_gen.button("🤖 Generate Risk Score & Summary",
                                  type="primary", use_container_width=True)
    audit_clicked = col_audit.button("📊 Run Fairness Audit (All Patients)",
                                      use_container_width=True)

    if gen_clicked and raw_pt:
        with st.spinner("Computing risk score..."):
            try:
                risk_result = compute_risk_score(raw_pt)
                save_risk_score(chosen_id, risk_result)
                triage = generate_triage_recommendation(risk_result, raw_pt)
                st.session_state[f"risk_{chosen_id}"] = risk_result
                st.session_state[f"triage_{chosen_id}"] = triage
                log_audit("risk_score", chosen_id,
                          f"score={risk_result['total_score']} level={risk_result['risk_level']}")
            except Exception as ex:
                st.error(f"Risk scoring failed: {ex}")

        with st.spinner("Generating AI summary via RAG pipeline..."):
            try:
                prepared = ingest_patient(raw_pt)
                result = summarize_patient(prepared)
                save_summary(chosen_id, result)
                st.session_state[f"res_{chosen_id}"] = result
                log_audit("summarize", chosen_id, f"conf={result['confidence_score']}")
                st.success("✅ Risk score & summary generated!")
            except Exception as ex:
                st.error(f"Summarization failed: {ex}")

    if audit_clicked:
        with st.spinner("Running fairness audit across all scored patients..."):
            try:
                all_scores = get_all_risk_scores()
                if len(all_scores) < 5:
                    st.warning("Need at least 5 scored patients. Score more patients first.")
                else:
                    # Merge risk scores with patient data
                    pts_with_scores = []
                    for s in all_scores:
                        pt = get_patient(s["patient_id"])
                        if pt:
                            pt["risk_score"] = s["total_score"]
                            pts_with_scores.append(pt)
                    audit = run_fairness_audit(pts_with_scores)
                    save_fairness_audit(audit)
                    st.session_state["latest_audit"] = audit
                    log_audit("fairness_audit", "",
                              f"score={audit['overall_fairness_score']} flags={len(audit['bias_flags'])}")
                    st.success(f"✅ Fairness audit complete! Score: {audit['overall_fairness_score']:.0%}")
            except Exception as ex:
                st.error(f"Fairness audit failed: {ex}")

    # ── Display Risk Score ──────────────────────────────────────────────────
    risk_data = st.session_state.get(f"risk_{chosen_id}") or get_risk_score(chosen_id)
    if risk_data:
        st.divider()
        st.subheader("Risk Score")
        m1, m2, m3, m4 = st.columns(4)
        level = risk_data.get("risk_level", "")
        level_class = level.lower() if level else "moderate"
        m1.markdown(f"<div class='metric-card metric-card-purple'><b>Total Score</b><br>"
                    f"<span class='risk-{level_class}'>{risk_data.get('total_score', 0)}/100</span></div>",
                    unsafe_allow_html=True)
        m2.metric("Risk Level", level)
        m3.metric("Clinical", f"{risk_data.get('clinical_score', 0)}/60")
        m4.metric("SDOH", f"{risk_data.get('sdoh_score', 0)}/25")

        # Factor waterfall chart
        factors = risk_data.get("factors", [])
        if factors:
            top_f = factors[:8] if isinstance(factors, list) else []
            if top_f and isinstance(top_f[0], dict):
                fig_wf = go.Figure(go.Waterfall(
                    orientation="v",
                    x=[f.get("factor", "")[:25] for f in top_f],
                    y=[f.get("contribution", 0) for f in top_f],
                    connector={"line": {"color": "#6c63ff", "width": 1}},
                    increasing={"marker": {"color": "#dc3545"}},
                    decreasing={"marker": {"color": "#198754"}},
                    totals={"marker": {"color": "#6c63ff"}},
                ))
                fig_wf.update_layout(
                    title="Risk Factor Contributions (Waterfall)",
                    height=350, margin=dict(t=40, b=80, l=10, r=10),
                    xaxis_tickangle=-30,
                )
                st.plotly_chart(fig_wf, use_container_width=True)

                with st.expander(f"🔍 All {len(factors)} risk factors"):
                    for f in factors:
                        if isinstance(f, dict):
                            cat = f.get("category", "")
                            st.markdown(
                                f"<div class='flag-box'>**{f.get('factor', '')}** "
                                f"(+{f.get('contribution', 0)} pts, {cat}) — "
                                f"{f.get('detail', '')}</div>",
                                unsafe_allow_html=True,
                            )

    # Triage
    triage = st.session_state.get(f"triage_{chosen_id}")
    if triage:
        st.subheader("🚦 Triage & Care Pathway")
        t1, t2, t3 = st.columns(3)
        t1.metric("Urgency", triage.get("triage_level", ""))
        t2.metric("Timeline", triage.get("triage_timeline", ""))
        t3.metric("Follow-ups", str(len(triage.get("follow_up_schedule", []))))

        for cp in triage.get("care_pathways", []):
            with st.expander(f"📋 {cp.get('pathway', '')}"):
                for step in cp.get("steps", []):
                    st.markdown(f"- {step}")

        if triage.get("sdoh_interventions"):
            with st.expander("🏘️ SDOH Interventions"):
                for s in triage["sdoh_interventions"]:
                    st.markdown(f"<div class='kb-ref'>📌 {s}</div>", unsafe_allow_html=True)

        st.caption(f"⚕️ _{triage.get('disclaimer', '')}_")

    # ── Display Summary ─────────────────────────────────────────────────────
    display = st.session_state.get(f"res_{chosen_id}") or get_summary(chosen_id)
    if display:
        summary_text = display.get("summary_text") or display.get("summary", "")
        confidence = display.get("confidence_score", 0)
        flags = display.get("guardrail_flags", [])
        grounded = display.get("grounded", False)

        st.divider()
        st.subheader("AI-Generated Patient Summary")
        badge = "grounded-badge" if grounded else "ungrounded-badge"
        label = "✅ Grounded — no hallucination flags" if grounded else "⚠️ Flagged — review required"
        st.markdown(f"**Confidence**: {confidence:.0%} &nbsp;&nbsp;"
                    f"<span class='{badge}'>{label}</span>", unsafe_allow_html=True)

        if flags:
            with st.expander(f"⚠️ {len(flags)} Guardrail Flags"):
                for fl in flags:
                    st.markdown(f"<div class='flag-box'>⚠️ {fl}</div>", unsafe_allow_html=True)

        st.markdown(summary_text)

        # Export
        st.divider()
        ex1, ex2 = st.columns(2)
        audit_for_export = st.session_state.get("latest_audit")
        with ex1:
            md = to_markdown(raw_pt or {}, {"summary": summary_text, "confidence_score": confidence,
                             "guardrail_flags": flags, "grounded": grounded},
                             risk_data, audit_for_export)
            st.download_button("⬇️ Download Markdown", data=md,
                               file_name=f"{chosen_id}_report.md", mime="text/markdown",
                               use_container_width=True)
        with ex2:
            pdf = to_pdf(raw_pt or {}, {"summary": summary_text, "confidence_score": confidence,
                         "guardrail_flags": flags, "grounded": grounded},
                         risk_data, audit_for_export)
            st.download_button("⬇️ Download PDF", data=pdf,
                               file_name=f"{chosen_id}_report.pdf", mime="application/pdf",
                               use_container_width=True)

    # ── Display Fairness Audit ──────────────────────────────────────────────
    audit_data = st.session_state.get("latest_audit") or (get_latest_fairness_audit() or {}).get("audit_data")
    if audit_data and isinstance(audit_data, dict) and audit_data.get("axes"):
        st.divider()
        st.subheader("📊 Fairness Audit Results")
        fa1, fa2, fa3 = st.columns(3)
        fa1.metric("Fairness Score", f"{audit_data.get('overall_fairness_score', 0):.0%}")
        fa2.metric("Bias Flags", len(audit_data.get("bias_flags", [])))
        fa3.metric("Patients Audited", audit_data.get("total_patients", 0))

        # Bias flags
        for flag in audit_data.get("bias_flags", []):
            st.markdown(f"<div class='flag-box'>⚠️ {flag}</div>", unsafe_allow_html=True)

        # Demographic breakdown charts
        for axis, axis_data in audit_data.get("axes", {}).items():
            group_stats = axis_data.get("group_stats", {})
            if group_stats:
                df_gs = pd.DataFrame([
                    {"Group": g, "Mean Risk Score": v.get("mean_score", 0), "Count": v.get("count", 0)}
                    for g, v in group_stats.items()
                ])
                fig = px.bar(df_gs, x="Group", y="Mean Risk Score", color="Group",
                             title=f"Mean Risk Score by {axis_data.get('label', axis)}",
                             color_discrete_sequence=px.colors.qualitative.Set2)
                fig.update_layout(height=320, showlegend=False,
                                  margin=dict(t=40, b=20, l=10, r=10))
                st.plotly_chart(fig, use_container_width=True)

        # Recommendations
        if audit_data.get("recommendations"):
            with st.expander("📋 Corrective Recommendations"):
                for rec in audit_data["recommendations"]:
                    st.markdown(f"<div class='kb-ref'>📌 {rec}</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# 💬  CARE CHAT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💬 Care Chat":
    st.title("💬 Care Pathway Assistant")
    st.caption("Ask follow-up questions about any patient. Grounded in patient data + clinical KB.")

    patients = list_patients(limit=200)
    if not patients:
        st.warning("No patients loaded. Go to 🏠 Patient Intake first.")
        st.stop()

    opts = {f"{p['patient_id']} — {p.get('first_name', '')} {p.get('last_name', '')}" : p["patient_id"]
            for p in patients}
    chosen = st.selectbox("Select patient context", list(opts.keys()), key="chat_pt_sel")
    chosen_id = opts[chosen]

    session_key = f"chat_session_{chosen_id}"
    if session_key not in st.session_state:
        st.session_state[session_key] = str(uuid.uuid4())
    session_id = st.session_state[session_key]

    raw_pt = get_patient(chosen_id) or {}
    existing_summary = get_summary(chosen_id)
    summary_t = ""
    if existing_summary:
        summary_t = existing_summary.get("summary_text") or existing_summary.get("summary", "")

    risk_data = get_risk_score(chosen_id) or {}

    if not summary_t:
        st.info("No summary for this patient. Generate one in 🤖 Risk & Audit first for best results.")

    st.markdown("**💡 Suggested questions:**")
    suggestions = [
        "What are the key risk factors for this patient?",
        "Explain the risk score breakdown",
        "What care pathway do you recommend?",
        "How can we reduce the SDOH risk factors?",
        "What similar patients have you seen?",
        "Are there any fairness concerns with this patient's score?",
    ]
    sc = st.columns(3)
    for i, s in enumerate(suggestions):
        if sc[i % 3].button(s, key=f"sug_{i}_{chosen_id}", use_container_width=True):
            st.session_state["chat_prefill"] = s

    st.markdown("---")
    st.markdown(
        "<div style='background:#fff3cd;border-left:4px solid #ffc107;padding:8px 14px;"
        "border-radius:0;font-size:.85rem;margin:8px 0'>"
        "🔔 This assistant provides information based on patient records only. "
        "Always consult the treating physician for clinical decisions.</div>",
        unsafe_allow_html=True,
    )

    history = get_chat_history(session_id)
    chat_container = st.container()
    with chat_container:
        if not history:
            st.markdown(
                f"<div class='chat-bot'>👋 Hi, Dr. {st.session_state.get('username', 'user').title()}! "
                f"I have context for <b>{chosen_id}</b>. Ask me anything about this patient.</div>",
                unsafe_allow_html=True,
            )
        for msg in history:
            cls = "chat-user" if msg["role"] == "user" else "chat-bot"
            icon = "🧑‍⚕️" if msg["role"] == "user" else "🤖"
            st.markdown(f"<div class='{cls}'>{icon} {msg['content']}</div>", unsafe_allow_html=True)

    prefill = st.session_state.pop("chat_prefill", "")
    user_input = st.chat_input("Ask about this patient...")

    if user_input or prefill:
        message = user_input or prefill
        save_chat_message(session_id, chosen_id, "user", message)
        st.markdown(f"<div class='chat-user'>🧑‍⚕️ {message}</div>", unsafe_allow_html=True)

        with st.spinner("Thinking..."):
            try:
                response = chatbot_respond(
                    user_message=message,
                    patient=raw_pt,
                    summary_text=summary_t,
                    risk_data=risk_data,
                    history=get_chat_history(session_id)[:-1],
                )
                save_chat_message(session_id, chosen_id, "assistant", response)
                log_audit("chat_message", chosen_id, message[:80])
                st.markdown(f"<div class='chat-bot'>🤖 {response}</div>", unsafe_allow_html=True)
                st.rerun()
            except Exception as ex:
                st.error(f"Chatbot error: {ex}")

    if history and st.button("🗑️ Clear Chat History", key="clear_chat"):
        from db.metadata_store import _conn
        with _conn() as c:
            c.execute("DELETE FROM chat_history WHERE session_id=?", (session_id,))
        st.session_state.pop(session_key, None)
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# 📊  DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.title("📊 Healthcare Analytics Dashboard")
    stats = get_dashboard_stats()

    # ── Row 1: Metric Cards ─────────────────────────────────────────────────
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Patients", stats["total_patients"])
    k2.metric("Risk Scored", stats["scored"])
    k3.metric("Avg Risk Score", stats["avg_risk_score"])
    k4.metric("Avg Age", stats["avg_age"])
    k5.metric("Fairness Audits", stats["fairness_audits"])
    st.divider()

    # ── Row 2: Risk Distribution + Severity Breakdown ───────────────────────
    left2, right2 = st.columns(2)
    with left2:
        st.subheader("Risk Score Distribution")
        all_scores = get_all_risk_scores()
        if all_scores:
            scores = [s.get("total_score", 0) for s in all_scores]
            fig_hist = px.histogram(
                x=scores, nbins=20,
                labels={"x": "Risk Score", "y": "Count"},
                color_discrete_sequence=["#6c63ff"],
            )
            fig_hist.update_layout(
                height=320, showlegend=False,
                margin=dict(t=20, b=30, l=10, r=10),
                bargap=0.1,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No risk scores yet. Score patients in 🤖 Risk & Audit.")

    with right2:
        st.subheader("Patients by Risk Level")
        if stats["risk_distribution"]:
            df_risk = pd.DataFrame(
                list(stats["risk_distribution"].items()),
                columns=["Risk Level", "Count"],
            )
            color_map = {"Low": "#198754", "Moderate": "#fd7e14",
                         "High": "#dc3545", "Critical": "#7b2d26"}
            fig_pie = px.pie(
                df_risk, values="Count", names="Risk Level",
                color="Risk Level", color_discrete_map=color_map,
                hole=0.45,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(
                height=320, showlegend=False,
                margin=dict(t=20, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No risk data yet.")

    # ── Row 3: Demographics ─────────────────────────────────────────────────
    left3, right3 = st.columns(2)
    with left3:
        st.subheader("Patients by Race / Ethnicity")
        if stats["by_race"]:
            df_race = pd.DataFrame(
                list(stats["by_race"].items()),
                columns=["Race/Ethnicity", "Count"],
            ).sort_values("Count", ascending=True)
            fig_race = px.bar(
                df_race, x="Count", y="Race/Ethnicity", orientation="h",
                color="Count", color_continuous_scale="Purples",
            )
            fig_race.update_layout(
                height=320, showlegend=False, coloraxis_showscale=False,
                margin=dict(t=20, b=10, l=5, r=5),
            )
            st.plotly_chart(fig_race, use_container_width=True)
        else:
            st.info("No patient data yet.")

    with right3:
        st.subheader("Patients by Insurance Type")
        if stats["by_insurance"]:
            df_ins = pd.DataFrame(
                list(stats["by_insurance"].items()),
                columns=["Insurance", "Count"],
            )
            fig_ins = px.pie(
                df_ins, values="Count", names="Insurance",
                color="Insurance",
                color_discrete_map={"Private": "#6c63ff", "Medicare": "#0d6efd",
                                     "Medicaid": "#fd7e14", "Uninsured": "#dc3545"},
                hole=0.4,
            )
            fig_ins.update_traces(textposition="inside", textinfo="percent+label")
            fig_ins.update_layout(
                height=320, showlegend=False,
                margin=dict(t=20, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_ins, use_container_width=True)
        else:
            st.info("No data yet.")

    # ── Row 4: Fairness Heatmap + Department Breakdown ──────────────────────
    left4, right4 = st.columns(2)
    with left4:
        st.subheader("Fairness Audit Heatmap")
        latest_audit = get_latest_fairness_audit()
        if latest_audit and latest_audit.get("audit_data"):
            ad = latest_audit["audit_data"]
            if isinstance(ad, str):
                ad = json.loads(ad)
            axes_data = ad.get("axes", {})
            if axes_data:
                hm_data = []
                for axis, adata in axes_data.items():
                    label = adata.get("label", axis)
                    # Count violations per metric
                    di_flags = sum(1 for v in adata.get("disparate_impact", {}).values()
                                   if isinstance(v, dict) and v.get("flag"))
                    sp_flags = sum(1 for v in adata.get("statistical_parity", {}).values()
                                   if isinstance(v, dict) and v.get("flag"))
                    eo_flags = sum(1 for v in adata.get("equalized_odds", {}).values()
                                   if isinstance(v, dict) and v.get("flag"))
                    cal_flags = sum(1 for v in adata.get("calibration", {}).values()
                                    if isinstance(v, dict) and v.get("flag"))
                    hm_data.append({
                        "Axis": label,
                        "Disparate Impact": di_flags,
                        "Statistical Parity": sp_flags,
                        "Equalized Odds": eo_flags,
                        "Calibration": cal_flags,
                    })
                if hm_data:
                    df_hm = pd.DataFrame(hm_data).set_index("Axis")
                    fig_hm = px.imshow(
                        df_hm.values, x=df_hm.columns.tolist(),
                        y=df_hm.index.tolist(),
                        color_continuous_scale=["#d1e7dd", "#fff3cd", "#f8d7da", "#dc3545"],
                        aspect="auto",
                        labels={"color": "Violations"},
                    )
                    fig_hm.update_layout(
                        height=320, margin=dict(t=20, b=20, l=10, r=10),
                    )
                    st.plotly_chart(fig_hm, use_container_width=True)
                else:
                    st.info("No audit data available.")
            else:
                st.info("Run a fairness audit first.")
        else:
            st.info("No fairness audit found. Run one in 🤖 Risk & Audit.")

    with right4:
        st.subheader("Patients by Department")
        if stats["by_department"]:
            df_dept = pd.DataFrame(
                list(stats["by_department"].items()),
                columns=["Department", "Count"],
            ).sort_values("Count", ascending=True)
            fig_dept = px.bar(
                df_dept, x="Count", y="Department", orientation="h",
                color="Count", color_continuous_scale="Purples",
            )
            fig_dept.update_layout(
                height=320, showlegend=False, coloraxis_showscale=False,
                margin=dict(t=20, b=10, l=5, r=5),
            )
            st.plotly_chart(fig_dept, use_container_width=True)
        else:
            st.info("No data yet.")

    # ── Row 5: Risk by Race Box Plot + Gender Distribution ──────────────────
    left5, right5 = st.columns(2)
    with left5:
        st.subheader("Risk Score by Race (Box Plot)")
        if all_scores:
            df_box = pd.DataFrame([
                {"Race": s.get("race_ethnicity", "Unknown"),
                 "Risk Score": s.get("total_score", 0)}
                for s in all_scores if s.get("race_ethnicity")
            ])
            if not df_box.empty:
                fig_box = px.box(
                    df_box, x="Race", y="Risk Score",
                    color="Race", color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig_box.update_layout(
                    height=320, showlegend=False,
                    margin=dict(t=20, b=30, l=10, r=10),
                )
                st.plotly_chart(fig_box, use_container_width=True)
            else:
                st.info("No data for box plot.")
        else:
            st.info("Score patients first.")

    with right5:
        st.subheader("Gender Distribution")
        if stats["by_gender"]:
            df_gen = pd.DataFrame(
                list(stats["by_gender"].items()),
                columns=["Gender", "Count"],
            )
            fig_gen = px.pie(
                df_gen, values="Count", names="Gender",
                color="Gender",
                color_discrete_map={"Male": "#6c63ff", "Female": "#e84393",
                                     "Non-Binary": "#00b894"},
                hole=0.4,
            )
            fig_gen.update_traces(textposition="inside", textinfo="percent+label")
            fig_gen.update_layout(
                height=320, showlegend=False,
                margin=dict(t=20, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_gen, use_container_width=True)
        else:
            st.info("No data yet.")

    # ── Row 6: RAG Stats + Audit Log ────────────────────────────────────────
    st.divider()
    left6, right6 = st.columns(2)
    with left6:
        st.subheader("RAG & Processing Stats")
        vs = collection_stats()
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Patient Vectors", vs["patient_chunks"])
        s2.metric("KB Vectors", vs["kb_chunks"])
        s3.metric("Summaries", stats["summarized"])
        s4.metric("Risk Scored", stats["scored"])

    with right6:
        st.subheader("Guardrail Flag Summary")
        all_summaries_flags = []
        try:
            from db.metadata_store import _conn
            with _conn() as c:
                rows = c.execute("SELECT guardrail_flags FROM summaries").fetchall()
            for r in rows:
                flags = json.loads(r["guardrail_flags"] or "[]")
                all_summaries_flags.extend(flags)
        except Exception:
            pass
        if all_summaries_flags:
            flag_counts = {}
            for f in all_summaries_flags:
                key = f.split(":")[0] if ":" in f else f
                flag_counts[key] = flag_counts.get(key, 0) + 1
            df_flags = pd.DataFrame(
                list(flag_counts.items()), columns=["Flag Type", "Count"]
            )
            fig_flags = px.pie(df_flags, values="Count", names="Flag Type",
                               hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
            fig_flags.update_layout(height=280, margin=dict(t=10, b=10, l=10, r=10))
            st.plotly_chart(fig_flags, use_container_width=True)
        else:
            st.info("No guardrail flags recorded yet.")

    # Audit log table
    st.subheader("Recent Activity / Audit Log")
    try:
        from db.metadata_store import _conn
        with _conn() as c:
            rows = c.execute(
                "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT 50"
            ).fetchall()
        if rows:
            df_log = pd.DataFrame([dict(r) for r in rows])
            df_log["created_at"] = df_log["created_at"].str[:19]
            st.dataframe(df_log, use_container_width=True, hide_index=True)
        else:
            st.info("No audit events yet.")
    except Exception as e:
        st.error(str(e))


# ══════════════════════════════════════════════════════════════════════════════
# ⚙️  SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Settings":
    st.title("⚙️ Settings & Diagnostics")
    tab_api, tab_audit, tab_about = st.tabs(["🔌 API Health", "📋 Audit Log", "ℹ️ About"])

    with tab_api:
        st.subheader("TCS GenAI Lab API")
        import config as cfg
        masked = (cfg.TCS_API_KEY[:6] + "****") if cfg.TCS_API_KEY else "NOT SET"
        st.code(
            f"Endpoint : {cfg.TCS_BASE_URL}\n"
            f"API Key  : {masked}\n"
            f"GPT Model: {cfg.TCS_GPT_MODEL}\n"
            f"Embed    : {cfg.TCS_EMBED_MODEL}"
        )
        if st.button("🔌 Test Connection", type="primary"):
            with st.spinner("Pinging TCS GenAI Lab..."):
                ok, msg = ping_tcs_api()
                (st.success if ok else st.error)(("✅ " if ok else "❌ ") + msg)
        st.divider()
        st.subheader("Configuration Parameters")
        params = {
            "Chunk size (tokens)":     cfg.CHUNK_SIZE,
            "Chunk overlap":           cfg.CHUNK_OVERLAP,
            "Top-K retrieval":         cfg.TOP_K_RESULTS,
            "Max summary words":       cfg.MAX_SUMMARY_WORDS,
            "Min confidence":          cfg.MIN_CONFIDENCE_SCORE,
            "Disparate Impact threshold": cfg.DISPARATE_IMPACT_THRESHOLD,
            "Stat Parity threshold":   cfg.STAT_PARITY_THRESHOLD,
        }
        st.table({"Parameter": list(params.keys()), "Value": list(params.values())})

    with tab_audit:
        st.subheader("Audit Log (last 100 events)")
        try:
            from db.metadata_store import _conn
            with _conn() as c:
                rows = c.execute(
                    "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT 100"
                ).fetchall()
            if rows:
                st.dataframe(
                    pd.DataFrame([dict(r) for r in rows]),
                    use_container_width=True, hide_index=True,
                )
            else:
                st.info("No audit events yet.")
        except Exception as e:
            st.error(str(e))

    with tab_about:
        st.markdown("""
### Healthcare Risk Scoring & Fairness Audit Agent
**TCS AI Fridays Hackathon**

#### Architecture
| Layer | Implementation |
|---|---|
| User UI | Streamlit — Login, Patient Intake, Clinical KB, Risk & Audit, Care Chat, Dashboard, Settings |
| Preprocessing | Pydantic validation → Presidio PII → prompt injection guard → tiktoken chunking |
| RAG Retrieval | ChromaDB (cosine similarity) — patient records + clinical KB docs |
| Risk Scoring | Deterministic 0-100 score: Clinical (60%) + SDOH (25%) + Demographic (15%) |
| Fairness Audit | 4 metrics: Disparate Impact, Statistical Parity, Equalized Odds, Calibration |
| LLM Processing | TCS GenAI Lab GPT-4 — structured summary + care pathways + chatbot |
| Guardrails | Patient ID verification, bias language detection, PII scrub, confidence scoring |
| Output | Summary UI, PDF/Markdown export, fairness reports, care pathway chatbot |

#### Fairness Metrics
| Metric | Threshold | Purpose |
|---|---|---|
| Disparate Impact | < 0.80 | Four-fifths rule — equal favorable outcome rates |
| Statistical Parity | > ±0.10 | Equal high-risk flag rates across groups |
| Equalized Odds | > 0.15 gap | Equal detection of clinically severe patients |
| Calibration | > 0.15 gap | High-risk means same clinical severity for all groups |

#### Security & Ethics
- PII anonymization (Presidio) on input AND output
- Prompt injection guard (regex filter)
- Race/ethnicity NEVER used as clinical risk factor
- Bias language detection in LLM output
- Physician consultation disclaimer enforced
- Full audit logging for regulatory compliance
        """)
