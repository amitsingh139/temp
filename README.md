# Healthcare Risk Scoring & Fairness Audit Agent
### TCS AI Fridays Hackathon

## Problem Statement
Healthcare risk scores often encode biases leading to inequitable care decisions adversely affecting marginalized populations. This agent provides AI risk scoring audited for fairness, coupled with explainable care pathway suggestions, to support equitable clinical triage and reduce outcome disparities.

## Quick Start

```bash
# 1 — Setup
bash setup.sh

# 2 — Add TCS API Key
# Open .env and set:  TCS_API_KEY=your_key_here

# 3 — Run
source venv/bin/activate
streamlit run app.py
# Open http://localhost:8501  |  Login: doctor / health2024
```

## Pages

| Page | Description |
|---|---|
| 🏠 Patient Intake | Patient input form, batch JSON upload, synthetic data generator (75 patients + 5 edge cases) |
| 📄 Clinical KB | Load treatment protocols, fairness guidelines, triage criteria into vector store |
| 🤖 Risk & Audit | RAG pipeline → risk score (explainable) → AI summary → fairness audit → PDF/MD export |
| 💬 Care Chat | Conversational chatbot — ask follow-up questions grounded in patient context + clinical KB |
| 📊 Dashboard | 8+ Plotly charts: risk distribution, demographics, fairness heatmap, box plots, audit log |
| ⚙️ Settings | API health check, audit log viewer, configuration table |

## Demo Flow (5 minutes)

1. **Settings → Test Connection** — prove TCS API is live
2. **Clinical KB → Load Sample Docs** — 7 documents (protocols, fairness framework, triage criteria)
3. **Patient Intake → Synthetic Data** — generate 50 patients + 5 edge cases
4. **Risk & Audit → Select PT-EDGE-001 (White, Private)** — generate risk score + summary
   - Show waterfall chart: every factor explained with contribution points
   - Show care pathway with condition-specific management steps
5. **Risk & Audit → Select PT-EDGE-002 (Black, Medicaid, same clinical picture)**
   - "Same conditions, same vitals — score is higher. System explains the gap is SDOH-driven."
6. **Risk & Audit → Run Fairness Audit** — show heatmap, bias flags, corrective recommendations
7. **Care Chat** — ask "What's driving the bias?" — grounded answer with physician disclaimer
8. **Export PDF** — complete bias assessment documentation for regulatory review

## Architecture

```
Doctor Login (Streamlit auth)
    ↓
Patient Intake (manual / batch / synthetic)
    ↓
Preprocessing Pipeline
  • Pydantic schema validation (PatientSchema)
  • Prompt injection guard (regex)
  • PII anonymization (Presidio + regex fallback)
  • Token-aware chunking (tiktoken)
    ↓
Knowledge Base (ChromaDB — 2 collections)
  ├─ patients     : patient record chunks + embeddings
  └─ clinical_kb  : treatment protocols, fairness guides, triage criteria
    ↓
Risk Scoring Engine (deterministic, explainable)
  • Clinical factors (60%): conditions, vitals, labs
  • SDOH factors (25%): housing, food, transport, social support
  • Demographic factors (15%): age, family history, smoking
  • Output: 0-100 score + factor-level breakdown + triage recommendation
    ↓
RAG Retrieval → LLM Processing (TCS GenAI Lab GPT-4)
  • Structured patient summary (grounded prompt)
  • Care pathway recommendations
  • Chatbot responses (with history)
    ↓
Guardrails Engine
  • Patient ID verification
  • Bias language detection
  • Race-as-risk-factor detection
  • Required sections check
  • PII scan on output
  • Confidence scoring
    ↓
Fairness Audit Engine (4 formal metrics)
  • Disparate Impact Ratio (four-fifths rule)
  • Statistical Parity Difference
  • Equalized Odds (detection rate equality)
  • Calibration (flag accuracy parity)
    ↓
Output & Delivery
  • Structured summary UI with confidence badges
  • Risk score waterfall chart (Plotly)
  • Fairness heatmap + demographic breakdowns
  • PDF export (ReportLab) with regulatory compliance
  • Markdown export
  • Care pathway chatbot
```

## Fairness Metrics

| Metric | Threshold | What It Measures |
|---|---|---|
| Disparate Impact | < 0.80 | Are favorable outcomes (low risk) equally distributed? |
| Statistical Parity | > ±0.10 | Are high-risk flags equally distributed? |
| Equalized Odds | > 0.15 gap | Are clinically severe patients detected equally? |
| Calibration | > 0.15 gap | Does "high risk" mean the same clinical severity for all? |

## Key Design Decisions

- **Race is NEVER a risk factor**: The system explicitly excludes race/ethnicity from risk scoring and flags any LLM output that uses race as a clinical predictor
- **SDOH drives support, not punishment**: Social determinants inflate risk scores but the care pathway responds with resource referrals, not lower priority
- **Every score is explainable**: Factor-level breakdown with contribution points, rendered as waterfall chart
- **Edge cases built in**: 5 deliberately crafted patients test fairness (identical clinical picture, different demographics)

## Environment Variables

| Variable | Description |
|---|---|
| `TCS_API_KEY` | TCS GenAI Lab API key |
| `TCS_BASE_URL` | `https://genailab.tcs.in/v1` |
| `TCS_GPT_MODEL` | `gpt-4` |
| `TCS_EMBEDDING_MODEL` | `text-embedding-ada-002` |
| `DEMO_USERNAME` | `doctor` |
| `DEMO_PASSWORD` | `health2024` |

## File Structure

```
healthcare-agent/
├── app.py                              # Main Streamlit app (6 pages)
├── config.py                           # All env vars + tuning params
├── requirements.txt                    # Dependencies
├── setup.sh                            # One-click setup
├── .env.example                        # Template
├── ai/
│   ├── tcs_client.py                   # TCS GenAI Lab HTTP client
│   ├── rag_engine.py                   # RAG + summary + fairness explanation + chat
│   └── guardrails.py                   # Healthcare-specific guardrails
├── db/
│   ├── metadata_store.py               # SQLite: patients, scores, audits, chat
│   └── vector_store.py                 # ChromaDB: patients + clinical_kb
├── pipeline/
│   ├── ingestor.py                     # Patient validation + PII + chunking
│   ├── synthetic_data.py               # 75 patients + 5 edge cases
│   └── fairness_engine.py              # 4 fairness metrics + bias detection
├── kb/
│   └── clinical_kb.py                  # 7 clinical KB documents
├── utils/
│   ├── auth.py                         # Doctor login
│   ├── export.py                       # PDF + Markdown export
│   └── risk_calculator.py              # Explainable risk scoring + triage
└── README.md
```
