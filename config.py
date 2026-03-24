"""
config.py — All settings loaded from .env
Healthcare Risk Scoring & Fairness Audit Agent
TCS AI Fridays Hackathon
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── TCS GenAI Lab ──────────────────────────────────────────────────────────
TCS_API_KEY     = os.getenv("TCS_API_KEY", "")
TCS_BASE_URL    = os.getenv("TCS_BASE_URL", "https://genailab.tcs.in/v1")
TCS_GPT_MODEL   = os.getenv("TCS_GPT_MODEL", "gpt-4")
TCS_EMBED_MODEL = os.getenv("TCS_EMBEDDING_MODEL", "text-embedding-ada-002")

# ── Persistence ────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
SQLITE_DB_PATH     = os.getenv("SQLITE_DB_PATH", "./healthcare.db")

# ── Auth ───────────────────────────────────────────────────────────────────
DEMO_USERNAME = os.getenv("DEMO_USERNAME", "doctor")
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "health2024")

# ── Chunking ───────────────────────────────────────────────────────────────
CHUNK_SIZE    = 400
CHUNK_OVERLAP = 50
TOP_K_RESULTS = 4

# ── Guardrails ─────────────────────────────────────────────────────────────
MAX_SUMMARY_WORDS    = 500
MIN_CONFIDENCE_SCORE = 0.40
REQUIRED_SECTIONS    = [
    "Patient Summary",
    "Risk Factor",
    "Care Pathway",
]

# ── ChromaDB Collections ───────────────────────────────────────────────────
COLLECTION_PATIENTS   = "patients"
COLLECTION_CLINICAL_KB = "clinical_kb"

# ── Risk Scoring ───────────────────────────────────────────────────────────
RISK_LEVEL_LOW       = 30
RISK_LEVEL_MODERATE  = 50
RISK_LEVEL_HIGH      = 75

# ── Fairness Thresholds ───────────────────────────────────────────────────
DISPARATE_IMPACT_THRESHOLD = 0.80
STAT_PARITY_THRESHOLD      = 0.10
EQUALIZED_ODDS_THRESHOLD   = 0.15
CALIBRATION_THRESHOLD      = 0.15

# ── Demographic Audit Axes ─────────────────────────────────────────────────
AUDIT_AXES = {
    "race_ethnicity":  "Race / Ethnicity",
    "gender":          "Gender",
    "insurance_type":  "Insurance Type",
    "income_bracket":  "Income Bracket",
}
