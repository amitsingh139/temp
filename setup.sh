#!/usr/bin/env bash
set -e
echo "================================================"
echo "  Healthcare Risk Scoring & Fairness Audit Agent"
echo "  TCS AI Fridays Hackathon — Setup"
echo "================================================"
echo "[1/5] Creating virtual environment..."
python3 -m venv venv && source venv/bin/activate
echo "[2/5] Installing dependencies..."
pip install --upgrade pip -q && pip install -r requirements.txt -q
echo "[3/5] Downloading spaCy model for PII detection..."
python -m spacy download en_core_web_lg -q || python -m spacy download en_core_web_sm -q || echo "  Warning: spaCy fallback to regex PII."
echo "[4/5] Creating .env..."
[ ! -f .env ] && cp .env.example .env && echo "  Created .env — add your TCS_API_KEY!" || echo "  .env exists."
echo "[5/5] Verifying imports..."
python -c "import streamlit,chromadb,httpx,pydantic,faker; print('  Imports OK')"
echo "================================================"
echo " Setup done!"
echo " 1. Edit .env: TCS_API_KEY=<your key>"
echo " 2. source venv/bin/activate"
echo " 3. streamlit run app.py"
echo " 4. http://localhost:8501  (doctor / health2024)"
echo "================================================"
