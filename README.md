# AI-Powered Privacy Gateway for Enterprise LLMs (MineArena PS-02)

A DPDP-ready enterprise privacy gateway that detects Indian and general PII **100% locally** using Microsoft Presidio, spaCy NER, and custom Indian recognizers, enforces purpose-based privacy policies, verifies zero PII leakage before outbound transmission, calls Google Gemini (`google-genai`), and restores placeholders locally.

## Architecture

```
Input Document
  └─> Local PII Detection (Presidio + spaCy NER + Custom Indian Regex)
        └─> Purpose-Based Policy Engine (Loan, KYC, Support, Insurance, Marketing)
              └─> Consistent Masking / Format-Preserving Tokenization
                    └─> Outbound Leakage Verification Gate (BLOCKS on any raw PII)
                          └─> Gemini API (google-genai) [Sanitized text ONLY]
                                └─> Local Placeholder Reinsertion
                                      └─> Zero-PII SQLite Audit Log
```

## Setup

1. **Create & activate virtual environment** (already created at `.venv`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   python -m pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
3. **Configure `.env`**:
   Copy `.env.example` to `.env` and set your `GEMINI_API_KEY`:
   ```powershell
   Copy-Item .env.example .env
   ```

## Running the Application

Use `run.bat` or start backend and frontend separately:

```powershell
# Terminal 1: FastAPI Backend
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Frontend
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
