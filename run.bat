@echo off
echo Starting DPDP-Ready AI Privacy Gateway...
start "DPDP Backend (FastAPI)" cmd /k ".\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul
start "DPDP Frontend (Streamlit)" cmd /k ".\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501"
echo Backend running at http://127.0.0.1:8000
echo Frontend running at http://localhost:8501
