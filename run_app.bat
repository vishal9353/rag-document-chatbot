@echo off
REM Starts the chatbot. Make sure the Ollama app is running first.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
streamlit run app.py
