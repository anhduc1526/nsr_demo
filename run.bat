@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The .venv environment is missing. Follow the setup steps in README.md.
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 %*
set "demoExitCode=%ERRORLEVEL%"
popd
exit /b %demoExitCode%
