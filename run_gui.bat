@echo off
REM Inicia a HMI da estacao de inspecao de hastes (customtkinter).
REM Pode ser executado por duplo-clique.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo [erro] Ambiente .venv nao encontrado.
  echo Crie e instale com:
  echo     python -m venv .venv
  echo     .venv\Scripts\activate
  echo     pip install -e .[dev]
  echo.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -m inspector.hmi.app %*
if errorlevel 1 pause
