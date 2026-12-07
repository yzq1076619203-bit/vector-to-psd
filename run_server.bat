@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [!] .venv not found. Please run install_windows.bat first.
  pause
  exit /b 1
)

if "%~1"=="" goto ui
".venv\Scripts\python.exe" -m uilayersplitter "%~1" %2 %3 %4 %5
goto end

:ui
echo Starting UI at http://127.0.0.1:8791 ...
start "" "http://127.0.0.1:8791"
".venv\Scripts\python.exe" -m uilayersplitter.server

:end
pause
