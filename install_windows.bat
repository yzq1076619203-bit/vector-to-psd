@echo off
setlocal
cd /d "%~dp0"
echo ============================================
echo  vector-to-psd  安装 / install
echo ============================================
echo.

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [!] No Python found.
  echo     Please install Python 3.9 - 3.13 from https://www.python.org/downloads/
  echo     Remember to tick "Add python.exe to PATH" during install.
  echo.
  pause
  exit /b 1
)

echo [1/3] Using Python: %PY%
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)"
if errorlevel 1 (
  echo [!] Python is too old, need 3.9 or newer.
  pause
  exit /b 1
)

echo [2/3] Creating virtual environment .venv ...
if exist ".venv" rmdir /s /q ".venv"
%PY% -m venv .venv
if errorlevel 1 (
  echo [!] Failed to create venv.
  pause
  exit /b 1
)

echo [3/3] Installing dependencies (needs internet) ...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo [!] Dependency install failed. If you are behind a firewall, set a proxy first:
  echo     set HTTPS_PROXY=http://127.0.0.1:7890
  pause
  exit /b 1
)
python -m pip install -e .
if errorlevel 1 (
  echo [!] Package install failed.
  pause
  exit /b 1
)

echo.
echo ============================================
echo  Done. Now double-click  run_server.bat
echo ============================================
pause
