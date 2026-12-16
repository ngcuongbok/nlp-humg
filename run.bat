@echo off
setlocal
cd /d "%~dp0"
title Sentiment App Launcher

rem ===== Cau hinh cong =====
set "BACKEND_PORT=5055"
set "FRONTEND_PORT=5173"
set "BACKEND_URL=http://127.0.0.1:%BACKEND_PORT%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

rem ===== Chon Python cho backend =====
set "PY="
if exist "%~dp0backend\.venv\Scripts\python.exe" set "PY=%~dp0backend\.venv\Scripts\python.exe"
if not defined PY if exist "%~dp0sentiment_web\.venv\Scripts\python.exe" set "PY=%~dp0sentiment_web\.venv\Scripts\python.exe"
if defined PY goto :have_python

echo [setup] Tao moi truong ao backend\.venv ...
py -3.12 -m venv "%~dp0backend\.venv" 2>nul
if errorlevel 1 python -m venv "%~dp0backend\.venv"
if not exist "%~dp0backend\.venv\Scripts\python.exe" (
    echo [loi] Khong tao duoc venv. Hay cai Python 3.10-3.12 64-bit.
    pause
    exit /b 1
)
set "PY=%~dp0backend\.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r "%~dp0backend\requirements.txt"
if errorlevel 1 (
    echo [loi] Cai thu vien Python that bai.
    pause
    exit /b 1
)

:have_python
echo [backend] Python: %PY%

rem ===== Cai thu vien frontend lan dau =====
where npm.cmd >nul 2>nul
if errorlevel 1 (
    echo [loi] Chua cai Node.js - tai tai https://nodejs.org
    pause
    exit /b 1
)
if not exist "%~dp0frontend\node_modules" (
    echo [setup] npm install ...
    pushd "%~dp0frontend"
    call npm.cmd install
    popd
)

rem ===== Khoi dong backend va frontend =====
start "Backend - Flask (port %BACKEND_PORT%)" /d "%~dp0backend" cmd /k ""%PY%" app.py --port %BACKEND_PORT%"
start "Frontend - Vite (port %FRONTEND_PORT%)" /d "%~dp0frontend" cmd /k "npm.cmd run dev -- --port %FRONTEND_PORT% --strictPort"

echo.
echo  Backend : %BACKEND_URL%
echo  Frontend: http://127.0.0.1:%FRONTEND_PORT%
echo  Dong 2 cua so Backend/Frontend de dung ung dung.
ping -n 7 127.0.0.1 >nul
start "" "http://127.0.0.1:%FRONTEND_PORT%"
endlocal
