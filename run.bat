@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

title TSB Auto Fish Launcher

:: Find Python 3
set "PY_CMD="
where python >nul 2>&1 && set "PY_CMD=python"
if "%PY_CMD%"=="" (
    where py >nul 2>&1 && set "PY_CMD=py -3"
)

if "%PY_CMD%"=="" (
    echo [LOI] Khong tim thay Python 3 tren may nay!
    echo Hay tai Python tai: https://www.python.org/downloads/
    echo (Nho tick chon "Add Python to PATH" khi cai dat^)
    echo.
    pause
    exit /b 1
)

:: Prefer local .venv if present
if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
)

:: Check if required packages are installed
%PY_CMD% -c "import cv2, numpy, PIL, win32gui" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Dang cai dat thu vien can thiet cho lan chay dau tien...
    if not exist ".venv\Scripts\python.exe" (
        %PY_CMD% -m venv .venv
        if exist ".venv\Scripts\python.exe" (
            set "PY_CMD=.venv\Scripts\python.exe"
        )
    )
    %PY_CMD% -m pip install --upgrade pip >nul 2>&1
    %PY_CMD% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [LOI] Cai thu vien that bai. Kiem tra ket noi mang roi thu lai.
        pause
        exit /b 1
    )
)

echo.
%PY_CMD% bot.py
if errorlevel 1 (
    echo.
    echo [LOI] Chuong trinh dung dot ngot. Xem loi o tren.
    pause
)
endlocal
