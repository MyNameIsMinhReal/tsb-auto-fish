@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================================
echo   Building TSB-Auto-Fish.exe + Portable Release ZIP
echo ========================================================

set "PY_CMD=python"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"

%PY_CMD% -m pip install --quiet pyinstaller
if errorlevel 1 (
    echo [LOI] Khong cai duoc PyInstaller.
    pause
    exit /b 1
)

if exist "build" rmdir /s /q build
if exist "dist" rmdir /s /q dist
if exist "release" rmdir /s /q release

%PY_CMD% -m PyInstaller ^
  --noconfirm ^
  --clean ^
  --onefile ^
  --console ^
  --name TSB-Auto-Fish ^
  --hidden-import win32gui ^
  --hidden-import win32ui ^
  --hidden-import win32con ^
  --hidden-import PIL.ImageTk ^
  bot.py

if errorlevel 1 (
    echo [LOI] Build .exe that bai!
    pause
    exit /b 1
)

mkdir "release\TSB-Auto-Fish"
copy /y "dist\TSB-Auto-Fish.exe" "release\TSB-Auto-Fish\" >nul
copy /y "config.json" "release\TSB-Auto-Fish\" >nul
copy /y "README.md" "release\TSB-Auto-Fish\" >nul

powershell -NoProfile -Command "Compress-Archive -Path 'release\TSB-Auto-Fish\*' -DestinationPath 'release\TSB-Auto-Fish-Windows.zip' -Force"

echo.
echo [XONG] Da dong goi thanh cong:
echo   - EXE : release\TSB-Auto-Fish\TSB-Auto-Fish.exe
echo   - ZIP : release\TSB-Auto-Fish-Windows.zip
echo.
pause
endlocal
