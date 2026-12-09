@echo off
cd /d "%~dp0"
if not exist "%~dp0pythonw_audio8voice.exe" call "%~dp0relink_launcher.bat" nopause || exit /b 1
tasklist /fi "imagename eq pythonw_audio8voice.exe" /nh | findstr /i "pythonw_audio8voice.exe" >nul 2>&1
if %errorlevel%==0 (
    echo Already running.
    timeout /t 2 >nul
    exit /b 0
)
start "" "%~dp0pythonw_audio8voice.exe" "%~dp0launcher.py"
