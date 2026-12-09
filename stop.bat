@echo off
cd /d "%~dp0"
taskkill /im pythonw_audio8voice.exe >nul 2>&1
timeout /t 2 >nul
taskkill /f /im pythonw_audio8voice.exe >nul 2>&1
echo Done.
timeout /t 2 >nul
