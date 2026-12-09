@echo off
cd /d "%~dp0"
rem PYHOME: the Python 3.12 install folder. Found with the py launcher unless set beforehand.
if not defined PYHOME for /f "delims=" %%i in ('py -3.12 -c "import sys; print(sys.base_exec_prefix)"') do set "PYHOME=%%i"
if not exist "%PYHOME%\pythonw.exe" (
    echo Python 3.12 not found. Install it from python.org, or set PYHOME to its folder.
    pause
    exit /b 1
)
copy /y "%PYHOME%\pythonw.exe" "%~dp0pythonw_audio8voice.exe" >nul
copy /y "%PYHOME%\python312.dll" "%~dp0" >nul
copy /y "%PYHOME%\python3.dll" "%~dp0" >nul
echo home = %PYHOME%> "%~dp0pyvenv.cfg"
echo Relinked.
if not "%~1"=="nopause" pause
