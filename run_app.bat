@echo off
REM Double-click this file to start the Nozzle Virtual Lab in your web browser.
setlocal
cd /d "%~dp0"
title Nozzle Virtual Lab

REM Find Python: prefer the official "py" launcher, fall back to python on PATH
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython

echo Checking required packages (the first run can take a minute)...
%PY% -m pip install --quiet --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto piperror

echo.
echo Starting the Nozzle Virtual Lab at http://localhost:8501
echo Keep this window open while you use the app. Close it to stop the app.
echo.
REM Open the browser a few seconds after the server starts
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
%PY% -m streamlit run app.py --server.headless true --browser.gatherUsageStats false
pause
exit /b 0

:nopython
echo Python was not found on this computer.
echo Install Python 3.11 or newer from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" during setup, then double-click this file again.
pause
exit /b 1

:piperror
echo.
echo Installing the packages failed - see the messages above.
echo If Windows opened the Microsoft Store, install Python from https://www.python.org/downloads/ instead.
pause
exit /b 1
