@echo off
setlocal
pushd "%~dp0" || goto location_error
if not exist results mkdir results
echo Starting the analyzer. Please leave this window open.
call :launch >"results\startup.log" 2>&1
if errorlevel 1 goto failed
popd
exit /b 0

:launch
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" exit /b 1
".venv\Scripts\python.exe" -c "import cv2,numpy"
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -X faulthandler -u analyzer.py
if not "%errorlevel%"=="0" exit /b 1
exit /b 0

:failed
type "results\startup.log"
echo Analyzer stopped unexpectedly. Details are in results\startup.log
popd
pause
exit /b 1

:location_error
echo Could not open the analyzer folder.
pause
exit /b 1
