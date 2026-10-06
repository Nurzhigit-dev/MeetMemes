@echo off
setlocal
cd /d "%~dp0"
title MeetFX

if exist ".venv\installed_v2.txt" goto run

echo First run: setting things up. This takes a minute or two...
if exist ".venv\Scripts\python.exe" goto install

set "PYVER="
for %%V in (3.12 3.11 3.13 3.14 3.10) do if not defined PYVER (py -%%V -c "import sys" >nul 2>&1 && set "PYVER=%%V")
if not defined PYVER goto nopython
echo Using Python %PYVER%
py -%PYVER% -m venv .venv || goto fail

:install
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
echo ok> ".venv\installed_v2.txt"

:run
".venv\Scripts\python.exe" -m meetfx %*
if errorlevel 1 pause
exit /b

:nopython
echo.
echo Couldn't find Python 3.10 - 3.14. Install it from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH"), then double-click run.bat again.
pause
exit /b 1

:fail
echo.
echo Setup failed - see the messages above. Fix the problem and run this again.
pause
exit /b 1
