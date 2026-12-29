@echo off
rem Double-click this file to open the control screen for the paper trading app.
cd /d "%~dp0"
title Trading app control screen

rem Find a copy of Python that has the packages this app needs.
set "PY="
call :try "venv\Scripts\python.exe"
call :try ".venv\Scripts\python.exe"
call :try py -3.14
call :try py
call :try python
if defined PY goto run

echo.
echo  Could not find a copy of Python with the packages this app needs.
echo  In VS Code, open a terminal in this folder and run:
echo.
echo      python -m pip install -r requirements.txt
echo.
echo  Then double-click this file again.
echo.
pause
exit /b 1

:run
%PY% control_screen.py %*
if errorlevel 1 pause
exit /b

:try
if defined PY exit /b
%* -c "import alpaca, dotenv, openai, pandas, requests" >nul 2>nul
if not errorlevel 1 set PY=%*
exit /b
