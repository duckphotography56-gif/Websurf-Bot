@echo off
REM Double-click to run the full bot (live web search) and open it in a browser.
REM A language model is optional: see README.md.
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Get it from https://www.python.org/downloads/
  pause
  exit /b 1
)

if "%WEBSURF_PORT%"=="" set WEBSURF_PORT=8765
echo Starting WebSurf on http://localhost:%WEBSURF_PORT%
echo Close this window, or press Ctrl+C, to stop it.
echo.

start "" /b cmd /c "timeout /t 2 >nul & start http://localhost:%WEBSURF_PORT%/"
python server.py --port %WEBSURF_PORT%

echo.
echo WebSurf has stopped.
pause
