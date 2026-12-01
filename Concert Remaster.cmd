@echo off
rem Starts the desktop app from any folder. Extra arguments are passed through.
cd /d "%~dp0"
uv run concert-remaster gui %*
if errorlevel 1 pause
