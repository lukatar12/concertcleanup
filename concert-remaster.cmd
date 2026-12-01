@echo off
rem Runs the concert-remaster CLI from any folder, e.g.  concert-remaster.cmd C:	apesecital.mp4 --preset solo-piano
uv run --project "%~dp0." concert-remaster %*
