@echo off
rem Start Speech Coach (browser app) from the project folder. Close this window to stop it.
title Speech Coach
cd /d "%~dp0"
".venv\Scripts\python.exe" -m speech_coach.web
pause