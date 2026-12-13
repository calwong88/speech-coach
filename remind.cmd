@echo off
rem Daily practice reminder: run from the project folder, log every run to data\reminder.log.
cd /d "%~dp0"
if not exist data mkdir data
".venv\Scripts\python.exe" -m speech_coach.remind >> "data\reminder.log" 2>&1