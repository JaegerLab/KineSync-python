@echo off
rem Double-click to start KineSync. Optional argument: the folder file dialogs open in.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m kinesync %*
