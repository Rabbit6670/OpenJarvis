@echo off
rem Opens Jarvis in its own window. Starts the background app first if it is not running
rem (tray icon near the clock + floating orb; right-click either for options).
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m openjarvis.ultron_desktop --open
