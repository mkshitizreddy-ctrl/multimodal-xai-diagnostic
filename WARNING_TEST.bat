@echo off
title Outside hospital: warning test (scoring only)
cd /d "%~dp0"
set PY=%USERPROFILE%\miniconda3\envs\ai_env\python.exe
%PY% src/outside/warning_test.py || goto fail
echo WARNING TEST FINISHED
pause
exit /b 0
:fail
echo STOPPED. READ THE LAST LINES ABOVE
pause
exit /b 1
