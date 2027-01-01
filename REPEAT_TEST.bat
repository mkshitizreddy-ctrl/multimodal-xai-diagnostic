@echo off
title Outside hospital: repeat test (scoring only)
cd /d "%~dp0"
set PY=C:\Users\mkshi\miniconda3\envs\ai_env\python.exe
%PY% src/outside/repeat_test.py || goto fail
echo REPEAT TEST FINISHED
pause
exit /b 0
:fail
echo STOPPED. READ THE LAST LINES ABOVE
pause
exit /b 1
