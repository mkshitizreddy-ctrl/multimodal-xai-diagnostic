@echo off
title Outside hospital: baby test (15 training runs)
cd /d "%~dp0"
set PY=C:\Users\mkshi\miniconda3\envs\ai_env\python.exe
%PY% src/outside/local_age_test.py || goto fail
echo BABY TEST FINISHED
pause
exit /b 0
:fail
echo STOPPED. READ THE LAST LINES ABOVE
pause
exit /b 1
