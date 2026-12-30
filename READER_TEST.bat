@echo off
title Outside hospital: radiologist label test (runs once)
cd /d "%~dp0"
set PY=C:\Users\mkshi\miniconda3\envs\ai_env\python.exe
%PY% src/outside/reader_test.py || goto fail
echo RADIOLOGIST TEST FINISHED
pause
exit /b 0
:fail
echo STOPPED. READ THE LAST LINES ABOVE
pause
exit /b 1
