@echo off
title Outside hospital: few labels test (18 short training runs)
cd /d "%~dp0"
set PY=C:\Users\mkshi\miniconda3\envs\ai_env\python.exe
%PY% src/outside/few_labels_test.py || goto fail
echo FEW LABELS TEST FINISHED
pause
exit /b 0
:fail
echo STOPPED. READ THE LAST LINES ABOVE
pause
exit /b 1
