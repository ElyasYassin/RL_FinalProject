@echo off
rem Run a script with Isaac Sim's Python.
rem Usage: isaac\run.bat isaac\drive_demo.py [args...]
rem   Binary install (Isaac Sim 5.1): uses %ISAACSIM_ROOT%\python.bat, default C:\isaacsim.
rem   pip install (Isaac Sim 6.x):     set ISAACSIM_PYTHON to the venv's python.exe, e.g.
rem                                    set ISAACSIM_PYTHON=%USERPROFILE%\isaacsim\env_isaacsim\Scripts\python.exe
setlocal
if not "%ISAACSIM_PYTHON%"=="" (
    "%ISAACSIM_PYTHON%" %*
    exit /B %ERRORLEVEL%
)
if "%ISAACSIM_ROOT%"=="" set "ISAACSIM_ROOT=C:\isaacsim"
call "%ISAACSIM_ROOT%\python.bat" %*
exit /B %ERRORLEVEL%
