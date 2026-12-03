@echo off
rem Run a script with Isaac Sim's bundled Python (binary install).
rem Usage: isaac\run.bat isaac\drive_demo.py [args...]
rem Override the install location with ISAACSIM_ROOT.
setlocal
if "%ISAACSIM_ROOT%"=="" set "ISAACSIM_ROOT=C:\isaacsim"
call "%ISAACSIM_ROOT%\python.bat" %*
exit /B %ERRORLEVEL%
