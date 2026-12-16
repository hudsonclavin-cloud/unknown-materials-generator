@echo off
rem Double-click to start umgen. It opens the explorer page, with a Run button, in your web browser.
rem Keep the window that opens; closing it stops umgen.
title umgen
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\start-umgen.ps1"
echo.
pause
