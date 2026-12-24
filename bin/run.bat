@echo off
rem Pheasant NMR for Windows (tried on Windows 11 with Python 3.12). Double-click run.bat:
rem   the first time it makes the environment %USERPROFILE%\.venvs\pheasant from the wheel (and models\) in this folder, then it starts Pheasant NMR;
rem   the page opens in the browser. Close this window, or press Ctrl-C in it, to stop Pheasant NMR.
rem   run.bat --install   installs again (after a new wheel); other arguments go to pheasant (e.g. run.bat --port 8766, run.bat selftest).
rem Needs Python 3.10 to 3.13 from python.org (3.12 is tried first; a newer one such as 3.15 is not used) ("Add python.exe to PATH" ticked). The work is done by install.py (it checks the Python packages and asks before it installs). Without Developer Mode (Settings - System - For developers) Windows refuses
rem the links of combined projects; everything else runs. WSL2 (Linux inside Windows) with bin/install.sh is the other way.
setlocal
set "ENV=%USERPROFILE%\.venvs\pheasant"
set "PY=%ENV%\Scripts\python.exe"
if /i "%~1"=="--install" goto install
if exist "%PY%" goto run

:install
set "BASE="
where py >nul 2>nul && (
  for %%V in (3.12 3.11 3.13 3.10) do if not defined BASE (
    py -%%V -c "import sys" >nul 2>nul && set "BASE=py -%%V"
  )
)
if not defined BASE (
  where python >nul 2>nul && set "BASE=python"
)
if not defined BASE (
  echo No Python was found. Install Python 3.12 from python.org ^(tick "Add python.exe to PATH"^) and run this file again.
  pause
  exit /b 1
)
echo Using: %BASE%
if exist "%~dp0install.py" (set "INST=%~dp0install.py") else (set "INST=%~dp0bin\install.py")
if not exist "%INST%" (
  echo install.py was not found next to run.bat or in bin\ of %~dp0
  pause
  exit /b 1
)
%BASE% "%INST%" --prefix "%ENV%"
if errorlevel 1 (
  pause
  exit /b 1
)
if /i "%~1"=="--install" (
  pause
  exit /b 0
)

:run
"%PY%" -X utf8 -m pheasant_nmr.cli %*
if errorlevel 1 pause
