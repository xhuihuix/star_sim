@echo off
rem ============================================================================
rem StarSim GUI one-click launcher for Windows.
rem
rem Double-click this file to start the GUI. The script automatically finds a
rem Python interpreter that has PySide6, pyqtgraph and the numeric/IO
rem dependencies installed, then runs scripts\launch_gui.py with the project's
rem src\ directory on PYTHONPATH.
rem
rem Optional:
rem   set STAR_SIM_PYTHON=C:\path\to\python.exe   force a specific interpreter
rem   launch_gui.bat --check                       only verify the environment
rem ============================================================================
setlocal EnableExtensions
chcp 65001 >nul 2>&1

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "PYTHON_EXE="

rem 1) Explicit override.
if defined STAR_SIM_PYTHON call :try_python "%STAR_SIM_PYTHON%"

rem 2) Currently activated virtual / conda environment.
if defined VIRTUAL_ENV call :try_python "%VIRTUAL_ENV%\Scripts\python.exe"
if defined CONDA_PREFIX call :try_python "%CONDA_PREFIX%\python.exe"

rem 3) Project-local virtual environments.
call :try_python "%SCRIPT_DIR%.venv\Scripts\python.exe"
call :try_python "%SCRIPT_DIR%venv\Scripts\python.exe"

rem 4) Known conda environment used by this project.
call :try_python "D:\application\miniconda3\envs\day-star-flow\python.exe"
call :try_python "%USERPROFILE%\.conda\envs\day-star-flow\python.exe"

rem 5) Any Python on PATH that already has the GUI dependencies.
for %%P in (python python3 py) do call :try_python "%%~$PATH:P"

if not defined PYTHON_EXE (
    echo.
    echo [StarSim] No suitable Python interpreter was found.
    echo.
    echo [StarSim] Install the GUI dependencies first, for example:
    echo.
    echo     python -m pip install -e ".[gui]"
    echo.
    echo [StarSim] Or set STAR_SIM_PYTHON to the interpreter you want to use.
    echo.
    pause
    exit /b 1
)

echo [StarSim] Using Python: %PYTHON_EXE%

if /i "%~1"=="--check" (
    echo [StarSim] Environment check passed.
    exit /b 0
)

echo [StarSim] Starting GUI...
if defined PYTHONPATH (
    set "PYTHONPATH=%SCRIPT_DIR%src;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%SCRIPT_DIR%src"
)
"%PYTHON_EXE%" "%SCRIPT_DIR%scripts\launch_gui.py" %*

set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [StarSim] GUI exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%

:try_python
rem Accept the first candidate that is Python 3.10+ and imports all GUI deps.
if defined PYTHON_EXE exit /b 0
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 exit /b 0
"%~1" -c "import numpy, scipy, tifffile, PIL, PySide6, pyqtgraph" >nul 2>&1
if errorlevel 1 exit /b 0
set "PYTHON_EXE=%~1"
exit /b 0
