@echo off
setlocal EnableExtensions

cd /d "%~dp0"
if errorlevel 1 (
    echo ERROR: Could not open the dosbox-voice project folder.
    goto :failure
)

set "VENV_PYTHON=%CD%\.venv\Scripts\python.exe"
set "NEW_VENV=0"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

if not exist "%VENV_PYTHON%" (
    echo [setup] Creating .venv with Python 3.12 or 3.11...
    call :create_venv
    if errorlevel 1 goto :failure
    set "NEW_VENV=1"
)

if not exist "%VENV_PYTHON%" (
    echo ERROR: Virtual environment creation completed without producing:
    echo        "%VENV_PYTHON%"
    goto :failure
)

if "%NEW_VENV%"=="1" (
    echo [setup] Updating pip...
    "%VENV_PYTHON%" -m pip install --disable-pip-version-check --quiet --upgrade pip
    if errorlevel 1 (
        echo ERROR: Could not update pip in .venv.
        goto :failure
    )
)

echo [setup] Installing or refreshing dosbox-voice...
"%VENV_PYTHON%" -m pip install --disable-pip-version-check --quiet --upgrade --upgrade-strategy only-if-needed --editable "."
if errorlevel 1 (
    echo ERROR: Project installation failed. Check the messages above and your internet connection.
    goto :failure
)

set "PREPARE_MODEL=1"
for %%A in (%*) do (
    if /I "%%~A"=="--check-config" set "PREPARE_MODEL=0"
    if /I "%%~A"=="--prepare-model" set "PREPARE_MODEL=0"
    if /I "%%~A"=="--help" set "PREPARE_MODEL=0"
    if /I "%%~A"=="-h" set "PREPARE_MODEL=0"
    if /I "%%~A"=="--version" set "PREPARE_MODEL=0"
)

if "%PREPARE_MODEL%"=="1" (
    echo [setup] Preparing and verifying the configured Whisper model...
    "%VENV_PYTHON%" -m dosbox_voice --prepare-model %*
    if errorlevel 1 (
        echo ERROR: Whisper model preparation failed. The live app was not started.
        goto :failure
    )
)

echo [start] Launching dosbox-voice...
"%VENV_PYTHON%" -m dosbox_voice %*
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" (
    echo ERROR: dosbox-voice exited with code %APP_EXIT%.
    goto :failure
)

exit /b 0

:create_venv
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)" >nul 2>&1
    if not errorlevel 1 (
        echo [setup] Using Python 3.12 from the py launcher.
        py -3.12 -m venv ".venv"
        if errorlevel 1 exit /b 1
        exit /b 0
    )

    py -3.11 -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)" >nul 2>&1
    if not errorlevel 1 (
        echo [setup] Using Python 3.11 from the py launcher.
        py -3.11 -m venv ".venv"
        if errorlevel 1 exit /b 1
        exit /b 0
    )
)

call :try_python_exe "%LocalAppData%\Programs\Python\Python312\python.exe" "3.12"
if not errorlevel 1 exit /b 0

call :try_python_exe "%LocalAppData%\Programs\Python\Python311\python.exe" "3.11"
if not errorlevel 1 exit /b 0

echo ERROR: Python 3.12 or 3.11 was not found.
echo        Install 64-bit Python from https://www.python.org/downloads/windows/
echo        and enable the Python launcher, or use the default per-user install location.
exit /b 1

:try_python_exe
if not exist "%~1" exit /b 1
"%~1" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == tuple(map(int, '%~2'.split('.'))) else 1)" >nul 2>&1
if errorlevel 1 exit /b 1
echo [setup] Using Python %~2 at "%~1".
"%~1" -m venv ".venv"
exit /b %ERRORLEVEL%

:failure
echo.
echo Setup or startup failed. Review the error above.
pause
exit /b 1
