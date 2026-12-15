@echo off
REM Creates a Python virtual environment for HVG_method and installs it in
REM editable mode with all its dependencies (Windows).

echo Setting up HVG_method virtual environment...

python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.9 or higher first
    exit /b 1
)

if exist "venv" (
    echo Virtual environment 'venv' already exists.
    choice /M "Do you want to recreate it"
    if errorlevel 2 goto :activate_existing
    echo Removing existing virtual environment...
    rmdir /s /q venv
)

echo Creating Python virtual environment in 'venv' directory...
python -m venv venv

if not exist "venv\Scripts\activate.bat" (
    echo Error creating virtual environment. Please check Python installation.
    exit /b 1
)

echo Activating virtual environment and installing dependencies...
call venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies from requirements.txt...
pip install -r requirements.txt

echo Installing hvg_method in editable mode...
pip install -e .

echo.
echo Setup completed successfully!
echo.
echo Virtual environment: %CD%\venv
echo To activate it later: venv\Scripts\activate.bat
echo To run the example case: python examples\run_example.py
echo Environment is currently activated for this session.
goto :end

:activate_existing
echo Using existing virtual environment...
call venv\Scripts\activate.bat
echo Virtual environment activated.

:end
pause
