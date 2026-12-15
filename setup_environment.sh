#!/bin/bash
# Creates a Python virtual environment for HVG_method and installs it in
# editable mode with all its dependencies.

echo "Setting up HVG_method virtual environment..."

if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "Error: Python is not installed or not in PATH"
    echo "Please install Python 3.9 or higher first"
    exit 1
fi

PYTHON_CMD="python3"
if ! command -v python3 &> /dev/null; then
    PYTHON_CMD="python"
fi

if [ -d "venv" ]; then
    echo "Virtual environment 'venv' already exists."
    read -p "Do you want to recreate it? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Using existing virtual environment..."
        source venv/bin/activate
        echo "Virtual environment activated."
        exit 0
    fi
    echo "Removing existing virtual environment..."
    rm -rf venv
fi

echo "Creating Python virtual environment in 'venv' directory..."
$PYTHON_CMD -m venv venv

if [ ! -f "venv/bin/activate" ]; then
    echo "Error creating virtual environment. Please check Python installation."
    exit 1
fi

echo "Activating virtual environment and installing dependencies..."
source venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip

echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

echo "Installing hvg_method in editable mode..."
pip install -e .

echo ""
echo "Setup completed successfully!"
echo ""
echo "Virtual environment: $(pwd)/venv"
echo "To activate it later: source venv/bin/activate"
echo "To run the example case: python examples/run_example.py"
echo "Environment is currently activated for this session."
