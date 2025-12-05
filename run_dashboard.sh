#!/bin/bash
# Quick start script for UK Inflation Forecaster Dashboard

echo "🇬🇧 UK Inflation Forecaster Dashboard"
echo "======================================"
echo ""
echo "Starting Streamlit dashboard..."
echo ""

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "Streamlit is not installed. Installing dependencies..."
    pip install -r requirements.txt
fi

# Run the dashboard
streamlit run app.py

