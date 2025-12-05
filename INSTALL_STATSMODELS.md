# Installing statsmodels Package

## Error Message
```
ModuleNotFoundError: No module named 'statsmodels'
```

## Solution

The `statsmodels` package is required for the ARIMA baseline model. Install it using one of the following methods:

### Option 1: Using pip (Recommended)
```bash
pip install statsmodels
```

### Option 2: Install from requirements.txt
```bash
cd "/Users/raidhrazeen/Desktop/Cursor/Neural Networks"
pip install -r requirements.txt
```

### Option 3: If using conda
```bash
conda install -c conda-forge statsmodels
```

## After Installation

1. **Restart your Streamlit app** if it's currently running
2. The macro predictors model should now work properly

## Verify Installation

To verify statsmodels is installed correctly:
```bash
python3 -c "import statsmodels; print('statsmodels version:', statsmodels.__version__)"
```

If this command succeeds, statsmodels is installed and ready to use!

