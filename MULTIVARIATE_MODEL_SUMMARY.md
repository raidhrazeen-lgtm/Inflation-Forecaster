# Multivariate LSTM Model - Implementation Summary

## Overview

Successfully upgraded the UK Inflation Forecaster to support **multivariate LSTM** using CPI category features. The model can now optionally use headline CPI + selected categories as input features, with naive baseline comparison for model evaluation.

## Files Created/Updated

### New Files
1. **`model_utils.py`** - Data preparation utilities for multivariate dataset
   - `prepare_dataset()` - Prepares train/test splits with optional category features
   - `naive_forecast()` - Generates naive baseline predictions
   - `compute_metrics()` - Calculates RMSE and MAE

2. **`model_trainer.py`** - Model training and forecasting functions
   - `build_lstm_model()` - Builds LSTM with dynamic input shape
   - `train_and_forecast()` - Main training function with metrics

### Updated Files
1. **`app.py`** - Dashboard UI updates
   - Added toggle for category features
   - Updated metrics display (LSTM vs Naive)
   - Enhanced forecast visualization

## Key Function Signatures

### 1. `prepare_dataset()` in `model_utils.py`

```python
def prepare_dataset(lookback: int, 
                   forecast_horizon: int,
                   use_category_features: bool = False,
                   selected_categories: list[str] | None = None,
                   data_path: str = 'data/cpi_categories.csv',
                   test_size: float = 0.2) -> tuple:
    """
    Returns:
        (X_train, y_train, X_test, y_test, scaler, feature_names)
        - X_train: (n_train, lookback, n_features)
        - y_train: (n_train, forecast_horizon)
        - X_test: (n_test, lookback, n_features)
        - y_test: (n_test, forecast_horizon)
        - scaler: ScalerWrapper object
        - feature_names: List of feature column names
    """
```

**Behavior:**
- Loads from `data/cpi_categories.csv`
- Headline CPI is always the TARGET variable
- If `use_category_features=False`: Uses only headline as input (univariate)
- If `use_category_features=True`: Uses headline + selected categories as input (multivariate)
- Scales features using MinMaxScaler
- Train/test split: Last 20% for testing (time-series appropriate)

### 2. `train_and_forecast()` in `model_trainer.py`

```python
def train_and_forecast(lookback: int,
                      forecast_horizon: int,
                      lstm_units: int = 50,
                      epochs: int = 100,
                      use_category_features: bool = False,
                      selected_categories: list[str] | None = None,
                      data_path: str = 'data/cpi_categories.csv',
                      test_size: float = 0.2,
                      batch_size: int = 32,
                      validation_split: float = 0.2,
                      verbose: int = 0) -> dict:
    """
    Returns:
        dict with keys:
            - 'model': Trained Keras model
            - 'test_predictions': LSTM predictions on test set
            - 'final_forecast': Forecast for next periods
            - 'metrics': {
                'lstm_rmse': float,
                'lstm_mae': float,
                'naive_rmse': float,
                'naive_mae': float
            }
            - 'test_dates', 'forecast_dates': Date indices
    """
```

**Behavior:**
- Calls `prepare_dataset()` to get train/test data
- Builds LSTM with dynamic input shape (supports 1 to N features)
- Trains model on training set
- Evaluates on test set
- Generates naive baseline predictions
- Computes and returns LSTM vs Naive metrics

### 3. LSTM Model Architecture

```python
def build_lstm_model(input_shape: tuple,  # (lookback, n_features)
                    forecast_horizon: int,
                    lstm_units: int = 50,
                    dropout: float = 0.2) -> Sequential:
    """
    Builds 3-layer LSTM with dynamic input shape support
    - Works for both univariate (n_features=1) and multivariate (n_features>1)
    """
```

## Category Features

### Which Columns Are Treated as Category Features?

All columns in `data/cpi_categories.csv` EXCEPT:
- `Date` (used as index)
- `Headline` (used as target variable)

**Available Category Columns:**
1. Food and non-alcoholic beverages
2. Alcohol and tobacco
3. Clothing and footwear
4. Housing, water, electricity, gas and other fuels
5. Furniture, household equipment and maintenance
6. Health
7. Transport
8. Communication
9. Recreation and culture
10. Education
11. Restaurants and hotels
12. Miscellaneous goods and services

**How to Add More Features Later:**
Simply add columns to `data/cpi_categories.csv` and they'll be available for selection. The model dynamically adapts to any number of features.

## Dashboard UI Updates

### 1. Toggle Location

**Location:** Sidebar → "Model Features" section

**Control:**
```
[ ] Use CPI category features in model
```

- When **unchecked**: Uses univariate model (headline only) - backward compatible
- When **checked**: Uses multivariate model (headline + selected categories)

### 2. Metrics Display Location

**Location:** Main content area, right after forecast generation, under "Model Performance Metrics" heading

**Display Format:**
```
┌─────────────┬─────────────┬─────────────┬─────────────┐
│ LSTM RMSE   │ LSTM MAE    │ Naive RMSE  │ Naive MAE   │
│ 0.234       │ 0.189       │ 0.312       │ 0.245       │
└─────────────┴─────────────┴─────────────┴─────────────┘
```

Plus an info box showing improvement percentage:
```
📊 LSTM improvement over naive baseline: RMSE +25.0%, MAE +22.9%
```

### 3. Forecast Visualization

**Location:** Main content area, under "Forecast Visualization" heading

**Chart Elements:**
- **"Historical CPI"** - Solid blue line with markers (existing historical data)
- **"LSTM Forecast"** - Dashed orange line with markers (model predictions)
- **90% Confidence Interval** - Shaded area around forecast (if available)

**Legend:**
- Clear labels: "Historical CPI" vs "LSTM Forecast"
- Works for both univariate and multivariate modes

## Model Configuration Options

### Easy to Modify:

1. **Train/Test Split:**
   - Change `test_size` parameter in `prepare_dataset()` (default: 0.2 = 20%)

2. **Which Categories to Include:**
   - Set `selected_categories` parameter
   - If `None`, uses all available categories

3. **Disable Multivariate:**
   - Set `use_category_features=False` (default behavior)

4. **Add More Features Later:**
   - Add columns to `data/cpi_categories.csv`
   - They'll automatically be available for selection

## Usage Examples

### Univariate Mode (Backward Compatible)
```python
from model_trainer import train_and_forecast

result = train_and_forecast(
    lookback=5,
    forecast_horizon=1,
    use_category_features=False  # Only headline CPI
)
```

### Multivariate Mode (All Categories)
```python
result = train_and_forecast(
    lookback=5,
    forecast_horizon=1,
    use_category_features=True,
    selected_categories=None  # Uses all categories
)
```

### Multivariate Mode (Selected Categories)
```python
result = train_and_forecast(
    lookback=5,
    forecast_horizon=1,
    use_category_features=True,
    selected_categories=['Food and non-alcoholic beverages', 'Transport']
)
```

## Metrics Interpretation

- **LSTM RMSE/MAE**: Model performance on test set
- **Naive RMSE/MAE**: Baseline performance (last value repeated)
- **Positive improvement %**: LSTM is better than naive
- **Negative improvement %**: Naive is better (model may need tuning)

## Data Requirements

- **File:** `data/cpi_categories.csv`
- **Required Columns:**
  - `Date` (datetime index)
  - `Headline` (target variable)
  - Category columns (optional, for features)
- **Format:** CSV with date column and numeric values

## Testing

To test the implementation:

```bash
# Test data preparation
python3 model_utils.py

# Test model training
python3 model_trainer.py

# Run dashboard
streamlit run app.py
```

## Notes

1. **Backward Compatibility**: All existing functionality preserved
2. **Dynamic Feature Support**: Model adapts to any number of input features
3. **Annual Data**: Currently uses annual CPI data (can be extended to monthly/quarterly)
4. **Naive Baseline**: Simple "last value" baseline for comparison
5. **Scaler Reuse**: Scaler objects are returned for inverse transformation during forecasting

