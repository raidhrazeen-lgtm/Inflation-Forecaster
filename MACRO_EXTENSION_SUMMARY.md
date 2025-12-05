# Macro Predictors Extension - Implementation Summary

## Overview

Successfully extended the UK Inflation Forecaster to include macroeconomic predictors, MLP neural network model, ARIMA baseline, and permutation importance for interpretability.

## Files Created

### 1. `macro_data.py` ✅
**Purpose:** Load and merge macroeconomic data with CPI

**Key Function:**
```python
def load_macro_dataset(cpi_path: str, macro_dir: str) -> pd.DataFrame:
    """
    Loads CPI and macro series, aligns to monthly frequency, inner-joins on dates
    
    Returns:
        DataFrame with columns: cpi_yoy, oil_price, unemployment_rate, 
        consumer_confidence, money_supply_m4, gbp_usd, avg_earnings
    """
```

**Behavior:**
- Loads headline CPI from `cpi_path`
- Loads all macro CSV files from `macro_dir`
- Resamples to monthly frequency
- Inner-joins on common dates
- Returns clean DataFrame ready for modeling

### 2. `model_utils.py` (UPDATED) ✅
**Added Function:**
```python
def prepare_tabular_dataset(lookback: int, forecast_horizon: int, ...) -> tuple:
    """
    Builds tabular dataset with lagged features
    
    Creates lagged features for each predictor (lag0, lag1, ..., lagN)
    Target = CPI YoY forecast_horizon months ahead
    
    Returns:
        (X_train, X_test, y_train, y_test, scaler, feature_names, dates_test)
    """
```

**Feature Construction:**
- For each predictor, creates features: `predictor_lag0`, `predictor_lag1`, ..., `predictor_lagN`
- Example: `oil_price_lag0`, `oil_price_lag1`, `oil_price_lag2`, etc.
- Result is 2D tabular format (samples, features) for feedforward MLP

### 3. `mlp_model.py` ✅
**Purpose:** Multi-Layer Perceptron neural network for tabular data

**Key Functions:**
- `build_mlp_model()` - Builds MLP with configurable hidden layers
- `train_mlp_forecaster()` - Main training function

**Architecture:**
- Input layer: matches number of features (dynamic)
- Hidden layers: 2-3 Dense layers with ReLU activation
- Dropout: Optional regularization
- Output: Single neuron for CPI forecast

### 4. `baseline_models.py` ✅
**Purpose:** Baseline models for comparison

**Key Functions:**
- `arima_baseline()` - Fits ARIMA model with auto-order selection
- `naive_baseline()` - Last value baseline

**ARIMA Features:**
- Auto-selects optimal order using AIC
- Falls back to (1,1,1) if auto-selection fails
- Forecasts on test set + future horizon

### 5. `interpretability.py` ✅
**Purpose:** Model interpretability tools

**Key Function:**
```python
def compute_permutation_importance(model, X_test, y_test, feature_names, ...):
    """
    Computes permutation importance for each feature
    
    Returns:
        DataFrame with features and importance scores, sorted by importance
    """
```

**Interpretation:**
- Higher importance = more influential feature
- Measures performance drop when feature is permuted
- Helps identify which macro predictors matter most

### 6. `app.py` (UPDATED) ✅
**Added Section:** "Macro Predictors Model"

**Features:**
- Controls for lookback, forecast horizon, epochs
- "Run Macro Model" button
- Metrics display: MLP RMSE, MLP MAE, ARIMA RMSE, ARIMA MAE
- Forecast comparison chart: Actual vs MLP vs ARIMA
- Permutation importance bar chart (top 6 features)
- Feature importance table

## Data Requirements

### Macro CSV Files Location
**Directory:** `data/macro/`

### Required Files:
1. `oil_price.csv`
2. `unemployment_rate.csv`
3. `consumer_confidence.csv`
4. `money_supply_m4.csv`
5. `gbp_usd.csv`
6. `avg_earnings.csv`

### CSV Format:
Each file must have:
- Column 1: `date` or `Date` (datetime)
- Column 2: `value` or `Value` (numeric)
- Monthly frequency recommended

**Example:**
```csv
date,value
2020-01-01,45.2
2020-02-01,46.1
2020-03-01,47.5
```

## Function Signatures

### `load_macro_dataset()`
```python
def load_macro_dataset(
    cpi_path: str,              # e.g., 'data/cpi_categories.csv'
    macro_dir: str              # e.g., 'data/macro/'
) -> pd.DataFrame:
    """
    Returns DataFrame with datetime index and columns:
        - cpi_yoy (target)
        - oil_price, unemployment_rate, consumer_confidence,
          money_supply_m4, gbp_usd, avg_earnings
    """
```

### `prepare_tabular_dataset()`
```python
def prepare_tabular_dataset(
    lookback: int,              # Number of lags (e.g., 3)
    forecast_horizon: int,      # Months ahead (e.g., 1)
    cpi_path: str = 'data/cpi_categories.csv',
    macro_dir: str = 'data/macro/',
    test_size: float = 0.2      # 20% for testing
) -> tuple:
    """
    Returns:
        (X_train, X_test, y_train, y_test, scaler, feature_names, dates_test)
        - X_train: (n_train, n_features) - tabular format
        - feature_names: List with lagged feature names
    """
```

### `train_mlp_forecaster()`
```python
def train_mlp_forecaster(
    lookback: int,
    forecast_horizon: int,
    hidden_layers: list = [64, 32],
    epochs: int = 100,
    ...
) -> dict:
    """
    Returns dict with:
        - 'model': Trained MLP
        - 'test_predictions': Predictions on test set
        - 'metrics': {'rmse': ..., 'mae': ...}
        - 'feature_names': List of features used
    """
```

### `arima_baseline()`
```python
def arima_baseline(
    cpi_series: pd.Series,
    forecast_horizon: int,
    test_size: float = 0.2,
    auto_order: bool = True
) -> dict:
    """
    Returns dict with:
        - 'test_predictions': ARIMA predictions on test set
        - 'future_forecast': Forecast for next periods
        - 'metrics': {'rmse': ..., 'mae': ...}
        - 'order': ARIMA order used
    """
```

### `compute_permutation_importance()`
```python
def compute_permutation_importance(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    n_repeats: int = 10
) -> pd.DataFrame:
    """
    Returns DataFrame with columns:
        - 'feature': Feature name
        - 'importance_mean': Mean importance score
        - 'importance_std': Std deviation
        Sorted by importance (descending)
    """
```

## Dashboard UI Locations

### Macro Predictors Section
**Location:** Main content area, after "Inflation by Category" section

**Controls:**
- Lookback (months): Number input (1-12, default: 3)
- Forecast Horizon (months): Number input (1-12, default: 1)
- Training Epochs: Number input (10-500, default: 100)
- "Run Macro Model" button

### Metrics Display
**Location:** Under "Model Performance Comparison" heading

**Shows 4 metrics:**
1. MLP RMSE
2. MLP MAE
3. ARIMA RMSE
4. ARIMA MAE

### Forecast Chart
**Location:** Under "Forecast Comparison" heading

**Shows:**
- Historical CPI (blue line)
- Actual CPI (Test) (green line)
- MLP Forecast (orange dashed)
- ARIMA Forecast (red dot-dash)

### Permutation Importance
**Location:** Under "Feature Importance" heading

**Shows:**
- Bar chart of top 6 features
- Full table in expandable section

## How Lagged Features Work

**Example with lookback=3:**

For each predictor (e.g., `oil_price`), creates:
- `oil_price_lag0` - Current month value
- `oil_price_lag1` - 1 month ago
- `oil_price_lag2` - 2 months ago
- `oil_price_lag3` - 3 months ago

**Total features:** (number of predictors) × (lookback + 1)

With 6 predictors and lookback=3:
- 6 predictors × 4 lags = 24 features
- Plus possibly additional features if needed

## Model Comparison

**MLP Model:**
- Uses tabular dataset with lagged macro features
- Feedforward neural network
- Can capture non-linear relationships

**ARIMA Baseline:**
- Traditional time series model
- Uses only CPI history
- Good baseline for comparison

## Permutation Importance Interpretation

**Higher score = More important feature**

- Shows which macro predictors are most influential
- Helps understand what drives inflation forecasts
- Can guide feature selection

## Documentation

All functions are well-commented explaining:
- How macro data is merged
- How lagged features are constructed
- How targets are created
- What baselines represent
- How to interpret importance scores

## Next Steps

1. **Prepare Macro CSV Files:**
   - Create `data/macro/` directory
   - Add CSV files with `date` and `value` columns

2. **Test the System:**
   - Run dashboard
   - Click "Run Macro Model"
   - View results and feature importance

3. **Customize:**
   - Adjust lookback periods
   - Modify MLP architecture (hidden layers)
   - Add more macro predictors

