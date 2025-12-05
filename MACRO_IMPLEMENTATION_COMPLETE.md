# Macro Predictors Extension - Implementation Complete ✅

## Summary

Successfully implemented macro predictors extension with MLP neural network, ARIMA baseline, and permutation importance interpretability.

---

## 📁 Files Created

### 1. `macro_data.py` ✅
**Location:** `/Users/raidhrazeen/Desktop/Cursor/Neural Networks/macro_data.py`

**Function:** `load_macro_dataset(cpi_path, macro_dir)`
- Loads CPI headline data
- Loads macro CSV files from `data/macro/`
- Aligns all series to monthly frequency
- Inner-joins on common dates
- Returns DataFrame with: `cpi_yoy`, `oil_price`, `unemployment_rate`, `consumer_confidence`, `money_supply_m4`, `gbp_usd`, `avg_earnings`

### 2. `model_utils.py` (UPDATED) ✅
**Location:** `/Users/raidhrazeen/Desktop/Cursor/Neural Networks/model_utils.py`

**Added Function:** `prepare_tabular_dataset(lookback, forecast_horizon, ...)`
- Creates lagged features for each predictor (lag0, lag1, ..., lagN)
- Target = CPI YoY forecast_horizon months ahead
- Returns tabular 2D dataset (samples, features) for feedforward MLP

### 3. `mlp_model.py` ✅
**Location:** `/Users/raidhrazeen/Desktop/Cursor/Neural Networks/mlp_model.py`

**Functions:**
- `build_mlp_model()` - Builds MLP with dynamic input shape
- `train_mlp_forecaster()` - Trains model and returns metrics

**Architecture:**
- Input: Number of features (dynamic)
- Hidden: 2-3 Dense layers with ReLU
- Output: Single neuron for CPI forecast

### 4. `baseline_models.py` ✅
**Location:** `/Users/raidhrazeen/Desktop/Cursor/Neural Networks/baseline_models.py`

**Functions:**
- `arima_baseline()` - Fits ARIMA with auto-order selection
- `naive_baseline()` - Last value baseline

### 5. `interpretability.py` ✅
**Location:** `/Users/raidhrazeen/Desktop/Cursor/Neural Networks/interpretability.py`

**Function:** `compute_permutation_importance()`
- Computes feature importance using permutation method
- Returns sorted DataFrame with importance scores

### 6. `app.py` (UPDATED) ✅
**Location:** `/Users/raidhrazeen/Desktop/Cursor/Neural Networks/app.py`

**Added Section:** "Macro Predictors Model" (after category section)

### 7. `requirements.txt` (UPDATED) ✅
**Added:** `statsmodels>=0.14.0`

---

## 🎯 Function Signatures

### `load_macro_dataset()` - `macro_data.py`
```python
def load_macro_dataset(
    cpi_path: str,              # 'data/cpi_categories.csv'
    macro_dir: str              # 'data/macro/'
) -> pd.DataFrame:
    """
    Returns DataFrame with columns:
        - cpi_yoy (target)
        - oil_price, unemployment_rate, consumer_confidence,
          money_supply_m4, gbp_usd, avg_earnings
    """
```

### `prepare_tabular_dataset()` - `model_utils.py`
```python
def prepare_tabular_dataset(
    lookback: int,              # e.g., 3 months
    forecast_horizon: int,      # e.g., 1 month ahead
    cpi_path: str = 'data/cpi_categories.csv',
    macro_dir: str = 'data/macro/',
    test_size: float = 0.2      # 20% for testing
) -> (X_train, X_test, y_train, y_test, scaler, feature_names, dates_test):
    """
    Creates lagged features: predictor_lag0, predictor_lag1, ..., predictor_lagN
    Returns 2D tabular arrays for feedforward MLP
    """
```

### `train_mlp_forecaster()` - `mlp_model.py`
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
        - 'metrics': {'rmse': float, 'mae': float}
        - 'feature_names': List of features
    """
```

### `arima_baseline()` - `baseline_models.py`
```python
def arima_baseline(
    cpi_series: pd.Series,
    forecast_horizon: int,
    test_size: float = 0.2,
    auto_order: bool = True
) -> dict:
    """
    Returns dict with:
        - 'test_predictions': ARIMA predictions
        - 'future_forecast': Future forecast
        - 'metrics': {'rmse': float, 'mae': float}
        - 'order': ARIMA order used
    """
```

### `compute_permutation_importance()` - `interpretability.py`
```python
def compute_permutation_importance(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    n_repeats: int = 10
) -> pd.DataFrame:
    """
    Returns DataFrame with:
        - 'feature': Feature name
        - 'importance_mean': Mean importance score
        - 'importance_std': Std deviation
        Sorted by importance (descending)
    """
```

---

## 📊 Dashboard UI Elements

### Macro Predictors Section
**Location:** Main content area, after "Inflation by Category" section  
**Line:** ~684 in `app.py`

**Controls:**
- Lookback (months): 1-12, default 3
- Forecast Horizon (months): 1-12, default 1
- Training Epochs: 10-500, default 100
- "🚀 Run Macro Model" button

### Metrics Display
**Location:** Under "Model Performance Comparison" heading

**Shows 4 metrics in columns:**
1. MLP RMSE
2. MLP MAE
3. ARIMA RMSE
4. ARIMA MAE

### Forecast Comparison Chart
**Location:** Under "Forecast Comparison" heading

**Lines shown:**
- Historical CPI (blue)
- Actual CPI (Test) (green)
- MLP Forecast (orange dashed)
- ARIMA Forecast (red dot-dash)

### Permutation Importance
**Location:** Under "Feature Importance (Permutation Importance)" heading

**Visualizations:**
- Bar chart: Top 6 features with error bars
- Expandable table: All features with importance scores

---

## 📁 Data Requirements

### Macro CSV Files
**Directory:** `data/macro/`

**Required Files:**
1. `oil_price.csv`
2. `unemployment_rate.csv`
3. `consumer_confidence.csv`
4. `money_supply_m4.csv`
5. `gbp_usd.csv`
6. `avg_earnings.csv`

### CSV Format
Each file must have:
- Column 1: `date` or `Date` (datetime)
- Column 2: `value` or `Value` (numeric)

**Example:**
```csv
date,value
2020-01-01,45.2
2020-02-01,46.1
2020-03-01,47.5
```

See `data/macro/README.md` for detailed format requirements.

---

## 🔑 Key Implementation Details

### Lagged Features Construction

**Example with lookback=3 and 6 predictors:**

For each predictor (e.g., `oil_price`):
- `oil_price_lag0` - Current month
- `oil_price_lag1` - 1 month ago
- `oil_price_lag2` - 2 months ago
- `oil_price_lag3` - 3 months ago

**Total features:** 6 predictors × 4 lags = **24 features**

### Data Merging Process

1. Load CPI headline from `cpi_path`
2. Load each macro CSV from `macro_dir`
3. Resample all to monthly frequency
4. Inner-join on common dates (only dates in ALL series)
5. Drop rows with NaN values

### Model Architecture

**MLP:**
- Input: Dynamic (matches number of features)
- Hidden: [64, 32] neurons (configurable)
- Activation: ReLU
- Dropout: 0.2
- Output: 1 neuron (CPI forecast)

**ARIMA:**
- Auto-selects order (p, d, q) using AIC
- Falls back to (1, 1, 1) if needed

### Permutation Importance

- Measures performance drop when feature is permuted
- Higher drop = more important feature
- Helps identify which macro predictors matter most

---

## 📍 UI Element Locations in `app.py`

### Macro Section Start
**Line:** ~684

### Controls
- Lookback input: ~691
- Forecast horizon input: ~698
- Epochs input: ~705
- Run button: ~715

### Metrics Display
**Line:** ~735
- 4-column layout with MLP and ARIMA metrics

### Forecast Chart
**Line:** ~755
- Shows Historical, Actual, MLP Forecast, ARIMA Forecast

### Permutation Importance
**Line:** ~815
- Bar chart of top 6 features
- Full table in expander

---

## ✅ All Requirements Met

1. ✅ Macro data loader (`macro_data.py`)
2. ✅ Tabular dataset preparation (`prepare_tabular_dataset()`)
3. ✅ MLP neural network (`mlp_model.py`)
4. ✅ ARIMA baseline (`baseline_models.py`)
5. ✅ Permutation importance (`interpretability.py`)
6. ✅ Dashboard integration (`app.py`)
7. ✅ Comprehensive documentation

---

## 🚀 Ready to Use!

1. **Prepare macro CSV files** in `data/macro/` directory
2. **Start dashboard:** `streamlit run app.py`
3. **Navigate to** "Macro Predictors Model" section
4. **Click** "Run Macro Model" button
5. **View** results, metrics, and feature importance

---

## 📝 Notes

- All functions are well-documented with clear comments
- Error handling for missing macro files
- Backward compatible with existing functionality
- Dark theme styling maintained
- Feature importance helps understand model behavior

