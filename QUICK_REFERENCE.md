# Quick Reference - Multivariate LSTM Implementation

## ✅ Implementation Complete

All requirements have been implemented. Here's what you need to know:

---

## 📁 New Files Created

1. **`model_utils.py`** - Data preparation utilities
   - `prepare_dataset()` - Prepares multivariate dataset
   - `naive_forecast()` - Naive baseline
   - `compute_metrics()` - RMSE/MAE calculation

2. **`model_trainer.py`** - Model training functions
   - `build_lstm_model()` - Dynamic LSTM builder
   - `train_and_forecast()` - Main training function with metrics

---

## 🔑 Key Function Signatures

### `prepare_dataset()` - `model_utils.py`
```python
def prepare_dataset(
    lookback: int,
    forecast_horizon: int,
    use_category_features: bool = False,
    selected_categories: list[str] | None = None,
    data_path: str = 'data/cpi_categories.csv',
    test_size: float = 0.2
) -> (X_train, y_train, X_test, y_test, scaler, feature_names)
```

**Behavior:**
- Headline CPI = **TARGET** (always)
- If `use_category_features=False`: Univariate (headline only as input)
- If `use_category_features=True`: Multivariate (headline + categories as input)
- Returns LSTM-ready arrays with proper scaling

### `train_and_forecast()` - `model_trainer.py`
```python
def train_and_forecast(
    lookback: int,
    forecast_horizon: int,
    lstm_units: int = 50,
    epochs: int = 100,
    use_category_features: bool = False,
    selected_categories: list[str] | None = None,
    ...
) -> dict  # Contains model, metrics, forecasts
```

**Returns metrics:**
- `'lstm_rmse'`, `'lstm_mae'`
- `'naive_rmse'`, `'naive_mae'`

---

## 🎯 Category Features

**Source:** `data/cpi_categories.csv`

**Target (always):** `Headline`

**Features (when enabled):** All columns except `Date` and `Headline`:
- Food and non-alcoholic beverages
- Alcohol and tobacco
- Clothing and footwear
- Housing, water, electricity, gas and other fuels
- Furniture, household equipment and maintenance
- Health
- Transport
- Communication
- Recreation and culture
- Education
- Restaurants and hotels
- Miscellaneous goods and services

---

## 🖥️ Dashboard UI Elements

### 1. Toggle Checkbox
**Location:** Sidebar → "Model Features" section  
**Line:** 162 in `app.py`  
**Label:** "Use CPI category features in model"

### 2. Metrics Display
**Location:** Main content → "Model Performance Metrics"  
**Lines:** 424-453 in `app.py`  
**Shows:**
- LSTM RMSE
- LSTM MAE
- Naive RMSE
- Naive MAE
- Improvement percentage

### 3. Forecast Chart
**Location:** Main content → "Forecast Visualization"  
**Lines:** 498-512 in `app.py`  
**Legend:**
- "Historical CPI" (blue line)
- "LSTM Forecast" (orange dashed line)

---

## 🚀 Usage

1. **In Dashboard:**
   - Check "Use CPI category features in model"
   - Select categories
   - Generate forecast
   - View metrics

2. **In Code:**
```python
from model_trainer import train_and_forecast

result = train_and_forecast(
    lookback=5,
    forecast_horizon=1,
    use_category_features=True,
    selected_categories=['Food and non-alcoholic beverages', 'Transport']
)

print(result['metrics'])  # {'lstm_rmse': ..., 'naive_rmse': ...}
```

---

## ✅ All Requirements Met

- ✅ Data prep function with multivariate support
- ✅ LSTM model with dynamic input shape
- ✅ Naive baseline comparison
- ✅ Dashboard toggle for category features
- ✅ Metrics display (LSTM vs Naive)
- ✅ Forecast visualization with clear labels
- ✅ Clean, documented code

---

Ready to use! 🎉

