# Multivariate LSTM Model - Implementation Complete ✅

## Summary

Successfully implemented multivariate LSTM forecasting with CPI category features, naive baseline comparison, and dashboard integration.

## Files Created

### 1. `model_utils.py` ✅
**Purpose:** Data preparation utilities for multivariate dataset

**Key Functions:**
- `prepare_dataset()` - Prepares train/test data with optional category features
- `naive_forecast()` - Generates naive baseline predictions  
- `compute_metrics()` - Calculates RMSE and MAE

**Function Signature:**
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
    """
```

### 2. `model_trainer.py` ✅
**Purpose:** Model training and forecasting with multivariate support

**Key Functions:**
- `build_lstm_model()` - Builds LSTM with dynamic input shape (supports 1-N features)
- `train_and_forecast()` - Main training function with naive baseline comparison

**Function Signature:**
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
        dict with keys: 'model', 'metrics', 'final_forecast', 'test_predictions', etc.
        Metrics include: 'lstm_rmse', 'lstm_mae', 'naive_rmse', 'naive_mae'
    """
```

## Files Updated

### 3. `app.py` ✅
**Updates:**
- Added toggle checkbox: "Use CPI category features in model"
- Updated metrics display to show LSTM vs Naive comparison
- Enhanced forecast visualization with "Historical CPI" vs "LSTM Forecast" labels
- Integrated multivariate model training

## Implementation Details

### 1. Data Preparation (`model_utils.py`)

**Behavior:**
- ✅ Loads from `data/cpi_categories.csv`
- ✅ Headline CPI is always the **TARGET** variable
- ✅ If `use_category_features=False`: Uses only headline as input (univariate, 1 feature)
- ✅ If `use_category_features=True`: Uses headline + selected categories as input (multivariate, 1+N features)
- ✅ Standardizes features using MinMaxScaler (0-1 range)
- ✅ Train/test split: Last 20% of observations as test set (time-series appropriate)
- ✅ Returns arrays: X (samples, lookback, n_features), y (samples, forecast_horizon)

**Example:**
- Univariate: X_train shape = (24, 5, 1) - 1 feature (headline only)
- Multivariate: X_train shape = (24, 5, 3) - 3 features (headline + 2 categories)

### 2. LSTM Model (`model_trainer.py`)

**Architecture:**
- ✅ Dynamic input shape: Works with any number of features (1, 2, 3, ... N)
- ✅ 3-layer LSTM with dropout regularization
- ✅ Output: forecast_horizon periods ahead

**Key Feature:**
```python
input_shape = (X_train.shape[1], X_train.shape[2])  # (lookback, n_features)
# Automatically adapts: (5, 1) for univariate, (5, 3) for multivariate, etc.
```

### 3. Naive Baseline (`model_utils.py`)

**Implementation:**
- ✅ Naive forecast = Last observed headline CPI value repeated
- ✅ Computed on same test set as LSTM
- ✅ Metrics: RMSE and MAE

**Usage:**
```python
naive_pred = naive_forecast(X_test, forecast_horizon)
naive_metrics = compute_metrics(y_test, naive_pred)
```

### 4. Dashboard UI Updates (`app.py`)

#### Toggle Location
**Sidebar → "Model Features" section:**
```
[ ] Use CPI category features in model
```

**Behavior:**
- Unchecked (default): Univariate model (backward compatible)
- Checked: Multivariate model with selected categories

#### Metrics Display Location
**Main content area → "Model Performance Metrics" section:**

Displays 4 metrics in cards:
1. **LSTM RMSE** - Root Mean Squared Error of LSTM model
2. **LSTM MAE** - Mean Absolute Error of LSTM model  
3. **Naive RMSE** - Root Mean Squared Error of naive baseline
4. **Naive MAE** - Mean Absolute Error of naive baseline

Plus improvement percentage:
```
📊 LSTM improvement over naive baseline: RMSE +25.0%, MAE +22.9%
```

#### Forecast Visualization
**Main content area → "Forecast Visualization" section:**

Chart shows:
- **"Historical CPI"** - Solid blue line (existing data)
- **"LSTM Forecast"** - Dashed orange line (model predictions)
- Works for both univariate and multivariate modes

## Category Features

### Which Columns Are Used as Features?

**Data Source:** `data/cpi_categories.csv`

**Target Variable (always):**
- `Headline` - CPI headline inflation rate

**Feature Columns (when enabled):**
All columns EXCEPT `Date` and `Headline`:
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

**To Add More Features Later:**
Simply add columns to `data/cpi_categories.csv` - they'll automatically be available for selection.

## Function Signatures Summary

### `prepare_dataset()`
```python
prepare_dataset(
    lookback: int,                          # e.g., 5
    forecast_horizon: int,                  # e.g., 1
    use_category_features: bool = False,    # Enable multivariate mode
    selected_categories: list[str] | None = None,  # Which categories to use
    data_path: str = 'data/cpi_categories.csv',
    test_size: float = 0.2                  # 20% for testing
) -> (X_train, y_train, X_test, y_test, scaler, feature_names)
```

### `train_and_forecast()`
```python
train_and_forecast(
    lookback: int,
    forecast_horizon: int,
    lstm_units: int = 50,
    epochs: int = 100,
    use_category_features: bool = False,
    selected_categories: list[str] | None = None,
    data_path: str = 'data/cpi_categories.csv',
    test_size: float = 0.2,
    batch_size: int = 32,
    validation_split: float = 0.2,
    verbose: int = 0
) -> dict  # Contains model, metrics, forecasts, dates
```

### Return Dictionary Structure
```python
{
    'model': Trained Keras model,
    'X_train': Training features array,
    'y_train': Training targets array,
    'X_test': Test features array,
    'y_test': Test targets array,
    'scaler': ScalerWrapper object,
    'feature_names': List of feature column names,
    'test_predictions': LSTM predictions on test set (inverse scaled),
    'test_dates': Dates for test set,
    'final_forecast': Forecast for next periods (inverse scaled),
    'forecast_dates': Dates for forecast period,
    'metrics': {
        'lstm_rmse': float,
        'lstm_mae': float,
        'naive_rmse': float,
        'naive_mae': float
    }
}
```

## UI Elements Location

### 1. Toggle Checkbox
**Location:** Left Sidebar → "Model Features" section
**Label:** "Use CPI category features in model"
**Default:** Unchecked (univariate mode)

### 2. Metrics Cards
**Location:** Main Content Area → "Model Performance Metrics" section
**Layout:** 4 columns with metrics:
- Column 1: LSTM RMSE
- Column 2: LSTM MAE
- Column 3: Naive RMSE
- Column 4: Naive MAE

### 3. Forecast Chart
**Location:** Main Content Area → "Forecast Visualization" section
**Legend:**
- "Historical CPI" (blue solid line)
- "LSTM Forecast" (orange dashed line)

## How to Use

### In Dashboard:
1. Open sidebar → "Model Features"
2. Check "Use CPI category features in model"
3. Select categories in "CPI Categories" dropdown
4. Click "🚀 Generate Forecast"
5. View metrics comparing LSTM vs Naive baseline
6. See forecast chart with Historical vs LSTM Forecast

### Programmatically:
```python
from model_trainer import train_and_forecast

# Multivariate mode
result = train_and_forecast(
    lookback=5,
    forecast_horizon=1,
    use_category_features=True,
    selected_categories=['Food and non-alcoholic beverages', 'Transport'],
    epochs=50
)

print(f"LSTM RMSE: {result['metrics']['lstm_rmse']:.3f}")
print(f"Naive RMSE: {result['metrics']['naive_rmse']:.3f}")
```

## Easy Customization Points

### Change Train/Test Split
Edit `test_size` parameter (default: 0.2 = 20%)
```python
prepare_dataset(..., test_size=0.25)  # Use 25% for testing
```

### Add More Features
1. Add columns to `data/cpi_categories.csv`
2. They automatically become available for selection
3. Model adapts dynamically to any number of features

### Disable Multivariate Mode
Set `use_category_features=False` (default behavior)

## Testing

Quick test:
```bash
cd "/Users/raidhrazeen/Desktop/Cursor/Neural Networks"
python3 -c "from model_utils import prepare_dataset; X_train, y_train, X_test, y_test, scaler, features = prepare_dataset(lookback=5, use_category_features=False); print(f'✓ Shape: {X_train.shape}, Features: {features}')"
```

## Status

✅ All requirements implemented
✅ Backward compatible (existing functionality preserved)
✅ Ready for use

