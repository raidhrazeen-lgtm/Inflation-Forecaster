"""
Model utilities for preparing multivariate dataset for LSTM forecasting
Handles both univariate (headline only) and multivariate (with categories) modes
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')


def prepare_dataset(lookback: int, 
                   forecast_horizon: int,
                   use_category_features: bool = False,
                   selected_categories: list[str] | None = None,
                   data_path: str = 'data/cpi_categories.csv',
                   test_size: float = 0.2):
    """
    Prepare dataset for LSTM training with optional category features
    
    Args:
        lookback: Number of past periods to use as features
        forecast_horizon: Number of periods ahead to forecast
        use_category_features: If True, include category CPI as additional features (multivariate)
                              If False, use only headline CPI (univariate)
        selected_categories: List of category column names to include as features.
                            If None and use_category_features=True, uses all available categories.
                            Ignored if use_category_features=False.
        data_path: Path to the CSV file with CPI data (default: 'data/cpi_categories.csv')
        test_size: Proportion of data to use for testing (default: 0.2 = last 20%)
    
    Returns:
        tuple: (X_train, y_train, X_test, y_test, scaler, feature_names)
            - X_train: Training features array of shape (n_train_samples, lookback, n_features)
            - y_train: Training targets array of shape (n_train_samples, forecast_horizon)
            - X_test: Test features array of shape (n_test_samples, lookback, n_features)
            - y_test: Test targets array of shape (n_test_samples, forecast_horizon)
            - scaler: Fitted MinMaxScaler object for inverse transformation
            - feature_names: List of feature column names used
    """
    # Load the CSV file
    df = pd.read_csv(data_path)
    
    # Ensure 'Date' column is parsed as datetime and set as index
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
        df.set_index('Date', inplace=True)
    elif df.index.name == 'Date' or isinstance(df.index, pd.DatetimeIndex):
        # Date is already the index
        df.index = pd.to_datetime(df.index)
    else:
        raise ValueError("Could not find 'Date' column or date index in data")
    
    df = df.sort_index()
    
    # Remove any rows with missing index (dates)
    df = df[df.index.notna()]
    
    # Headline CPI is always the target variable
    target_col = 'Headline'
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data. Available columns: {df.columns.tolist()}")
    
    target_series = df[target_col].copy()
    
    # Select features based on mode
    if use_category_features:
        # Multivariate mode: headline + selected categories
        if selected_categories is None:
            # Use all category columns (everything except Headline)
            feature_cols = [col for col in df.columns if col != target_col]
        else:
            # Use only selected categories
            feature_cols = [col for col in selected_categories if col in df.columns and col != target_col]
            if len(feature_cols) == 0:
                raise ValueError(f"No valid category columns found. Selected: {selected_categories}, Available: {df.columns.tolist()}")
        
        # Always include headline as first feature
        feature_cols = [target_col] + feature_cols
        
        # Extract feature DataFrame
        features_df = df[feature_cols].copy()
        feature_names = feature_cols
        
    else:
        # Univariate mode: only headline CPI
        features_df = df[[target_col]].copy()
        feature_names = [target_col]
    
    # Remove rows with any missing values in features or target
    # Align target and features
    valid_idx = features_df.dropna().index.intersection(target_series.dropna().index)
    features_df = features_df.loc[valid_idx]
    target_series = target_series.loc[valid_idx]
    
    # Ensure no gaps in date sequence (optional check, but recommended)
    date_range = pd.date_range(start=features_df.index.min(), end=features_df.index.max(), freq='AS')
    if len(features_df) < len(date_range) * 0.8:  # Allow some missing dates
        print(f"Warning: Data may have gaps. Expected ~{len(date_range)} dates, got {len(features_df)}")
    
    # Convert to numpy arrays for processing
    feature_values = features_df.values  # Shape: (n_samples, n_features)
    target_values = target_series.values  # Shape: (n_samples,)
    
    # Standardize/scale features using MinMaxScaler
    # Fit scaler on all available data, then transform
    scaler = MinMaxScaler(feature_range=(0, 1))
    feature_values_scaled = scaler.fit_transform(feature_values)
    
    # Also scale target for training (we'll need inverse transform later)
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_values_scaled = target_scaler.fit_transform(target_values.reshape(-1, 1)).flatten()
    
    # Build LSTM-ready arrays
    # X shape: (samples, lookback, n_features)
    # y shape: (samples, forecast_horizon)
    X, y = [], []
    
    for i in range(len(feature_values_scaled) - lookback - forecast_horizon + 1):
        # Input: lookback periods of all features
        X.append(feature_values_scaled[i:i+lookback])  # Shape: (lookback, n_features)
        
        # Target: forecast_horizon periods ahead of headline CPI
        if forecast_horizon == 1:
            y.append(target_values_scaled[i+lookback])
        else:
            y.append(target_values_scaled[i+lookback:i+lookback+forecast_horizon])
    
    X = np.array(X)  # Shape: (samples, lookback, n_features)
    y = np.array(y)  # Shape: (samples, forecast_horizon)
    
    # Train/test split: use last test_size% of observations
    # This is more appropriate for time series than random split
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Store target scaler in scaler object for inverse transform
    # We'll return both scalers, but for simplicity, we can create a wrapper
    class ScalerWrapper:
        def __init__(self, feature_scaler, target_scaler):
            self.feature_scaler = feature_scaler
            self.target_scaler = target_scaler
        
        def inverse_transform_target(self, y_scaled):
            """Inverse transform target values"""
            return self.target_scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()
        
        def transform_features(self, X):
            """Transform feature values (for forecasting)"""
            return self.feature_scaler.transform(X)
    
    scaler_wrapper = ScalerWrapper(scaler, target_scaler)
    
    return X_train, y_train, X_test, y_test, scaler_wrapper, feature_names


def naive_forecast(X_test: np.ndarray, forecast_horizon: int) -> np.ndarray:
    """
    Generate naive baseline forecast: last observed value repeated
    
    For each test sample, use the last value in the input sequence (first feature = headline)
    as the forecast for all forecast_horizon periods ahead.
    
    Args:
        X_test: Test features array, shape (n_samples, lookback, n_features)
                First feature (index 0) should be headline CPI
        forecast_horizon: Number of periods to forecast
    
    Returns:
        Naive predictions, shape (n_samples, forecast_horizon)
    """
    if len(X_test) == 0:
        return np.array([])
    
    # Naive: predict the last value of headline CPI (first feature) for each sample
    # Take the last timestep of the first feature (headline CPI) from each sample
    last_values = X_test[:, -1, 0]  # Shape: (n_samples,)
    
    # Repeat for forecast_horizon periods
    if forecast_horizon == 1:
        naive_pred = last_values.reshape(-1, 1)
    else:
        naive_pred = np.repeat(last_values.reshape(-1, 1), forecast_horizon, axis=1)
    
    return naive_pred


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute RMSE and MAE metrics
    
    Args:
        y_true: True values, shape (n_samples, forecast_horizon)
        y_pred: Predicted values, shape (n_samples, forecast_horizon)
    
    Returns:
        dict with 'rmse' and 'mae' keys
    """
    # Flatten for metric calculation
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    mae = np.mean(np.abs(y_true_flat - y_pred_flat))
    rmse = np.sqrt(np.mean((y_true_flat - y_pred_flat) ** 2))
    
    return {'rmse': rmse, 'mae': mae}


def prepare_tabular_dataset(lookback: int, 
                           forecast_horizon: int,
                           cpi_path: str = 'data/cpi_categories.csv',
                           macro_dir: str = 'data/macro/',
                           test_size: float = 0.2) -> tuple:
    """
    Build a tabular dataset using headline CPI and macro predictors with lagged features
    
    This function:
    1. Loads CPI and macro data using load_macro_dataset()
    2. Creates lagged features for each predictor up to lookback months
    3. Target = CPI YoY forecast_horizon months ahead
    4. Drops rows with NaNs
    5. Standardizes features with StandardScaler
    6. Splits into train/test sets (time-series aware)
    
    The result is a 2D tabular dataset suitable for feedforward neural networks (MLP)
    rather than LSTM (which uses 3D sequences).
    
    Args:
        lookback: Number of past months to create lagged features for each predictor
        forecast_horizon: Number of months ahead to forecast CPI YoY
        cpi_path: Path to CPI data file
        macro_dir: Directory containing macro CSV files
        test_size: Proportion of data to use for testing (default: 0.2 = last 20%)
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, feature_names, dates_test)
            - X_train: Training features array, shape (n_train_samples, n_features)
            - X_test: Test features array, shape (n_test_samples, n_features)
            - y_train: Training targets, shape (n_train_samples,)
            - y_test: Test targets, shape (n_test_samples,)
            - scaler: Fitted StandardScaler for inverse transformation
            - feature_names: List of feature names (with lag suffixes)
            - dates_test: Date index for test set
    
    Example:
        For lookback=3, each predictor gets 3 lagged features:
        - oil_price_lag1, oil_price_lag2, oil_price_lag3
        - unemployment_rate_lag1, unemployment_rate_lag2, unemployment_rate_lag3
        etc.
    """
    from sklearn.preprocessing import StandardScaler
    
    # Load macro dataset
    from macro_data import load_macro_dataset
    df = load_macro_dataset(cpi_path, macro_dir)
    
    # Separate target (CPI YoY) from predictors
    target_col = 'cpi_yoy'
    predictor_cols = [col for col in df.columns if col != target_col]
    
    if len(predictor_cols) == 0:
        import os
        macro_dir_path = Path(macro_dir)
        existing_files = list(macro_dir_path.glob("*.csv")) if macro_dir_path.exists() else []
        existing_names = [f.name for f in existing_files] if existing_files else []
        
        error_msg = (
            f"No macro predictors found. Please ensure macro CSV files exist in {macro_dir}\n\n"
            f"Required files:\n"
            f"  - oil_price.csv\n"
            f"  - unemployment_rate.csv\n"
            f"  - consumer_confidence.csv\n"
            f"  - money_supply_m4.csv\n"
            f"  - gbp_usd.csv\n"
            f"  - avg_earnings.csv\n\n"
        )
        
        if existing_files:
            error_msg += f"Found {len(existing_files)} CSV file(s): {', '.join(existing_names)}\n"
            error_msg += "Please check that files have correct format (date and value columns) and date ranges overlap with CPI data."
        else:
            error_msg += f"No CSV files found in {macro_dir}. Please add the required files."
        
        raise ValueError(error_msg)
    
    print(f"\nCreating lagged features (lookback={lookback} months)...")
    
    # Create lagged features for each predictor
    feature_data = {}
    feature_names = []
    
    for predictor in predictor_cols:
        for lag in range(1, lookback + 1):
            lag_name = f"{predictor}_lag{lag}"
            feature_data[lag_name] = df[predictor].shift(lag)
            feature_names.append(lag_name)
    
    # Also include current values of predictors (lag0)
    for predictor in predictor_cols:
        feature_data[f"{predictor}_lag0"] = df[predictor]
        feature_names.insert(0, f"{predictor}_lag0")
    
    # Create target: CPI YoY forecast_horizon months ahead
    target = df[target_col].shift(-forecast_horizon)
    
    # Combine all features into DataFrame
    features_df = pd.DataFrame(feature_data, index=df.index)
    
    # Combine features and target
    dataset = pd.DataFrame({
        **{col: features_df[col] for col in feature_names},
        'target': target
    }, index=df.index)
    
    # Drop rows with NaN values (from lagging and shifting)
    dataset = dataset.dropna()
    
    print(f"Created {len(feature_names)} features from {len(predictor_cols)} predictors")
    print(f"Dataset shape after lagging: {dataset.shape}")
    
    # Separate features and target
    X = dataset[feature_names].values  # Shape: (n_samples, n_features)
    y = dataset['target'].values       # Shape: (n_samples,)
    dates = dataset.index
    
    # Train/test split: use last test_size% of observations (time-series appropriate)
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    dates_test = dates[split_idx:]
    
    # Standardize features using StandardScaler (mean=0, std=1)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nTrain/test split:")
    print(f"  Train: {len(X_train)} samples ({dates[:split_idx].min()} to {dates[:split_idx].max()})")
    print(f"  Test:  {len(X_test)} samples ({dates_test.min()} to {dates_test.max()})")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names, dates_test


if __name__ == "__main__":
    # Test the prepare_dataset function
    print("=" * 70)
    print("Testing prepare_dataset() function")
    print("=" * 70)
    
    # Test univariate mode
    print("\n1. Testing UNIVARIATE mode (headline only):")
    try:
        X_train, y_train, X_test, y_test, scaler, feature_names = prepare_dataset(
            lookback=5,
            forecast_horizon=1,
            use_category_features=False
        )
        print(f"   ✓ Success!")
        print(f"   - X_train shape: {X_train.shape}")
        print(f"   - y_train shape: {y_train.shape}")
        print(f"   - X_test shape: {X_test.shape}")
        print(f"   - y_test shape: {y_test.shape}")
        print(f"   - Features: {feature_names}")
        print(f"   - n_features: {X_train.shape[2]}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        import traceback
        traceback.print_exc()
    
    # Test multivariate mode
    print("\n2. Testing MULTIVARIATE mode (with categories):")
    try:
        X_train, y_train, X_test, y_test, scaler, feature_names = prepare_dataset(
            lookback=5,
            forecast_horizon=1,
            use_category_features=True,
            selected_categories=['Food and non-alcoholic beverages', 'Transport']
        )
        print(f"   ✓ Success!")
        print(f"   - X_train shape: {X_train.shape}")
        print(f"   - y_train shape: {y_train.shape}")
        print(f"   - Features: {feature_names}")
        print(f"   - n_features: {X_train.shape[2]}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        import traceback
        traceback.print_exc()

