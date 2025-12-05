"""
Model training and forecasting functions with support for multivariate LSTM
Includes naive baseline for comparison
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

from model_utils import prepare_dataset, naive_forecast, compute_metrics


def build_lstm_model(input_shape: tuple, 
                    forecast_horizon: int,
                    lstm_units: int = 50,
                    dropout: float = 0.2) -> Sequential:
    """
    Build LSTM neural network model with dynamic input shape support
    
    Args:
        input_shape: Tuple (lookback, n_features) - dynamically determined from data
        forecast_horizon: Number of periods ahead to forecast
        lstm_units: Number of LSTM units in each layer
        dropout: Dropout rate for regularization
    
    Returns:
        Compiled Keras Sequential model
    """
    model = Sequential([
        LSTM(units=lstm_units, return_sequences=True, input_shape=input_shape),
        Dropout(dropout),
        LSTM(units=lstm_units, return_sequences=True),
        Dropout(dropout),
        LSTM(units=lstm_units),
        Dropout(dropout),
        Dense(units=forecast_horizon)
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    
    return model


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
    Train LSTM model and generate forecasts with naive baseline comparison
    
    This function:
    1. Prepares the dataset (univariate or multivariate)
    2. Builds and trains the LSTM model
    3. Evaluates on test set
    4. Generates naive baseline predictions
    5. Computes and returns metrics
    
    Args:
        lookback: Number of past periods to use as features
        forecast_horizon: Number of periods ahead to forecast
        lstm_units: Number of LSTM units in each layer (default: 50)
        epochs: Number of training epochs (default: 100)
        use_category_features: If True, use headline + categories as features (multivariate)
                              If False, use only headline CPI (univariate)
        selected_categories: List of category column names to include. 
                            If None and use_category_features=True, uses all categories.
                            Ignored if use_category_features=False.
        data_path: Path to CSV file with CPI data (default: 'data/cpi_categories.csv')
        test_size: Proportion of data for testing (default: 0.2 = last 20%)
        batch_size: Batch size for training (default: 32)
        validation_split: Proportion of training data for validation (default: 0.2)
        verbose: Verbosity level (0=silent, 1=progress bar) (default: 0)
    
    Returns:
        dict with keys:
            - 'model': Trained Keras model
            - 'X_train', 'y_train', 'X_test', 'y_test': Train/test arrays
            - 'scaler': Scaler wrapper object for inverse transforms
            - 'feature_names': List of feature column names used
            - 'test_predictions': LSTM predictions on test set (inverse scaled)
            - 'test_dates': Dates corresponding to test set predictions
            - 'final_forecast': Forecast for next forecast_horizon periods (inverse scaled)
            - 'forecast_dates': Dates for forecast period
            - 'metrics': Dict with:
                - 'lstm_rmse': RMSE of LSTM on test set
                - 'lstm_mae': MAE of LSTM on test set
                - 'naive_rmse': RMSE of naive baseline on test set
                - 'naive_mae': MAE of naive baseline on test set
    """
    # Prepare dataset
    X_train, y_train, X_test, y_test, scaler, feature_names = prepare_dataset(
        lookback=lookback,
        forecast_horizon=forecast_horizon,
        use_category_features=use_category_features,
        selected_categories=selected_categories,
        data_path=data_path,
        test_size=test_size
    )
    
    # Build model with dynamic input shape
    input_shape = (X_train.shape[1], X_train.shape[2])  # (lookback, n_features)
    model = build_lstm_model(
        input_shape=input_shape,
        forecast_horizon=forecast_horizon,
        lstm_units=lstm_units,
        dropout=0.2
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=min(batch_size, len(X_train)),
        validation_split=validation_split,
        verbose=verbose,
        shuffle=False  # Important for time series
    )
    
    # Evaluate on test set
    y_test_pred = model.predict(X_test, verbose=0)
    
    # Inverse transform predictions (they're in scaled space)
    y_test_pred_unscaled = scaler.inverse_transform_target(y_test_pred)
    y_test_unscaled = scaler.inverse_transform_target(y_test)
    
    # Compute LSTM metrics
    lstm_metrics = compute_metrics(y_test_unscaled, y_test_pred_unscaled)
    
    # Generate naive baseline predictions
    naive_pred_scaled = naive_forecast(X_test, forecast_horizon)
    naive_pred_unscaled = scaler.inverse_transform_target(naive_pred_scaled)
    
    # Compute naive metrics
    naive_metrics = compute_metrics(y_test_unscaled, naive_pred_unscaled)
    
    # Generate final forecast (next forecast_horizon periods)
    # Use the last lookback periods from the full dataset
    # We need to get the last lookback rows from the original data
    df_full = pd.read_csv(data_path)
    if 'Date' in df_full.columns:
        df_full['Date'] = pd.to_datetime(df_full['Date'])
        df_full.set_index('Date', inplace=True)
    df_full = df_full.sort_index()
    
    # Get last lookback periods of features
    if use_category_features:
        if selected_categories is None:
            feature_cols = [col for col in df_full.columns if col != 'Headline']
        else:
            feature_cols = [col for col in selected_categories if col in df_full.columns and col != 'Headline']
        feature_cols = ['Headline'] + feature_cols
    else:
        feature_cols = ['Headline']
    
    last_features = df_full[feature_cols].iloc[-lookback:].values
    last_features_scaled = scaler.feature_scaler.transform(last_features)
    last_features_scaled = last_features_scaled.reshape(1, lookback, len(feature_cols))
    
    # Generate forecast
    final_forecast_scaled = model.predict(last_features_scaled, verbose=0)
    final_forecast = scaler.inverse_transform_target(final_forecast_scaled)
    
    # Generate forecast dates
    last_date = df_full.index[-1]
    # Assuming annual data
    forecast_dates = pd.date_range(
        start=last_date + pd.DateOffset(years=1),
        periods=forecast_horizon,
        freq='YS'
    )
    
    # Get test dates
    test_start_idx = len(df_full) - len(y_test)
    test_dates = df_full.index[test_start_idx:test_start_idx + len(y_test)]
    
    return {
        'model': model,
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': feature_names,
        'test_predictions': y_test_pred_unscaled,
        'test_dates': test_dates,
        'final_forecast': final_forecast.flatten(),
        'forecast_dates': forecast_dates,
        'metrics': {
            'lstm_rmse': lstm_metrics['rmse'],
            'lstm_mae': lstm_metrics['mae'],
            'naive_rmse': naive_metrics['rmse'],
            'naive_mae': naive_metrics['mae']
        }
    }


if __name__ == "__main__":
    # Test the train_and_forecast function
    print("=" * 70)
    print("Testing train_and_forecast() function")
    print("=" * 70)
    
    print("\n1. Testing UNIVARIATE mode:")
    try:
        result = train_and_forecast(
            lookback=5,
            forecast_horizon=1,
            lstm_units=20,
            epochs=10,
            use_category_features=False,
            verbose=0
        )
        print(f"   ✓ Success!")
        print(f"   - Features: {result['feature_names']}")
        print(f"   - LSTM RMSE: {result['metrics']['lstm_rmse']:.4f}")
        print(f"   - LSTM MAE: {result['metrics']['lstm_mae']:.4f}")
        print(f"   - Naive RMSE: {result['metrics']['naive_rmse']:.4f}")
        print(f"   - Naive MAE: {result['metrics']['naive_mae']:.4f}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n2. Testing MULTIVARIATE mode:")
    try:
        result = train_and_forecast(
            lookback=5,
            forecast_horizon=1,
            lstm_units=20,
            epochs=10,
            use_category_features=True,
            selected_categories=['Food and non-alcoholic beverages', 'Transport'],
            verbose=0
        )
        print(f"   ✓ Success!")
        print(f"   - Features: {result['feature_names']}")
        print(f"   - LSTM RMSE: {result['metrics']['lstm_rmse']:.4f}")
        print(f"   - LSTM MAE: {result['metrics']['lstm_mae']:.4f}")
        print(f"   - Naive RMSE: {result['metrics']['naive_rmse']:.4f}")
        print(f"   - Naive MAE: {result['metrics']['naive_mae']:.4f}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        import traceback
        traceback.print_exc()

