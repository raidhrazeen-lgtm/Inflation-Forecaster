"""
Baseline forecasting models for comparison
Includes ARIMA model for time series forecasting
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Try to import statsmodels, provide helpful error if missing
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_AVAILABLE = True
except ImportError as e:
    STATSMODELS_AVAILABLE = False
    ARIMA = None
    adfuller = None
    print("Warning: statsmodels not available. Install with: pip install statsmodels")

from model_utils import compute_metrics


def arima_baseline(cpi_series: pd.Series, 
                  forecast_horizon: int,
                  test_size: float = 0.2,
                  auto_order: bool = True,
                  order: tuple = (1, 1, 1)) -> dict:
    """
    Fit ARIMA model and generate forecasts for comparison with ML models
    
    This function:
    1. Splits CPI series into training and test sets
    2. Fits an ARIMA model on training data
    3. Forecasts over test period + forecast horizon
    4. Computes RMSE and MAE on test set
    5. Returns predictions and metrics
    
    Args:
        cpi_series: Pandas Series with CPI YoY data (datetime index)
        forecast_horizon: Number of periods ahead to forecast
        test_size: Proportion of data to use for testing (default: 0.2)
        auto_order: If True, automatically selects ARIMA order using AIC
                   If False, uses provided order parameter
        order: ARIMA order (p, d, q) if auto_order=False (default: (1, 1, 1))
    
    Returns:
        dict with keys:
            - 'test_predictions': ARIMA predictions on test set
            - 'future_forecast': Forecast for next forecast_horizon periods
            - 'test_dates': Dates for test set
            - 'forecast_dates': Dates for future forecast
            - 'metrics': Dict with 'rmse' and 'mae' on test set
            - 'model': Fitted ARIMA model
            - 'order': ARIMA order used
    """
    # Check if statsmodels is available
    if not STATSMODELS_AVAILABLE:
        raise ImportError(
            "statsmodels is required for ARIMA baseline. "
            "Please install it with: pip install statsmodels"
        )
    
    # Remove NaN values
    cpi_series = cpi_series.dropna()
    
    if len(cpi_series) < 10:
        raise ValueError(f"Insufficient data for ARIMA. Need at least 10 observations, got {len(cpi_series)}")
    
    # Train/test split: use last test_size% for testing
    split_idx = int(len(cpi_series) * (1 - test_size))
    train_series = cpi_series[:split_idx]
    test_series = cpi_series[split_idx:]
    
    print(f"\nFitting ARIMA model...")
    print(f"  Training: {len(train_series)} observations ({train_series.index.min()} to {train_series.index.max()})")
    print(f"  Test: {len(test_series)} observations ({test_series.index.min()} to {test_series.index.max()})")
    
    # Determine ARIMA order
    if auto_order:
        # Auto-select order using AIC
        best_aic = np.inf
        best_order = (1, 1, 1)
        
        # Try common ARIMA orders
        orders_to_try = [
            (1, 1, 1),
            (2, 1, 1),
            (1, 1, 2),
            (2, 1, 2),
            (1, 0, 1),
            (2, 0, 1),
        ]
        
        for order_candidate in orders_to_try:
            try:
                model = ARIMA(train_series, order=order_candidate)
                fitted_model = model.fit()
                aic = fitted_model.aic
                
                if aic < best_aic:
                    best_aic = aic
                    best_order = order_candidate
            except:
                continue
        
        order = best_order
        print(f"  Selected ARIMA order (auto): {order} (AIC: {best_aic:.2f})")
    else:
        print(f"  Using ARIMA order: {order}")
    
    # Fit ARIMA model
    try:
        model = ARIMA(train_series, order=order)
        fitted_model = model.fit()
    except Exception as e:
        # Fallback to simpler model if fit fails
        print(f"  Warning: ARIMA({order}) failed, trying (1, 1, 1)...")
        try:
            model = ARIMA(train_series, order=(1, 1, 1))
            fitted_model = model.fit()
            order = (1, 1, 1)
        except:
            raise ValueError(f"ARIMA model fitting failed: {str(e)}")
    
    # Forecast on test period
    # We need to forecast from the end of training through test period
    n_test_periods = len(test_series)
    forecast_result = fitted_model.forecast(steps=n_test_periods)
    
    # Align forecasts with test dates
    test_predictions = pd.Series(forecast_result, index=test_series.index)
    
    # Compute metrics on test set
    y_test = test_series.values
    y_pred = test_predictions.values
    
    metrics = compute_metrics(
        y_test.reshape(-1, 1),
        y_pred.reshape(-1, 1)
    )
    
    # Generate future forecast
    future_forecast_result = fitted_model.forecast(steps=forecast_horizon)
    
    # Create forecast dates
    last_date = cpi_series.index[-1]
    if pd.infer_freq(cpi_series.index) == 'MS' or 'MS' in str(cpi_series.index.freq):
        forecast_dates = pd.date_range(
            start=last_date + pd.DateOffset(months=1),
            periods=forecast_horizon,
            freq='MS'
        )
    else:
        # Annual data
        forecast_dates = pd.date_range(
            start=last_date + pd.DateOffset(years=1),
            periods=forecast_horizon,
            freq='YS'
        )
    
    future_forecast = pd.Series(future_forecast_result, index=forecast_dates)
    
    return {
        'test_predictions': test_predictions,
        'future_forecast': future_forecast,
        'test_dates': test_series.index,
        'forecast_dates': forecast_dates,
        'metrics': metrics,
        'model': fitted_model,
        'order': order
    }


def naive_baseline(cpi_series: pd.Series,
                  forecast_horizon: int,
                  test_size: float = 0.2) -> dict:
    """
    Naive baseline: last observed value repeated
    
    Args:
        cpi_series: Pandas Series with CPI YoY data
        forecast_horizon: Number of periods ahead to forecast
        test_size: Proportion of data for testing
    
    Returns:
        dict with test predictions, future forecast, and metrics
    """
    cpi_series = cpi_series.dropna()
    
    # Train/test split
    split_idx = int(len(cpi_series) * (1 - test_size))
    train_series = cpi_series[:split_idx]
    test_series = cpi_series[split_idx:]
    
    # Last observed value
    last_value = train_series.iloc[-1]
    
    # Predictions: last value repeated
    test_predictions = pd.Series([last_value] * len(test_series), index=test_series.index)
    future_forecast = pd.Series([last_value] * forecast_horizon)
    
    # Metrics
    y_test = test_series.values
    y_pred = test_predictions.values
    
    metrics = compute_metrics(
        y_test.reshape(-1, 1),
        y_pred.reshape(-1, 1)
    )
    
    # Forecast dates
    last_date = cpi_series.index[-1]
    if pd.infer_freq(cpi_series.index) == 'MS' or 'MS' in str(cpi_series.index.freq):
        forecast_dates = pd.date_range(
            start=last_date + pd.DateOffset(months=1),
            periods=forecast_horizon,
            freq='MS'
        )
    else:
        forecast_dates = pd.date_range(
            start=last_date + pd.DateOffset(years=1),
            periods=forecast_horizon,
            freq='YS'
        )
    
    future_forecast.index = forecast_dates
    
    return {
        'test_predictions': test_predictions,
        'future_forecast': future_forecast,
        'test_dates': test_series.index,
        'forecast_dates': forecast_dates,
        'metrics': metrics
    }


if __name__ == "__main__":
    # Test ARIMA baseline
    print("=" * 70)
    print("Testing ARIMA Baseline")
    print("=" * 70)
    
    # Create sample data
    dates = pd.date_range('2010-01-01', periods=100, freq='MS')
    sample_data = pd.Series(
        np.random.randn(100).cumsum() + 100,
        index=dates
    )
    
    try:
        result = arima_baseline(
            sample_data,
            forecast_horizon=12,
            test_size=0.2,
            auto_order=True
        )
        print(f"\n✓ ARIMA baseline completed!")
        print(f"  - Order used: {result['order']}")
        print(f"  - Test RMSE: {result['metrics']['rmse']:.4f}")
        print(f"  - Test MAE: {result['metrics']['mae']:.4f}")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

