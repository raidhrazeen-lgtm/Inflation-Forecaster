"""
Neural Network-based Inflation Forecasting Model
Uses LSTM/RNN architecture for time series forecasting
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')


class InflationForecaster:
    """
    Neural network model for forecasting UK inflation
    """
    
    def __init__(self, lookback=12, forecast_horizon=1):
        """
        Initialize the forecaster
        
        Args:
            lookback: Number of past periods to use as features
            forecast_horizon: Number of periods ahead to forecast
        """
        self.lookback = lookback
        self.forecast_horizon = forecast_horizon
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.is_fitted = False
        
    def prepare_data(self, series, test_size=0.2):
        """
        Prepare time series data for training
        
        Args:
            series: pandas Series with datetime index
            test_size: Proportion of data to use for testing
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        # Remove NaN values
        series = series.dropna()
        
        # Convert to numpy array
        values = series.values.reshape(-1, 1)
        
        # Scale the data
        scaled_values = self.scaler.fit_transform(values).flatten()
        
        # Create sequences
        X, y = [], []
        
        for i in range(len(scaled_values) - self.lookback - self.forecast_horizon + 1):
            X.append(scaled_values[i:i+self.lookback])
            if self.forecast_horizon == 1:
                y.append(scaled_values[i+self.lookback])
            else:
                y.append(scaled_values[i+self.lookback:i+self.lookback+self.forecast_horizon])
        
        X = np.array(X)
        y = np.array(y)
        
        # Reshape X for LSTM (samples, time steps, features)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Split into train and test sets
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        return X_train, X_test, y_train, y_test
    
    def build_model(self, input_shape, units=50, dropout=0.2):
        """
        Build LSTM neural network model
        
        Args:
            input_shape: Shape of input data (lookback, features)
            units: Number of LSTM units
            dropout: Dropout rate
        """
        model = Sequential([
            LSTM(units=units, return_sequences=True, input_shape=input_shape),
            Dropout(dropout),
            LSTM(units=units, return_sequences=True),
            Dropout(dropout),
            LSTM(units=units),
            Dropout(dropout),
            Dense(units=self.forecast_horizon)
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def train(self, series, epochs=100, batch_size=32, validation_split=0.2, verbose=0):
        """
        Train the forecasting model
        
        Args:
            series: pandas Series with inflation data
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Proportion of data for validation
            verbose: Verbosity level
        """
        if len(series) < self.lookback + self.forecast_horizon:
            raise ValueError(f"Insufficient data. Need at least {self.lookback + self.forecast_horizon} points, got {len(series)}")
        
        # Adjust lookback if data is too short
        max_lookback = len(series) - self.forecast_horizon - 1
        if max_lookback < self.lookback:
            self.lookback = max(3, max_lookback)
            print(f"Adjusted lookback to {self.lookback} due to limited data")
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(series)
        
        if len(X_train) == 0:
            raise ValueError("No training data available after preparation")
        
        # Build model
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.build_model(input_shape)
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=min(batch_size, len(X_train)),
            validation_split=validation_split,
            verbose=verbose,
            shuffle=False
        )
        
        self.is_fitted = True
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train, verbose=0)
        test_pred = self.model.predict(X_test, verbose=0)
        
        # Inverse transform predictions
        train_pred = self.scaler.inverse_transform(train_pred.reshape(-1, 1)).flatten()
        test_pred = self.scaler.inverse_transform(test_pred.reshape(-1, 1)).flatten()
        y_train_actual = self.scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
        y_test_actual = self.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        
        metrics = {
            'train_mae': np.mean(np.abs(train_pred - y_train_actual)),
            'test_mae': np.mean(np.abs(test_pred - y_test_actual)),
            'train_rmse': np.sqrt(np.mean((train_pred - y_train_actual) ** 2)),
            'test_rmse': np.sqrt(np.mean((test_pred - y_test_actual) ** 2)),
        }
        
        return history, metrics
    
    def forecast(self, series, n_periods=12):
        """
        Forecast future inflation values
        
        Args:
            series: pandas Series with historical data
            n_periods: Number of periods to forecast ahead
        
        Returns:
            numpy array: Forecasted values
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before forecasting")
        
        # Get the last lookback values
        series = series.dropna()
        last_values = series.tail(self.lookback).values
        
        # Scale
        last_values_scaled = self.scaler.transform(last_values.reshape(-1, 1)).flatten()
        
        forecasts = []
        current_input = last_values_scaled.copy()
        
        for _ in range(n_periods):
            # Reshape for model input
            X_input = current_input.reshape(1, self.lookback, 1)
            
            # Predict next value
            pred = self.model.predict(X_input, verbose=0)
            
            # Inverse transform
            pred_actual = self.scaler.inverse_transform(pred.reshape(-1, 1)).flatten()[0]
            forecasts.append(pred_actual)
            
            # Update input sequence (shift and add prediction)
            if self.forecast_horizon == 1:
                current_input = np.roll(current_input, -1)
                current_input[-1] = pred[0]
            else:
                current_input = np.roll(current_input, -self.forecast_horizon)
                current_input[-self.forecast_horizon:] = pred
        
        return np.array(forecasts)
    
    def forecast_with_confidence(self, series, n_periods=12, n_simulations=100):
        """
        Forecast with confidence intervals using bootstrapping
        
        Args:
            series: pandas Series with historical data
            n_periods: Number of periods to forecast ahead
            n_simulations: Number of bootstrap simulations
        
        Returns:
            dict: Contains 'forecast', 'lower_bound', 'upper_bound'
        """
        forecasts_list = []
        
        # Add some noise to the input for uncertainty estimation
        series = series.dropna()
        std_error = series.diff().std()
        
        for _ in range(n_simulations):
            # Add small random noise
            noisy_series = series.copy()
            if std_error > 0:
                noise = np.random.normal(0, std_error * 0.1, len(noisy_series))
                noisy_series = noisy_series + noise
            
            try:
                forecast = self.forecast(noisy_series, n_periods)
                forecasts_list.append(forecast)
            except:
                continue
        
        if len(forecasts_list) == 0:
            # Fallback to simple forecast
            forecast = self.forecast(series, n_periods)
            return {
                'forecast': forecast,
                'lower_bound': forecast * 0.9,
                'upper_bound': forecast * 1.1
            }
        
        forecasts_array = np.array(forecasts_list)
        
        return {
            'forecast': np.median(forecasts_array, axis=0),
            'lower_bound': np.percentile(forecasts_array, 10, axis=0),
            'upper_bound': np.percentile(forecasts_array, 90, axis=0)
        }

