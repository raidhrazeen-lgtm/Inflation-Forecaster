"""
Multi-Layer Perceptron (MLP) Neural Network for CPI Forecasting
Feedforward neural network using tabular dataset with macro predictors
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

from model_utils import prepare_tabular_dataset, compute_metrics


def build_mlp_model(input_dim: int,
                   hidden_layers: list = [64, 32],
                   dropout_rate: float = 0.2,
                   learning_rate: float = 0.001) -> Sequential:
    """
    Build a Multi-Layer Perceptron (MLP) neural network model
    
    Architecture:
    - Input layer: matches number of features (input_dim)
    - Hidden layers: 2-3 Dense layers with ReLU activation
    - Dropout: Optional dropout for regularization
    - Output layer: Single neuron for CPI forecast
    
    Args:
        input_dim: Number of input features
        hidden_layers: List of hidden layer sizes, e.g., [64, 32] for 2 layers
        dropout_rate: Dropout rate for regularization (default: 0.2)
        learning_rate: Learning rate for optimizer (default: 0.001)
    
    Returns:
        Compiled Keras Sequential model
    """
    model = Sequential()
    
    # Input layer (implicit) and first hidden layer
    model.add(Dense(
        units=hidden_layers[0],
        activation='relu',
        input_shape=(input_dim,),
        name='hidden_1'
    ))
    model.add(Dropout(dropout_rate))
    
    # Additional hidden layers
    for i, units in enumerate(hidden_layers[1:], start=2):
        model.add(Dense(
            units=units,
            activation='relu',
            name=f'hidden_{i}'
        ))
        model.add(Dropout(dropout_rate))
    
    # Output layer: single neuron for CPI forecast
    model.add(Dense(units=1, activation='linear', name='output'))
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )
    
    return model


def train_mlp_forecaster(lookback: int,
                        forecast_horizon: int,
                        hidden_layers: list = [64, 32],
                        epochs: int = 100,
                        batch_size: int = 32,
                        dropout_rate: float = 0.2,
                        validation_split: float = 0.2,
                        verbose: int = 0,
                        cpi_path: str = 'data/cpi_categories.csv',
                        macro_dir: str = 'data/macro/',
                        test_size: float = 0.2) -> dict:
    """
    Train MLP model for CPI forecasting using macro predictors
    
    This function:
    1. Prepares tabular dataset with lagged macro features
    2. Builds and trains MLP neural network
    3. Evaluates on test set
    4. Returns predictions, metrics, and trained model
    
    Args:
        lookback: Number of past months to create lagged features
        forecast_horizon: Number of months ahead to forecast
        hidden_layers: List of hidden layer sizes, e.g., [64, 32] for 2 layers
        epochs: Number of training epochs (default: 100)
        batch_size: Batch size for training (default: 32)
        dropout_rate: Dropout rate for regularization (default: 0.2)
        validation_split: Proportion of training data for validation (default: 0.2)
        verbose: Verbosity level (0=silent, 1=progress) (default: 0)
        cpi_path: Path to CPI data file
        macro_dir: Directory containing macro CSV files
        test_size: Proportion of data for testing (default: 0.2)
    
    Returns:
        dict with keys:
            - 'model': Trained Keras model
            - 'X_train', 'y_train', 'X_test', 'y_test': Train/test arrays
            - 'scaler': StandardScaler object
            - 'feature_names': List of feature names
            - 'test_predictions': MLP predictions on test set
            - 'test_dates': Dates for test set
            - 'metrics': Dict with 'rmse' and 'mae'
    """
    # Prepare tabular dataset
    X_train, X_test, y_train, y_test, scaler, feature_names, dates_test = prepare_tabular_dataset(
        lookback=lookback,
        forecast_horizon=forecast_horizon,
        cpi_path=cpi_path,
        macro_dir=macro_dir,
        test_size=test_size
    )
    
    # Build MLP model
    input_dim = X_train.shape[1]
    model = build_mlp_model(
        input_dim=input_dim,
        hidden_layers=hidden_layers,
        dropout_rate=dropout_rate
    )
    
    # Train model
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=min(batch_size, len(X_train)),
        validation_split=validation_split,
        verbose=verbose,
        shuffle=False  # Important: don't shuffle time series data
    )
    
    # Evaluate on test set
    y_test_pred = model.predict(X_test, verbose=0).flatten()
    
    # Compute metrics
    metrics = compute_metrics(y_test.reshape(-1, 1), y_test_pred.reshape(-1, 1))
    
    return {
        'model': model,
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': feature_names,
        'test_predictions': y_test_pred,
        'test_dates': dates_test,
        'metrics': metrics,
        'history': history
    }


if __name__ == "__main__":
    # Test the MLP model
    print("=" * 70)
    print("Testing MLP Forecaster")
    print("=" * 70)
    
    try:
        result = train_mlp_forecaster(
            lookback=3,
            forecast_horizon=1,
            hidden_layers=[32, 16],
            epochs=10,
            verbose=1
        )
        print(f"\n✓ Training completed!")
        print(f"  - Features: {len(result['feature_names'])}")
        print(f"  - Test RMSE: {result['metrics']['rmse']:.4f}")
        print(f"  - Test MAE: {result['metrics']['mae']:.4f}")
        print(f"  - Test samples: {len(result['y_test'])}")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nNote: This is expected if macro CSV files don't exist yet.")
        import traceback
        traceback.print_exc()

