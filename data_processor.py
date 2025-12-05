"""
Data processing module for UK inflation data
Extracts and cleans inflation data from the ONS dataset
Supports both univariate (headline only) and multivariate (with categories) data loading
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import the category data loader
try:
    from data_loader import load_cpi_data_with_categories, get_category_names
except ImportError:
    # Fallback if data_loader is not available
    load_cpi_data_with_categories = None
    get_category_names = None


def load_inflation_data(file_path='mm23.csv'):
    """
    Load and process UK inflation data from CSV file
    
    Returns:
        tuple: (dates, inflation_values) as pandas Series
    """
    # Read the CSV file
    df = pd.read_csv(file_path, low_memory=False)
    
    # Find the main CPIH annual rate column
    inflation_col = None
    for col in df.columns:
        col_str = str(col).upper()
        if 'CPIH ANNUAL RATE 00' in col_str or ('CPIH ANNUAL RATE' in col_str and 'ALL ITEMS' in col_str):
            inflation_col = col
            break
    
    if inflation_col is None:
        raise ValueError("Could not find CPIH ANNUAL RATE column")
    
    # Extract dates (from first column, starting from row 6)
    dates_raw = df.iloc[6:, 0].values
    
    # Extract inflation values
    inflation_raw = df.iloc[6:, df.columns.get_loc(inflation_col)].values
    
    # Convert to numeric, handling any non-numeric values
    inflation_values = pd.to_numeric(inflation_raw, errors='coerce')
    
    # Create date index - convert year strings to datetime
    dates = []
    for date_val in dates_raw:
        if isinstance(date_val, str) and len(date_val) == 4 and date_val.isdigit():
            # Year format (YYYY)
            try:
                dates.append(datetime(int(date_val), 1, 1))
            except:
                dates.append(None)
        elif isinstance(date_val, str) and len(date_val) >= 4:
            # Try to parse other date formats
            try:
                if '/' in date_val:
                    parts = date_val.split('/')
                    if len(parts) == 2:
                        month, year = int(parts[0]), int(parts[1])
                        dates.append(datetime(year if year > 50 else 2000 + year, month, 1))
                    else:
                        dates.append(None)
                else:
                    dates.append(None)
            except:
                dates.append(None)
        else:
            dates.append(None)
    
    # Create DataFrame
    df_clean = pd.DataFrame({
        'Date': dates,
        'Inflation': inflation_values
    })
    
    # Remove rows with missing dates or inflation values
    df_clean = df_clean.dropna(subset=['Date', 'Inflation'])
    
    # Sort by date
    df_clean = df_clean.sort_values('Date').reset_index(drop=True)
    
    # Set date as index
    df_clean.set_index('Date', inplace=True)
    
    # Ensure proper datetime index
    df_clean.index = pd.to_datetime(df_clean.index)
    
    return df_clean['Inflation']


def prepare_forecast_data(series, lookback=12, forecast_horizon=1):
    """
    Prepare time series data for forecasting (univariate)
    
    Args:
        series: pandas Series with datetime index
        lookback: number of past periods to use as features
        forecast_horizon: number of periods ahead to forecast
    
    Returns:
        tuple: (X, y) arrays for training
    """
    # Remove any remaining NaN values
    series = series.dropna()
    
    # Create sequences
    X, y = [], []
    
    for i in range(len(series) - lookback - forecast_horizon + 1):
        X.append(series.iloc[i:i+lookback].values)
        y.append(series.iloc[i+lookback:i+lookback+forecast_horizon].values)
    
    return np.array(X), np.array(y)


def get_dataset(file_path='mm23.csv', use_category_features=False, category_columns=None):
    """
    Get dataset for model training - supports both univariate and multivariate modes
    
    Args:
        file_path: Path to the data file
        use_category_features: If True, include category CPI as features (multivariate)
                              If False, use only headline CPI (univariate, backward compatible)
        category_columns: List of category column names to include. If None, includes all categories.
    
    Returns:
        dict with keys:
            - 'headline': pandas Series with headline CPI (target variable)
            - 'features': pandas DataFrame with features (headline only if use_category_features=False,
                         or headline + categories if True)
            - 'categories': list of category column names used
    """
    if use_category_features and load_cpi_data_with_categories is not None:
        # Load data with categories
        df_categories, category_info = load_cpi_data_with_categories(file_path, use_cpi=True)
        
        # Extract headline CPI (target variable)
        headline_series = df_categories['Headline'].copy()
        
        # Select which category columns to use as features
        if category_columns is None:
            # Use all categories
            category_cols = [col for col in df_categories.columns if col != 'Headline']
        else:
            # Use specified categories only
            category_cols = [col for col in category_columns if col in df_categories.columns]
        
        # Create features DataFrame: headline + selected categories
        feature_cols = ['Headline'] + category_cols
        features_df = df_categories[feature_cols].copy()
        
        return {
            'headline': headline_series,
            'features': features_df,
            'categories': category_cols
        }
    else:
        # Backward compatible: univariate mode (headline only)
        headline_series = load_inflation_data(file_path)
        
        return {
            'headline': headline_series,
            'features': headline_series.to_frame(name='Headline'),
            'categories': []
        }


if __name__ == "__main__":
    # Test the data loading
    print("Loading inflation data...")
    inflation_data = load_inflation_data()
    print(f"\nLoaded {len(inflation_data)} data points")
    print(f"Date range: {inflation_data.index.min()} to {inflation_data.index.max()}")
    print(f"\nFirst 10 values:")
    print(inflation_data.head(10))
    print(f"\nLast 10 values:")
    print(inflation_data.tail(10))
    print(f"\nBasic statistics:")
    print(inflation_data.describe())

