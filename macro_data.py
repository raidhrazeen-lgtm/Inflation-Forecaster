"""
Macroeconomic data loader and merger
Loads CPI headline data and additional macroeconomic predictors from CSV files
Aligns and merges all series to common monthly frequency
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_macro_dataset(cpi_path: str, macro_dir: str) -> pd.DataFrame:
    """
    Load CPI headline data and macroeconomic predictors, merge on common dates
    
    This function:
    1. Loads headline CPI YoY from the main dataset
    2. Loads all macro series from CSV files in macro_dir
    3. Aligns all series to monthly frequency
    4. Inner-joins on common monthly dates
    5. Returns a clean DataFrame ready for modeling
    
    Args:
        cpi_path: Path to CPI data file (e.g., 'data/cpi_categories.csv' or 'mm23.csv')
        macro_dir: Directory containing macro CSV files (e.g., 'data/macro/')
    
    Returns:
        DataFrame with datetime index and columns:
            - cpi_yoy: Headline CPI YoY (target variable)
            - oil_price: Oil price series
            - unemployment_rate: Unemployment rate
            - consumer_confidence: Consumer confidence index
            - money_supply_m4: Money supply M4
            - gbp_usd: GBP/USD exchange rate
            - avg_earnings: Average earnings
    
    Notes:
        - All series are resampled to monthly frequency if needed
        - Only dates present in all series are kept (inner join)
        - Missing values at start/end are handled gracefully
    """
    macro_dir_path = Path(macro_dir)
    
    if not macro_dir_path.exists():
        raise ValueError(f"Macro directory not found: {macro_dir}")
    
    # Define expected macro files
    macro_files = {
        'oil_price': 'oil_price.csv',
        'unemployment_rate': 'unemployment_rate.csv',
        'consumer_confidence': 'consumer_confidence.csv',
        'money_supply_m4': 'money_supply_m4.csv',
        'gbp_usd': 'gbp_usd.csv',
        'avg_earnings': 'avg_earnings.csv'
    }
    
    # Load headline CPI YoY
    # Try loading from cpi_categories.csv first (if it exists)
    cpi_path_obj = Path(cpi_path)
    
    if cpi_path_obj.exists():
        df_cpi = pd.read_csv(cpi_path)
        
        # Check if it's the categories CSV (has Headline column)
        if 'Headline' in df_cpi.columns:
            if 'Date' in df_cpi.columns:
                df_cpi['Date'] = pd.to_datetime(df_cpi['Date'])
                df_cpi.set_index('Date', inplace=True)
            elif isinstance(df_cpi.index, pd.DatetimeIndex):
                pass  # Already datetime index
            else:
                raise ValueError(f"Could not find date column/index in {cpi_path}")
            
            cpi_series = df_cpi['Headline'].copy()
        else:
            # Try loading from original data_processor format
            from data_processor import load_inflation_data
            cpi_series = load_inflation_data(cpi_path)
    else:
        # Fallback: try loading from original format
        try:
            from data_processor import load_inflation_data
            cpi_series = load_inflation_data(cpi_path)
        except:
            raise ValueError(f"Could not load CPI data from {cpi_path}")
    
    # Resample CPI to monthly if needed (it's likely annual)
    if len(cpi_series) < 100:  # Likely annual data
        # Resample annual to monthly by forward filling
        cpi_series = cpi_series.resample('MS').ffill()
    
    # Ensure monthly frequency
    cpi_series = cpi_series.resample('MS').last()
    
    # Create result DataFrame with CPI
    result = pd.DataFrame({'cpi_yoy': cpi_series})
    result = result.dropna()
    
    print(f"Loaded CPI data: {len(result)} monthly observations")
    print(f"CPI date range: {result.index.min()} to {result.index.max()}")
    
    # Load each macro series
    macro_data = {}
    
    for series_name, filename in macro_files.items():
        file_path = macro_dir_path / filename
        
        if not file_path.exists():
            print(f"Warning: {filename} not found, skipping {series_name}")
            continue
        
        try:
            df_macro = pd.read_csv(file_path)
            
            # Standardize column names (expect 'date' and 'value')
            if 'date' in df_macro.columns:
                date_col = 'date'
            elif 'Date' in df_macro.columns:
                date_col = 'Date'
            else:
                print(f"Warning: Could not find date column in {filename}, skipping")
                continue
            
            if 'value' in df_macro.columns:
                value_col = 'value'
            elif 'Value' in df_macro.columns:
                value_col = 'Value'
            else:
                # Try to find the numeric column
                numeric_cols = df_macro.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) == 1:
                    value_col = numeric_cols[0]
                else:
                    print(f"Warning: Could not find value column in {filename}, skipping")
                    continue
            
            # Parse date and set as index
            df_macro[date_col] = pd.to_datetime(df_macro[date_col])
            df_macro.set_index(date_col, inplace=True)
            
            # Extract series
            macro_series = df_macro[value_col].copy()
            macro_series.name = series_name
            
            # Resample to monthly frequency (in case it's not already)
            macro_series = macro_series.resample('MS').last()
            
            # Store
            macro_data[series_name] = macro_series
            
            print(f"  ✓ Loaded {series_name}: {len(macro_series)} observations")
            
        except Exception as e:
            print(f"Warning: Error loading {filename}: {str(e)}, skipping")
            continue
    
    # Merge all macro series with CPI
    for series_name, series in macro_data.items():
        result = result.join(series, how='inner')
    
    # Drop rows with any NaN values
    result = result.dropna()
    
    print(f"\nFinal merged dataset: {len(result)} monthly observations")
    print(f"Date range: {result.index.min()} to {result.index.max()}")
    print(f"Columns: {result.columns.tolist()}")
    
    return result


if __name__ == "__main__":
    # Test the macro data loader
    print("=" * 70)
    print("Testing Macro Data Loader")
    print("=" * 70)
    
    # Test with sample paths
    cpi_path = 'data/cpi_categories.csv'
    macro_dir = 'data/macro/'
    
    try:
        df = load_macro_dataset(cpi_path, macro_dir)
        print("\n" + "=" * 70)
        print("Sample Data:")
        print("=" * 70)
        print(df.head(10))
        print("\n" + "=" * 70)
        print("Data Summary:")
        print("=" * 70)
        print(df.describe())
        print("\n" + "=" * 70)
        print("Data Info:")
        print("=" * 70)
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("\nNote: This is expected if macro CSV files don't exist yet.")
        print("Create CSV files in data/macro/ with 'date' and 'value' columns.")

