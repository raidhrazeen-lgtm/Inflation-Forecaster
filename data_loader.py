"""
Data loader module for UK CPI inflation data by category
Loads headline CPI and category-specific CPI data from ONS dataset
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')


# Define main CPI categories and their column patterns
CPI_CATEGORIES = {
    '01': {
        'code': '01',
        'name': 'Food and non-alcoholic beverages',
        'pattern': 'CPI ANNUAL RATE 01 : FOOD AND NON-ALCOHOLIC BEVERAGES'
    },
    '02': {
        'code': '02',
        'name': 'Alcohol and tobacco',
        'pattern': 'CPI ANNUAL RATE 02 : ALCOHOLIC BEVERAGES,TOBACCO'
    },
    '03': {
        'code': '03',
        'name': 'Clothing and footwear',
        'pattern': 'CPI ANNUAL RATE 03 : CLOTHING AND FOOTWEAR'
    },
    '04': {
        'code': '04',
        'name': 'Housing, water, electricity, gas and other fuels',
        'pattern': 'CPI ANNUAL RATE 04 : HOUSING, WATER AND FUELS'
    },
    '05': {
        'code': '05',
        'name': 'Furniture, household equipment and maintenance',
        'pattern': 'CPI ANNUAL RATE 05 : FURN, HH EQUIP & REPAIR'
    },
    '06': {
        'code': '06',
        'name': 'Health',
        'pattern': 'CPI ANNUAL RATE 06 : HEALTH'
    },
    '07': {
        'code': '07',
        'name': 'Transport',
        'pattern': 'CPI ANNUAL RATE 07 : TRANSPORT'
    },
    '08': {
        'code': '08',
        'name': 'Communication',
        'pattern': 'CPI ANNUAL RATE 08 : COMMUNICATION'
    },
    '09': {
        'code': '09',
        'name': 'Recreation and culture',
        'pattern': 'CPI ANNUAL RATE 09 : RECREATION & CULTURE'
    },
    '10': {
        'code': '10',
        'name': 'Education',
        'pattern': 'CPI ANNUAL RATE 10 : EDUCATION'
    },
    '11': {
        'code': '11',
        'name': 'Restaurants and hotels',
        'pattern': 'CPI ANNUAL RATE 11 : HOTELS, CAFES AND RESTAURANTS'
    },
    '12': {
        'code': '12',
        'name': 'Miscellaneous goods and services',
        'pattern': 'CPI ANNUAL RATE 12 : MISCELLANEOUS GOODS AND SERVICES'
    }
}


def find_column_by_pattern(df, pattern):
    """
    Find a column in the dataframe that matches a pattern (case-insensitive)
    
    Args:
        df: DataFrame to search
        pattern: Pattern string to search for
    
    Returns:
        Column name if found, None otherwise
    """
    pattern_upper = pattern.upper()
    for col in df.columns:
        if pattern_upper in str(col).upper():
            return col
    return None


def load_cpi_data_with_categories(file_path='mm23.csv', use_cpi=True):
    """
    Load headline CPI/CPIH and all category CPI data from ONS dataset
    
    Args:
        file_path: Path to the mm23.csv or mm23.xlsx file
        use_cpi: If True, use CPI; if False, use CPIH (Consumer Prices Index including Housing)
    
    Returns:
        DataFrame with datetime index and columns for headline and each category
    """
    # Check if file exists
    if not os.path.exists(file_path):
        # Try alternative file extensions
        base_name = file_path.replace('.csv', '').replace('.xlsx', '')
        if os.path.exists(f'{base_name}.xlsx'):
            file_path = f'{base_name}.xlsx'
        elif os.path.exists(f'{base_name}.csv'):
            file_path = f'{base_name}.csv'
        else:
            raise FileNotFoundError(f"Could not find data file: {file_path}")
    
    # Read the CSV file
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path, low_memory=False)
    
    # Determine which index to use (CPI or CPIH)
    index_type = 'CPI' if use_cpi else 'CPIH'
    
    # Find headline column
    headline_pattern = f'{index_type} ANNUAL RATE 00' if use_cpi else f'{index_type} ANNUAL RATE 00'
    headline_col = None
    
    for col in df.columns:
        col_str = str(col).upper()
        if index_type in col_str and 'ANNUAL RATE' in col_str:
            if use_cpi and ('00' in col_str or 'ALL ITEMS' in col_str):
                headline_col = col
                break
            elif not use_cpi and ('00' in col_str or 'ALL ITEMS' in col_str):
                headline_col = col
                break
    
    if headline_col is None:
        raise ValueError(f"Could not find {index_type} ANNUAL RATE column")
    
    print(f"Found headline column: {headline_col}")
    
    # Extract dates (from first column, starting from row 6)
    dates_raw = df.iloc[6:, 0].values
    
    # Extract headline inflation values
    headline_raw = df.iloc[6:, df.columns.get_loc(headline_col)].values
    headline_values = pd.to_numeric(headline_raw, errors='coerce')
    
    # Create date index - convert year strings to datetime
    dates = []
    for date_val in dates_raw:
        if isinstance(date_val, str) and len(date_val) == 4 and date_val.isdigit():
            try:
                dates.append(datetime(int(date_val), 1, 1))
            except:
                dates.append(None)
        elif isinstance(date_val, str) and len(date_val) >= 4:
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
    
    # Create DataFrame with headline CPI
    result_dict = {'Date': dates, 'Headline': headline_values}
    category_columns_found = {}
    
    # Find and extract category columns
    print("\nSearching for CPI category columns...")
    for cat_code, cat_info in CPI_CATEGORIES.items():
        pattern = cat_info['pattern']
        col_name = find_column_by_pattern(df, pattern)
        
        if col_name:
            category_raw = df.iloc[6:, df.columns.get_loc(col_name)].values
            category_values = pd.to_numeric(category_raw, errors='coerce')
            
            # Use a clean column name
            clean_name = cat_info['name']
            result_dict[clean_name] = category_values
            category_columns_found[cat_code] = {
                'column_name': col_name,
                'clean_name': clean_name,
                'values': category_values
            }
            print(f"  ✓ Found: {clean_name} (from column: {col_name})")
        else:
            print(f"  ✗ Not found: {clean_name} (pattern: {pattern})")
    
    # Create DataFrame
    df_result = pd.DataFrame(result_dict)
    
    # Remove rows with missing dates
    df_result = df_result[df_result['Date'].notna()].copy()
    
    # Remove rows where all values are NaN
    df_result = df_result.dropna(subset=['Headline'])
    
    # Sort by date
    df_result = df_result.sort_values('Date').reset_index(drop=True)
    
    # Set date as index
    df_result.set_index('Date', inplace=True)
    
    # Ensure proper datetime index
    df_result.index = pd.to_datetime(df_result.index)
    
    print(f"\n✓ Loaded {len(df_result)} data points")
    print(f"  Date range: {df_result.index.min()} to {df_result.index.max()}")
    print(f"  Categories loaded: {len(category_columns_found)}")
    
    return df_result, category_columns_found


def save_cpi_categories_csv(df, output_path='data/cpi_categories.csv'):
    """
    Save CPI categories DataFrame to CSV
    
    Args:
        df: DataFrame with CPI data
        output_path: Path to save the CSV file
    """
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=True)
    print(f"✓ Saved CPI categories data to {output_path}")
    
    return output_path


def get_category_names(df):
    """
    Get list of category column names from the DataFrame
    
    Args:
        df: DataFrame with CPI data
    
    Returns:
        List of category column names (excluding 'Headline')
    """
    return [col for col in df.columns if col != 'Headline']


if __name__ == "__main__":
    # Test the data loading
    print("=" * 70)
    print("Testing CPI Data Loader with Categories")
    print("=" * 70)
    
    try:
        # Try loading with CPI first
        df_cpi, categories_found = load_cpi_data_with_categories('mm23.csv', use_cpi=True)
        
        print("\n" + "=" * 70)
        print("Sample Data:")
        print("=" * 70)
        print(df_cpi.head(10))
        print("\n" + "=" * 70)
        print("Data Summary:")
        print("=" * 70)
        print(df_cpi.describe())
        
        print("\n" + "=" * 70)
        print("Category Columns Found:")
        print("=" * 70)
        for code, info in categories_found.items():
            print(f"{code}: {info['clean_name']}")
        
        # Save to CSV
        output_path = save_cpi_categories_csv(df_cpi)
        print(f"\n✓ Data saved to: {output_path}")
        
    except Exception as e:
        print(f"\n✗ Error loading data: {str(e)}")
        import traceback
        traceback.print_exc()

