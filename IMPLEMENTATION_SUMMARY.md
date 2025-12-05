# CPI Category Extension - Implementation Summary

## Overview

Successfully extended the UK Inflation Forecaster dashboard to include CPI data by category. The implementation adds visualization of inflation rates across 12 main CPI categories and prepares the infrastructure for multivariate forecasting using category features.

## File Structure

```
Neural Networks/
├── app.py                    # ✅ UPDATED - Added category visualization section
├── data_processor.py         # ✅ UPDATED - Added get_dataset() function for category features
├── data_loader.py            # ✅ NEW - Loads CPI categories from mm23 dataset
├── forecast_model.py         # ⚠️ Ready for multivariate extension (currently univariate)
├── mm23.csv                  # Data file (used)
└── requirements.txt          # No changes needed
```

## Implementation Details

### 1. Data Pipeline (`data_loader.py`)

**Created:** New module for loading CPI category data

**Key Functions:**
- `load_cpi_data_with_categories()`: Loads headline CPI + all 12 category columns
- `save_cpi_categories_csv()`: Saves processed data to CSV (optional)
- `get_category_names()`: Returns list of category column names

**Column Detection:**
The module searches for columns matching these patterns:
- Headline: `CPI ANNUAL RATE 00: ALL ITEMS 2015=100`
- Categories: `CPI ANNUAL RATE [01-12] : [CATEGORY NAME] 2015=100`

**Categories Loaded:**
1. Food and non-alcoholic beverages (01)
2. Alcohol and tobacco (02)
3. Clothing and footwear (03)
4. Housing, water, electricity, gas and other fuels (04)
5. Furniture, household equipment and maintenance (05)
6. Health (06)
7. Transport (07)
8. Communication (08)
9. Recreation and culture (09)
10. Education (10)
11. Restaurants and hotels (11)
12. Miscellaneous goods and services (12)

**Example Usage:**
```python
from data_loader import load_cpi_data_with_categories

df, category_info = load_cpi_data_with_categories('mm23.csv', use_cpi=True)
# df contains: Headline + 12 category columns with datetime index
```

### 2. Backend API / Model Inputs (`data_processor.py`)

**Updated:** Added `get_dataset()` function

**Key Features:**
- **Backward Compatible**: Existing `load_inflation_data()` still works
- **Univariate Mode** (`use_category_features=False`): Returns only headline CPI
- **Multivariate Mode** (`use_category_features=True`): Returns headline + selected categories

**Function Signature:**
```python
def get_dataset(file_path='mm23.csv', 
                use_category_features=False, 
                category_columns=None):
    """
    Returns:
        dict with keys:
            - 'headline': pandas Series (target variable)
            - 'features': pandas DataFrame (headline only or headline + categories)
            - 'categories': list of category column names used
    """
```

**Example Usage:**
```python
from data_processor import get_dataset

# Univariate (backward compatible)
data = get_dataset(use_category_features=False)
headline = data['headline']  # Series

# Multivariate (with all categories)
data = get_dataset(use_category_features=True)
features = data['features']  # DataFrame with Headline + 12 categories

# Multivariate (with selected categories)
data = get_dataset(use_category_features=True, 
                   category_columns=['Food and non-alcoholic beverages', 'Transport'])
```

### 3. Dashboard UI (`app.py`)

**Added:** "Inflation by Category" section

**Location:** After "Historical Inflation Data" chart, before statistics section

**Features:**

#### Sidebar Controls
- **Multi-select dropdown** for CPI categories
- Default selection: First 5 categories
- All 12 categories available for selection

#### Main Content Area

1. **Interactive Line Chart**
   - Plotly chart showing selected categories over time
   - Each category has a unique color
   - Hover tooltips with date, category name, and inflation rate
   - Chart title: "CPI Inflation by Category"
   - Y-axis: "Inflation Rate (%)"
   - X-axis: "Year"

2. **Category Summary Table**
   - Latest inflation reading for each selected category
   - 5-year average (if data available)
   - Clean, readable format

**Code Snippet:**
```python
# Category selection in sidebar
if category_data is not None:
    available_categories = [col for col in category_data.columns if col != 'Headline']
    selected_categories = st.sidebar.multiselect(
        "Select CPI Categories to Display",
        options=available_categories,
        default=available_categories[:5]
    )
    
    # Visualization section with Plotly chart
    # Summary table with latest values and 5-year averages
```

### 4. Model Extension (Future Work)

**Status:** Infrastructure ready, model enhancement pending

The `forecast_model.py` currently supports univariate inputs. To enable multivariate forecasting:

1. Update `prepare_data()` to accept DataFrame (multivariate)
2. Handle scaling for multiple features
3. Update model input shape: `(samples, timesteps, n_features)`
4. Modify forecast methods to handle category inputs

**Current State:**
- Model works with headline CPI only (backward compatible)
- Data pipeline ready to provide category features
- Dashboard shows categories but doesn't use them in forecasting (yet)

## Column Name Assumptions

### Headline CPI Column
- **Pattern:** `CPI ANNUAL RATE 00: ALL ITEMS 2015=100`
- **Alternative:** Also searches for `CPI ANNUAL RATE` + `ALL ITEMS`

### Category Columns
The module uses pattern matching to find categories:

| Code | Pattern | Full Column Name |
|------|---------|------------------|
| 01 | `CPI ANNUAL RATE 01 : FOOD` | CPI ANNUAL RATE 01 : FOOD AND NON-ALCOHOLIC BEVERAGES 2015=100 |
| 02 | `CPI ANNUAL RATE 02 : ALCOHOLIC` | CPI ANNUAL RATE 02 : ALCOHOLIC BEVERAGES,TOBACCO 2015=100 |
| 03 | `CPI ANNUAL RATE 03 : CLOTHING` | CPI ANNUAL RATE 03 : CLOTHING AND FOOTWEAR 2015=100 |
| 04 | `CPI ANNUAL RATE 04 : HOUSING` | CPI ANNUAL RATE 04 : HOUSING, WATER AND FUELS 2015=100 |
| 05 | `CPI ANNUAL RATE 05 : FURN` | CPI ANNUAL RATE 05 : FURN, HH EQUIP & REPAIR OF THE HOUSE 2015=100 |
| 06 | `CPI ANNUAL RATE 06 : HEALTH` | CPI ANNUAL RATE 06 : HEALTH 2015=100 |
| 07 | `CPI ANNUAL RATE 07 : TRANSPORT` | CPI ANNUAL RATE 07 : TRANSPORT 2015=100 |
| 08 | `CPI ANNUAL RATE 08 : COMMUNICATION` | CPI ANNUAL RATE 08 : COMMUNICATION 2015=100 |
| 09 | `CPI ANNUAL RATE 09 : RECREATION` | CPI ANNUAL RATE 09 : RECREATION & CULTURE 2015=100 |
| 10 | `CPI ANNUAL RATE 10 : EDUCATION` | CPI ANNUAL RATE 10 : EDUCATION 2015=100 |
| 11 | `CPI ANNUAL RATE 11 : HOTELS` | CPI ANNUAL RATE 11 : HOTELS, CAFES AND RESTAURANTS 2015=100 |
| 12 | `CPI ANNUAL RATE 12 : MISCELLANEOUS` | CPI ANNUAL RATE 12 : MISCELLANEOUS GOODS AND SERVICES 2015=100 |

**Verification:**
To verify column names in your dataset, run:
```python
python3 data_loader.py
```

This will print all found columns and any missing patterns.

## Key Code Snippets

### Loading Category Data
```python
from data_loader import load_cpi_data_with_categories

df_categories, category_info = load_cpi_data_with_categories('mm23.csv', use_cpi=True)
# df_categories: DataFrame with 'Headline' + 12 category columns
# category_info: Dict with column mapping info
```

### Using Category Features in Model
```python
from data_processor import get_dataset

# Prepare multivariate dataset
dataset = get_dataset(
    file_path='mm23.csv',
    use_category_features=True,
    category_columns=['Food and non-alcoholic beverages', 'Transport']  # Optional
)

headline = dataset['headline']      # Target variable (Series)
features = dataset['features']      # Features (DataFrame: Headline + categories)
categories = dataset['categories']  # List of category names used
```

### Dashboard Category Visualization
```python
# In app.py - Category chart creation
fig_categories = go.Figure()

for idx, category in enumerate(selected_categories):
    fig_categories.add_trace(go.Scatter(
        x=category_data.index,
        y=category_data[category],
        mode='lines+markers',
        name=category,
        hovertemplate=f'<b>{category}</b><br>Date: %{x|%Y-%m-%d}<br>Inflation: %{y:.2f}%'
    ))
```

## Testing

### Verify Data Loading
```bash
python3 data_loader.py
```

Expected output:
- Lists all 12 categories found
- Shows sample data (first 10 rows)
- Shows data summary statistics

### Verify Dashboard
```bash
streamlit run app.py
```

Expected behavior:
- Dashboard loads successfully
- Sidebar shows "CPI Categories" section
- Multi-select dropdown appears with 12 categories
- Category chart displays selected categories
- Summary table shows latest values and 5-year averages

## Future Enhancements

1. **Multivariate Forecasting**
   - Update `forecast_model.py` to accept category features
   - Train LSTM with multiple input features
   - Generate forecasts using category trends

2. **Category Contribution Analysis**
   - Show which categories drive headline inflation
   - Calculate category weights/contributions

3. **Category Forecasts**
   - Individual category forecasts
   - Aggregate to headline forecast

4. **Interactive Features**
   - Category comparison tools
   - Historical trend analysis by category

## Notes

- All changes maintain backward compatibility
- Existing functionality (headline CPI forecasting) unchanged
- Category visualization is additive - doesn't break existing charts
- Data loading is cached in Streamlit for performance
- Column name matching is case-insensitive and pattern-based

## Assumptions Made

1. **Data Format**: Annual CPI data (rows start at row 6, first column is dates)
2. **Date Format**: Years as 4-digit strings (e.g., "1989")
3. **Column Naming**: Uses pattern matching to find categories (flexible)
4. **Data Frequency**: Annual (same as existing headline CPI)
5. **Missing Data**: Handled gracefully with NaN values

## Troubleshooting

**Issue**: Categories not loading
- **Check**: Run `python3 data_loader.py` to see which columns are found
- **Solution**: Verify column names match patterns in `CPI_CATEGORIES` dict

**Issue**: Dashboard shows no categories
- **Check**: Check browser console for errors
- **Solution**: Verify `data_loader.py` imports successfully

**Issue**: Category chart not displaying
- **Check**: Ensure at least one category is selected in sidebar
- **Solution**: Select categories using the multi-select dropdown

