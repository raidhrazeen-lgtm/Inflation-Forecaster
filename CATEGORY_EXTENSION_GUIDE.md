# CPI Category Extension - Quick Reference

## What Was Implemented

✅ **Complete CPI Category Visualization System**

### New Files Created
- `data_loader.py` - Loads CPI categories from mm23 dataset
- `IMPLEMENTATION_SUMMARY.md` - Detailed implementation documentation

### Files Updated
- `app.py` - Added "Inflation by Category" section with interactive chart
- `data_processor.py` - Added `get_dataset()` function for category features

### Files Ready for Extension
- `forecast_model.py` - Infrastructure ready for multivariate inputs (currently univariate)

## Quick Start

### 1. View Categories in Dashboard

```bash
streamlit run app.py
```

**Steps:**
1. Open the dashboard
2. Scroll to sidebar → "CPI Categories" section
3. Select categories to display (default: first 5)
4. View the "Inflation by Category" chart below historical data
5. See summary table with latest values and 5-year averages

### 2. Use Category Data Programmatically

```python
from data_loader import load_cpi_data_with_categories

# Load all categories
df, info = load_cpi_data_with_categories('mm23.csv', use_cpi=True)

# Access headline
headline = df['Headline']

# Access categories
food = df['Food and non-alcoholic beverages']
transport = df['Transport']

# Get all category names
categories = [col for col in df.columns if col != 'Headline']
```

### 3. Prepare Dataset for Model (Multivariate Mode)

```python
from data_processor import get_dataset

# Univariate (backward compatible - current behavior)
data = get_dataset(use_category_features=False)
headline = data['headline']  # Series

# Multivariate (ready for future model enhancement)
data = get_dataset(
    use_category_features=True,
    category_columns=['Food and non-alcoholic beverages', 'Transport']  # Optional
)
features = data['features']  # DataFrame with Headline + categories
```

## Available Categories

All 12 main CPI categories are available:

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

## Dashboard Features

### Category Visualization
- **Interactive Plotly chart** with multiple category lines
- **Color-coded** categories for easy distinction
- **Hover tooltips** showing date, category name, and inflation rate
- **Multi-select** sidebar control to choose which categories to display

### Category Summary Table
- **Latest inflation reading** for each selected category
- **5-year average** (if sufficient data available)
- **Clean, readable format**

## Column Name Mapping

The system automatically finds these columns in `mm23.csv`:

| Category | Column Pattern |
|----------|---------------|
| Headline | `CPI ANNUAL RATE 00: ALL ITEMS 2015=100` |
| Food | `CPI ANNUAL RATE 01 : FOOD AND NON-ALCOHOLIC BEVERAGES` |
| Alcohol | `CPI ANNUAL RATE 02 : ALCOHOLIC BEVERAGES,TOBACCO` |
| Clothing | `CPI ANNUAL RATE 03 : CLOTHING AND FOOTWEAR` |
| Housing | `CPI ANNUAL RATE 04 : HOUSING, WATER AND FUELS` |
| Furniture | `CPI ANNUAL RATE 05 : FURN, HH EQUIP & REPAIR` |
| Health | `CPI ANNUAL RATE 06 : HEALTH` |
| Transport | `CPI ANNUAL RATE 07 : TRANSPORT` |
| Communication | `CPI ANNUAL RATE 08 : COMMUNICATION` |
| Recreation | `CPI ANNUAL RATE 09 : RECREATION & CULTURE` |
| Education | `CPI ANNUAL RATE 10 : EDUCATION` |
| Restaurants | `CPI ANNUAL RATE 11 : HOTELS, CAFES AND RESTAURANTS` |
| Miscellaneous | `CPI ANNUAL RATE 12 : MISCELLANEOUS GOODS AND SERVICES` |

**Note:** Pattern matching is case-insensitive and flexible.

## Testing

### Test Data Loading
```bash
python3 data_loader.py
```

Should show:
- ✓ All 12 categories found
- ✓ 36 data points loaded (1989-2024)
- ✓ Sample data and statistics

### Test Dashboard
```bash
streamlit run app.py
```

Should show:
- ✓ Category multi-select in sidebar
- ✓ Category chart displays
- ✓ Summary table with values

## Future Enhancements

To enable category features in forecasting model:

1. Update `forecast_model.py`:
   - Modify `prepare_data()` to accept DataFrame
   - Handle multi-feature scaling
   - Update input shape: `(samples, timesteps, n_features)`

2. Use in dashboard:
   ```python
   dataset = get_dataset(use_category_features=True)
   # Pass dataset['features'] to model
   ```

## Troubleshooting

**Categories not appearing?**
- Check: Run `python3 data_loader.py` to verify columns found
- Ensure `mm23.csv` is in the same directory

**Chart not showing?**
- Select at least one category in sidebar
- Check browser console for errors

**Import errors?**
- Ensure all files are in the same directory
- Check Python version (3.8+)

## Key Assumptions

1. **Data Format**: Annual CPI data (1989-2024, 36 data points)
2. **File**: `mm23.csv` in project root
3. **Column Names**: Pattern-based matching (flexible)
4. **Frequency**: Annual (same as existing headline CPI)

## Documentation

- **Full Implementation Details**: See `IMPLEMENTATION_SUMMARY.md`
- **Code Comments**: All new code is well-documented
- **Type Hints**: Functions include clear parameter descriptions

