# Creating Macro Economic Data Files

## ⚠️ Important: Sample Files Created

I've created **sample/template CSV files** for you to replace with your actual data. The current files contain placeholder data for 2020 only.

## Required CSV Files

You need to create or update these 6 CSV files in `data/macro/`:

1. **oil_price.csv** - Oil prices (e.g., Brent Crude)
2. **unemployment_rate.csv** - UK unemployment rate (%)
3. **consumer_confidence.csv** - Consumer confidence index
4. **money_supply_m4.csv** - UK M4 money supply (£ billions)
5. **gbp_usd.csv** - GBP/USD exchange rate
6. **avg_earnings.csv** - Average weekly/monthly earnings (£)

## CSV Format

Each file must have exactly 2 columns:

```csv
date,value
2020-01-01,45.2
2020-02-01,46.1
2020-03-01,47.5
...
```

### Column Requirements:
- **Column 1**: `date` or `Date` (datetime format: YYYY-MM-DD)
- **Column 2**: `value` or `Value` (numeric values)
- **Frequency**: Monthly recommended (MS = Month Start)

## Data Sources Suggestions

### 1. Oil Price
- Source: Office for National Statistics (ONS), FRED, or World Bank
- Unit: £ per barrel or $ per barrel (be consistent)

### 2. Unemployment Rate
- Source: ONS Labour Market Statistics
- Unit: Percentage (%)

### 3. Consumer Confidence
- Source: GfK Consumer Confidence Index (UK)
- Unit: Index (typically 0-200 range)

### 4. Money Supply M4
- Source: Bank of England statistics
- Unit: £ billions

### 5. GBP/USD Exchange Rate
- Source: Bank of England, FRED, or OANDA
- Unit: GBP per USD (or USD per GBP - be consistent)

### 6. Average Earnings
- Source: ONS Average Weekly Earnings (AWE)
- Unit: £ per week or £ per month (be consistent)

## Quick Start

### Option 1: Replace Sample Files
1. Open each CSV file in the `data/macro/` directory
2. Replace the placeholder data with your real data
3. Keep the same format: `date,value` header and monthly dates

### Option 2: Create New Files
1. Download data from your sources
2. Format as CSV with `date` and `value` columns
3. Save in `data/macro/` with the exact filenames listed above

## Date Alignment

**Important**: The dates in your macro CSV files should overlap with your CPI data dates for proper merging. The system will:
- Resample all series to monthly frequency
- Inner-join on common dates (only dates present in ALL series)

## Example Data Range

If your CPI data goes from 2010 to 2024, your macro files should ideally cover a similar or overlapping range.

## Testing

After adding your data:
1. Restart Streamlit app
2. Try running the Macro Predictors Model
3. The system will show which files loaded successfully

## Notes

- Missing files will be skipped with a warning
- At least one macro predictor must be available
- More complete data = better model performance
- Ensure consistent date formats across all files

