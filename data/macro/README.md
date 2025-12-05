# Macro Economic Data Files

## Expected CSV Files

Place the following CSV files in this directory (`data/macro/`):

1. `oil_price.csv`
2. `unemployment_rate.csv`
3. `consumer_confidence.csv`
4. `money_supply_m4.csv`
5. `gbp_usd.csv`
6. `avg_earnings.csv`

## CSV Format

Each CSV file must have exactly two columns:

### Column 1: `date`
- Date column (can be named `date` or `Date`)
- Format: Any pandas-readable datetime format (YYYY-MM-DD, DD/MM/YYYY, etc.)
- Frequency: Monthly (recommended)

### Column 2: `value`
- Value column (can be named `value` or `Value`, or will use the only numeric column)
- Format: Numeric values
- Missing values: Will be handled automatically

## Example CSV Structure

```csv
date,value
2020-01-01,45.2
2020-02-01,46.1
2020-03-01,47.5
...
```

Or:

```csv
Date,Value
2020-01-01,45.2
2020-02-01,46.1
2020-03-01,47.5
...
```

## Data Requirements

- **Frequency**: Monthly recommended (MS = Month Start)
- **Date Range**: Should overlap with CPI data for proper merging
- **Missing Values**: Will be handled, but more complete data = better results

## Data Sources (Suggestions)

- **Oil Price**: Brent Crude, WTI, or UK-specific oil prices
- **Unemployment Rate**: UK unemployment rate (%)
- **Consumer Confidence**: UK consumer confidence index
- **Money Supply M4**: UK M4 money supply (£ billions)
- **GBP/USD**: Exchange rate (GBP per USD or USD per GBP - consistent format)
- **Average Earnings**: UK average weekly/monthly earnings (£)

## Notes

- All series will be resampled to monthly frequency if needed
- Only dates present in ALL series are kept (inner join)
- The system will automatically detect column names and handle variations

