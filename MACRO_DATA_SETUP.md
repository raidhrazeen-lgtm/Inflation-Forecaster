# Macro Data Setup - Quick Guide

## ✅ Sample Files Created

I've created **template CSV files** with sample data in `data/macro/`:

- ✅ `oil_price.csv`
- ✅ `unemployment_rate.csv`
- ✅ `consumer_confidence.csv`
- ✅ `money_supply_m4.csv`
- ✅ `gbp_usd.csv`
- ✅ `avg_earnings.csv`

## ⚠️ Important: Replace with Real Data

The current files contain **placeholder/sample data** (only 12 months from 2020). You need to replace them with your actual macro economic data.

## Next Steps

### Option 1: Replace Sample Files (Recommended)

1. **Get your macro data** from sources like:
   - Office for National Statistics (ONS) - UK data
   - Bank of England statistics
   - FRED Economic Data
   - World Bank

2. **Format each file** with this structure:
   ```csv
   date,value
   2020-01-01,45.2
   2020-02-01,46.1
   2020-03-01,47.5
   ...
   ```

3. **Replace the sample files** in `data/macro/` with your real data

### Option 2: Test with Sample Data First

The sample files will let you test the system, but:
- Dates must overlap with your CPI data
- Sample data is minimal (only 2020)
- For real forecasting, use actual macro data

## File Format Requirements

Each CSV file must have:

1. **Header row**: `date,value` (or `Date,Value`)
2. **Date column**: YYYY-MM-DD format, monthly frequency
3. **Value column**: Numeric values

**Example:**
```csv
date,value
2015-01-01,45.2
2015-02-01,46.1
2015-03-01,47.5
```

## Date Alignment

**Critical**: Your macro data dates should **overlap** with your CPI data dates. The system will:
- Merge all series on common dates (inner join)
- Only use dates present in ALL series
- Resample to monthly frequency automatically

## What Each File Should Contain

1. **oil_price.csv**: Oil prices (Brent Crude, WTI, or UK-specific)
2. **unemployment_rate.csv**: UK unemployment rate (%)
3. **consumer_confidence.csv**: UK consumer confidence index
4. **money_supply_m4.csv**: UK M4 money supply (£ billions)
5. **gbp_usd.csv**: GBP/USD exchange rate
6. **avg_earnings.csv**: UK average weekly/monthly earnings (£)

## Testing

After adding your data:

1. **Restart Streamlit** (if running)
2. **Click "Run Macro Model"**
3. **Check the console output** - it will show which files loaded successfully

## Troubleshooting

### Error: "No macro predictors found"
- Check that CSV files exist in `data/macro/`
- Verify files have `date` and `value` columns
- Ensure dates overlap with CPI data

### Error: "No dates in common"
- Your macro data dates don't overlap with CPI data
- Adjust date ranges to match

### Some files missing?
- System will skip missing files with a warning
- At least one macro predictor must be available

## See Also

- `data/macro/README.md` - Detailed format requirements
- `data/macro/CREATE_YOUR_DATA.md` - Data sources and examples

---

**Status**: Sample files created ✅  
**Action Required**: Replace sample data with your real macro economic data

