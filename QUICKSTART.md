# Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Dashboard

**Option A: Using the shell script**
```bash
./run_dashboard.sh
```

**Option B: Using Streamlit directly**
```bash
streamlit run app.py
```

### Step 3: Open Your Browser

The dashboard will automatically open at `http://localhost:8501`

## 📊 Using the Dashboard

1. **View Historical Data**: The main chart shows UK inflation from 1989-2024
2. **Adjust Parameters**: Use the sidebar to customize:
   - Forecast periods (3-36 months/quarters/years ahead)
   - Forecast frequency (Annual/Quarterly/Monthly)
   - Model parameters (LSTM units, epochs, lookback)
3. **Generate Forecast**: Click "🚀 Generate Forecast" button
4. **View Results**: See the forecast visualization with confidence intervals
5. **Download**: Export forecast data as CSV

## 💡 Tips

- Start with default parameters for best results
- For monthly/quarterly forecasts, the model interpolates annual data
- Confidence intervals show forecast uncertainty (90% range)
- Model performance metrics help assess forecast quality

## 📁 File Structure

```
Neural Networks/
├── app.py                 # Main dashboard application
├── data_processor.py      # Data loading & preprocessing
├── forecast_model.py      # Neural network model
├── requirements.txt       # Python dependencies
├── README.md             # Full documentation
├── run_dashboard.sh      # Quick start script
└── mm23.csv             # UK inflation data (ONS)
```

## 🐛 Troubleshooting

**Issue**: "ModuleNotFoundError"
- **Solution**: Install dependencies: `pip install -r requirements.txt`

**Issue**: "File not found: mm23.csv"
- **Solution**: Ensure mm23.csv is in the same directory as app.py

**Issue**: Forecast takes too long
- **Solution**: Reduce training epochs or forecast periods in sidebar

**Issue**: "Insufficient data" error
- **Solution**: Reduce lookback period in sidebar settings

## 📞 Support

For issues or questions, refer to the full README.md file.

