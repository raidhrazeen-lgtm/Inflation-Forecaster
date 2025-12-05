# UK Inflation Forecaster

An interactive neural network-based dashboard for forecasting UK inflation rates using historical CPIH (Consumer Prices Index including Housing) data from the Office for National Statistics (ONS).

## Features

- 📊 **Historical Data Visualization**: Interactive charts showing UK inflation trends from 1989 to present
- 🤖 **Neural Network Forecasting**: LSTM-based deep learning model for accurate inflation predictions
- 📈 **Multi-Frequency Forecasts**: Generate forecasts for annual, quarterly, or monthly periods
- 📉 **Confidence Intervals**: View forecast uncertainty with 90% confidence bands
- ⚙️ **Customizable Parameters**: Adjust model hyperparameters, lookback periods, and forecast horizons
- 💾 **Export Functionality**: Download forecasts as CSV files

## Installation

1. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Make sure your data file (`mm23.csv`) is in the same directory as the application files.

2. Run the Streamlit dashboard:

```bash
streamlit run app.py
```

3. The dashboard will open in your default web browser. You can:

   - View historical inflation data
   - Adjust forecast parameters in the sidebar
   - Generate forecasts for different time horizons (3, 6, 12, 18, 24, or 36 periods)
   - Choose forecast frequency (Annual, Quarterly, or Monthly)
   - Adjust neural network parameters (LSTM units, training epochs, lookback period)
   - View forecast visualizations with confidence intervals
   - Download forecast results as CSV

## Data

The application uses UK CPIH (Consumer Prices Index including Housing) annual rate data from the ONS. The data includes:

- **Time Period**: 1989-2024
- **Frequency**: Annual (interpolated to monthly/quarterly for forecasting)
- **Measure**: CPIH Annual Rate (% change year-on-year)

## Model Architecture

The forecasting model uses a **Long Short-Term Memory (LSTM)** neural network:

- **Architecture**: 3-layer LSTM with dropout regularization
- **Input**: Historical inflation rates (configurable lookback period)
- **Output**: Forecasted inflation rates with confidence intervals
- **Preprocessing**: Min-Max scaling for normalization

## Forecast Parameters

- **Forecast Periods**: Number of periods ahead to forecast (3-36)
- **Forecast Frequency**: Annual, Quarterly, or Monthly
- **Lookback Period**: Number of historical periods to use as features (3-20)
- **LSTM Units**: Number of neurons in each LSTM layer (10-100)
- **Training Epochs**: Number of training iterations (10-200)

## Files

- `app.py`: Main Streamlit dashboard application
- `data_processor.py`: Data loading and preprocessing module
- `forecast_model.py`: Neural network forecasting model
- `requirements.txt`: Python dependencies
- `mm23.csv`: UK inflation data file (ONS dataset)

## Technical Details

### Data Processing
- Loads CPIH annual rate data from CSV
- Handles missing values and data cleaning
- Converts annual data to monthly/quarterly via interpolation for forecasting

### Model Training
- Uses train-test split for model validation
- Calculates performance metrics (MAE, RMSE)
- Supports hyperparameter tuning through UI

### Forecasting
- Generates point forecasts using trained LSTM model
- Estimates uncertainty using bootstrap simulations
- Provides confidence intervals (10th and 90th percentiles)

## Notes

- The model uses annual data from 1989-2024. For monthly/quarterly forecasts, the data is interpolated to provide more granular predictions.
- Forecast accuracy depends on historical patterns and may not account for unexpected economic shocks.
- The confidence intervals represent model uncertainty but not external economic factors.

## License

This project is for educational and research purposes. Data sourced from the Office for National Statistics (ONS).

## Author

Created for forecasting and analyzing UK inflation trends using neural network methods.

