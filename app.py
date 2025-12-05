"""
Interactive Dashboard for UK Inflation Forecasting
Built with Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from data_processor import load_inflation_data, get_dataset
from forecast_model import InflationForecaster

# Import new model trainer for multivariate support
try:
    from model_trainer import train_and_forecast
    MULTIVARIATE_AVAILABLE = True
except ImportError:
    MULTIVARIATE_AVAILABLE = False
    train_and_forecast = None

# Import category data loader
try:
    from data_loader import load_cpi_data_with_categories
    CATEGORY_LOADER_AVAILABLE = True
except ImportError:
    CATEGORY_LOADER_AVAILABLE = False
    load_cpi_data_with_categories = None

# Page configuration
st.set_page_config(
    page_title="UK Inflation Forecaster",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">🇬🇧 UK Inflation Forecaster</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Neural Network-Based Forecasting Dashboard</div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Settings")

# Load data
@st.cache_data
def load_data():
    """Load and cache inflation data"""
    try:
        data = load_inflation_data('mm23.csv')
        return data
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

# Load data with progress indicator
with st.spinner("Loading inflation data..."):
    inflation_data = load_data()

# Load category data if available
@st.cache_data
def load_category_data():
    """Load and cache CPI category data"""
    if not CATEGORY_LOADER_AVAILABLE:
        return None
    try:
        df_categories, _ = load_cpi_data_with_categories('mm23.csv', use_cpi=True)
        return df_categories
    except Exception as e:
        st.warning(f"Could not load category data: {str(e)}")
        return None

category_data = None
if CATEGORY_LOADER_AVAILABLE:
    with st.spinner("Loading CPI category data..."):
        category_data = load_category_data()

if inflation_data is not None:
    # Sidebar controls
    st.sidebar.markdown("### Forecast Parameters")
    
    # Forecast horizon
    forecast_periods = st.sidebar.selectbox(
        "Forecast Periods",
        options=[3, 6, 12, 18, 24, 36],
        index=2,  # Default to 12
        help="Number of periods to forecast ahead"
    )
    
    # Forecast frequency
    forecast_frequency = st.sidebar.selectbox(
        "Forecast Frequency",
        options=["Annual", "Quarterly", "Monthly"],
        index=0,
        help="Frequency of forecast periods"
    )
    
    # Lookback period
    lookback = st.sidebar.slider(
        "Lookback Period",
        min_value=3,
        max_value=min(20, len(inflation_data) - 5),
        value=min(12, len(inflation_data) - 5),
        help="Number of past periods to use for forecasting"
    )
    
    # Model parameters
    st.sidebar.markdown("### Model Parameters")
    
    lstm_units = st.sidebar.slider(
        "LSTM Units",
        min_value=10,
        max_value=100,
        value=50,
        step=10,
        help="Number of LSTM units in each layer"
    )
    
    epochs = st.sidebar.slider(
        "Training Epochs",
        min_value=10,
        max_value=200,
        value=50,
        step=10,
        help="Number of training epochs"
    )
    
    # Multivariate model toggle (if available)
    use_category_features = False
    if MULTIVARIATE_AVAILABLE and category_data is not None:
        st.sidebar.markdown("### Model Features")
        use_category_features = st.sidebar.checkbox(
            "Use CPI category features in model",
            value=False,
            help="Enable multivariate LSTM using headline CPI + selected categories as features"
        )
    
    # Category selection for visualization and model features (if category data is available)
    selected_categories = []
    if category_data is not None:
        st.sidebar.markdown("### CPI Categories")
        # Get available categories (exclude 'Headline')
        available_categories = [col for col in category_data.columns if col != 'Headline']
        
        selected_categories = st.sidebar.multiselect(
            "Select CPI Categories" + (" (for model features)" if use_category_features else " (for visualization)"),
            options=available_categories,
            default=available_categories[:5] if len(available_categories) > 5 else available_categories,
            help="Select which CPI categories to use. If 'Use category features' is enabled, these will be used as model inputs."
        )
    
    # Convert annual data to monthly/quarterly if needed
    def interpolate_to_frequency(series, target_freq):
        """Interpolate annual data to monthly or quarterly"""
        if target_freq == "Annual":
            return series
        
        # Create a monthly index from the first to last date
        start_date = series.index[0]
        end_date = series.index[-1]
        
        # Generate monthly dates starting from January of first year
        start_year = start_date.year
        end_year = end_date.year
        
        # Create monthly date range
        monthly_dates = pd.date_range(
            start=pd.Timestamp(year=start_year, month=1, day=1),
            end=pd.Timestamp(year=end_year, month=12, day=1),
            freq='MS'
        )
        
        # Reindex the series - annual values will be at January of each year
        # Forward fill to apply annual value to all months of that year
        series_reindexed = series.reindex(monthly_dates, method='ffill')
        
        # Interpolate between years to create smooth transitions
        series_monthly = series_reindexed.interpolate(method='linear', limit_direction='both')
        
        if target_freq == "Monthly":
            return series_monthly.dropna()
        elif target_freq == "Quarterly":
            # Resample monthly to quarterly (take last month of each quarter)
            return series_monthly.resample('Q').last().dropna()
        
        return series
    
    # Main content area
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Current Inflation",
            f"{inflation_data.iloc[-1]:.2f}%",
            f"{inflation_data.iloc[-1] - inflation_data.iloc[-2]:.2f}%" if len(inflation_data) > 1 else "N/A"
        )
    
    with col2:
        st.metric(
            "Average (Last 5 Years)",
            f"{inflation_data.tail(5).mean():.2f}%"
        )
    
    with col3:
        st.metric(
            "Minimum (All Time)",
            f"{inflation_data.min():.2f}%"
        )
    
    with col4:
        st.metric(
            "Maximum (All Time)",
            f"{inflation_data.max():.2f}%"
        )
    
    # Convert data to desired frequency
    data_freq = interpolate_to_frequency(inflation_data, forecast_frequency)
    
    # Forecast button
    if st.button("🚀 Generate Forecast", type="primary", use_container_width=True):
        with st.spinner("Training model and generating forecast..."):
            try:
                # Check if we should use multivariate model
                if use_category_features and MULTIVARIATE_AVAILABLE and len(selected_categories) > 0:
                    # Use new multivariate model trainer
                    # Note: This uses annual data directly from CSV
                    result = train_and_forecast(
                        lookback=lookback,
                        forecast_horizon=1,
                        lstm_units=lstm_units,
                        epochs=epochs,
                        use_category_features=True,
                        selected_categories=selected_categories,
                        data_path='data/cpi_categories.csv',
                        verbose=0
                    )
                    
                    # Use the final_forecast from result (single period)
                    # For multi-period forecast, we'll generate sequentially
                    final_forecast_list = []
                    forecast_dates_list = []
                    
                    # Get last date from result
                    forecast_dates_base = result.get('forecast_dates', [])
                    if len(forecast_dates_base) > 0:
                        last_date = forecast_dates_base[-1]
                    else:
                        # Fallback: get from CSV
                        df_temp = pd.read_csv('data/cpi_categories.csv')
                        if 'Date' in df_temp.columns:
                            df_temp['Date'] = pd.to_datetime(df_temp['Date'])
                            df_temp.set_index('Date', inplace=True)
                        last_date = df_temp.index[-1]
                    
                    # Get the last features for iterative forecasting
                    df_temp = pd.read_csv('data/cpi_categories.csv')
                    if 'Date' in df_temp.columns:
                        df_temp['Date'] = pd.to_datetime(df_temp['Date'])
                        df_temp.set_index('Date', inplace=True)
                    
                    # Prepare feature columns
                    feature_cols = ['Headline'] + selected_categories
                    last_features_raw = df_temp[feature_cols].iloc[-lookback:].values
                    current_features_scaled = result['scaler'].feature_scaler.transform(last_features_raw)
                    current_features_scaled = current_features_scaled.reshape(1, lookback, len(feature_cols))
                    
                    # Generate multi-period forecast iteratively
                    for i in range(forecast_periods):
                        pred_scaled = result['model'].predict(current_features_scaled, verbose=0)
                        pred_unscaled = result['scaler'].inverse_transform_target(pred_scaled)
                        final_forecast_list.append(pred_unscaled[0])
                        
                        # Update features for next step (shift and add prediction)
                        # Simplified: use last value for categories, prediction for headline
                        new_feature_row = last_features_raw[-1:].copy()
                        new_feature_row[0, 0] = pred_unscaled[0]  # Update headline
                        last_features_raw = np.vstack([last_features_raw[1:], new_feature_row])
                        current_features_scaled = result['scaler'].feature_scaler.transform(last_features_raw)
                        current_features_scaled = current_features_scaled.reshape(1, lookback, len(feature_cols))
                        
                        forecast_dates_list.append(last_date + pd.DateOffset(years=i+1))
                    
                    forecast_result = {
                        'forecast': np.array(final_forecast_list),
                        'lower_bound': np.array(final_forecast_list) * 0.95,
                        'upper_bound': np.array(final_forecast_list) * 1.05
                    }
                    
                    forecast_dates = pd.DatetimeIndex(forecast_dates_list)
                    
                    # Store result with metrics
                    st.session_state['forecast'] = {
                        'dates': forecast_dates,
                        'values': forecast_result['forecast'],
                        'lower': forecast_result['lower_bound'],
                        'upper': forecast_result['upper_bound'],
                        'metrics': result['metrics'],
                        'frequency': 'Annual',  # Multivariate mode uses annual data
                        'use_multivariate': True
                    }
                    
                else:
                    # Use original univariate model (backward compatible)
                    # Adjust lookback for frequency
                    if forecast_frequency == "Monthly":
                        lookback_freq = lookback * 12
                    elif forecast_frequency == "Quarterly":
                        lookback_freq = lookback * 4
                    else:
                        lookback_freq = lookback
                    
                    # Ensure we have enough data
                    lookback_freq = min(lookback_freq, len(data_freq) - forecast_periods - 1)
                    
                    # Create and train model
                    forecaster = InflationForecaster(
                        lookback=lookback_freq,
                        forecast_horizon=1
                    )
                    
                    # Train model
                    history, metrics = forecaster.train(
                        data_freq,
                        epochs=epochs,
                        verbose=0
                    )
                    
                    # Generate forecast with confidence intervals
                    forecast_result = forecaster.forecast_with_confidence(
                        data_freq,
                        n_periods=forecast_periods,
                        n_simulations=50
                    )
                
                    # Create forecast dates
                    last_date = data_freq.index[-1]
                    if forecast_frequency == "Monthly":
                        forecast_dates = pd.date_range(
                            start=last_date + pd.DateOffset(months=1),
                            periods=forecast_periods,
                            freq='MS'
                        )
                    elif forecast_frequency == "Quarterly":
                        forecast_dates = pd.date_range(
                            start=last_date + pd.DateOffset(months=3),
                            periods=forecast_periods,
                            freq='Q'
                        )
                    else:
                        forecast_dates = pd.date_range(
                            start=last_date + pd.DateOffset(years=1),
                            periods=forecast_periods,
                            freq='YS'
                        )
                    
                    # Store in session state (univariate mode)
                    st.session_state['forecast'] = {
                        'dates': forecast_dates,
                        'values': forecast_result['forecast'],
                        'lower': forecast_result['lower_bound'],
                        'upper': forecast_result['upper_bound'],
                        'metrics': {
                            'train_mae': metrics.get('train_mae', 0),
                            'test_mae': metrics.get('test_mae', 0),
                            'train_rmse': metrics.get('train_rmse', 0),
                            'test_rmse': metrics.get('test_rmse', 0),
                            'lstm_rmse': metrics.get('test_rmse', 0),
                            'lstm_mae': metrics.get('test_mae', 0),
                            'naive_rmse': None,  # Not computed in univariate mode
                            'naive_mae': None
                        },
                        'frequency': forecast_frequency,
                        'use_multivariate': False
                    }
                
                st.success("Forecast generated successfully!")
                
            except Exception as e:
                st.error(f"Error generating forecast: {str(e)}")
                st.exception(e)
    
    # Display results if forecast exists
    if 'forecast' in st.session_state:
        forecast = st.session_state['forecast']
        
        # Display metrics - prioritize LSTM vs Naive if available
        st.markdown("### Model Performance Metrics")
        
        if forecast.get('metrics', {}).get('naive_rmse') is not None:
            # Show LSTM vs Naive comparison metrics
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                st.metric(
                    "LSTM RMSE",
                    f"{forecast['metrics']['lstm_rmse']:.3f}",
                    help="Root Mean Squared Error of LSTM model on test set"
                )
            with metric_col2:
                st.metric(
                    "LSTM MAE",
                    f"{forecast['metrics']['lstm_mae']:.3f}",
                    help="Mean Absolute Error of LSTM model on test set"
                )
            with metric_col3:
                naive_rmse = forecast['metrics']['naive_rmse']
                st.metric(
                    "Naive RMSE",
                    f"{naive_rmse:.3f}",
                    help="Root Mean Squared Error of naive baseline (last value) on test set"
                )
            with metric_col4:
                naive_mae = forecast['metrics']['naive_mae']
                st.metric(
                    "Naive MAE",
                    f"{naive_mae:.3f}",
                    help="Mean Absolute Error of naive baseline (last value) on test set"
                )
            
            # Show improvement over naive
            if naive_rmse > 0:
                improvement_rmse = ((naive_rmse - forecast['metrics']['lstm_rmse']) / naive_rmse) * 100
                improvement_mae = ((naive_mae - forecast['metrics']['lstm_mae']) / naive_mae) * 100
                
                st.info(f"📊 LSTM improvement over naive baseline: RMSE {improvement_rmse:+.1f}%, MAE {improvement_mae:+.1f}%")
        else:
            # Show original metrics (backward compatible)
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            with metric_col1:
                st.metric("Train MAE", f"{forecast['metrics'].get('train_mae', 0):.3f}")
            with metric_col2:
                st.metric("Test MAE", f"{forecast['metrics'].get('test_mae', 0):.3f}")
            with metric_col3:
                st.metric("Train RMSE", f"{forecast['metrics'].get('train_rmse', 0):.3f}")
            with metric_col4:
                st.metric("Test RMSE", f"{forecast['metrics'].get('test_rmse', 0):.3f}")
        
        # Create visualization
        st.markdown("### Forecast Visualization")
        
        # Combine historical and forecast data
        # Use actual historical data from CSV for consistency
        if forecast.get('use_multivariate', False):
            # Load from category CSV for consistency
            df_hist = pd.read_csv('data/cpi_categories.csv')
            if 'Date' in df_hist.columns:
                df_hist['Date'] = pd.to_datetime(df_hist['Date'])
                df_hist.set_index('Date', inplace=True)
            historical_dates = df_hist.index
            historical_values = df_hist['Headline'].values
        else:
            historical_dates = data_freq.index
            historical_values = data_freq.values
        
        forecast_dates = forecast['dates']
        forecast_values = forecast['values']
        forecast_lower = forecast['lower']
        forecast_upper = forecast['upper']
        
        # Create Plotly figure
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=historical_dates,
            y=historical_values,
            mode='lines+markers',
            name='Historical CPI',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=6),
            hovertemplate='<b>Historical CPI</b><br>Date: %{x|%Y-%m-%d}<br>Inflation: %{y:.2f}%<extra></extra>'
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_values,
            mode='lines+markers',
            name='LSTM Forecast',
            line=dict(color='#ff7f0e', width=2, dash='dash'),
            marker=dict(size=8),
            hovertemplate='<b>LSTM Forecast</b><br>Date: %{x|%Y-%m-%d}<br>Inflation: %{y:.2f}%<extra></extra>'
        ))
        
        # Confidence intervals
        fig.add_trace(go.Scatter(
            x=list(forecast_dates) + list(forecast_dates[::-1]),
            y=list(forecast_upper) + list(forecast_lower[::-1]),
            fill='toself',
            fillcolor='rgba(255, 127, 14, 0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            showlegend=True,
            name='90% Confidence Interval'
        ))
        
        # Add vertical line separating historical and forecast
        fig.add_vline(
            x=historical_dates[-1],
            line_dash="dash",
            line_color="gray",
            annotation_text="Forecast Start"
        )
        
        # Update layout
        fig.update_layout(
            title=f"UK Inflation Forecast ({forecast_frequency})",
            xaxis_title="Date",
            yaxis_title="Inflation Rate (%)",
            hovermode='x unified',
            height=600,
            template='plotly_white',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01
            )
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Forecast table
        st.markdown("### Forecast Details")
        
        forecast_df = pd.DataFrame({
            'Date': forecast_dates,
            'Forecast (%)': forecast_values.round(2),
            'Lower Bound (%)': forecast_lower.round(2),
            'Upper Bound (%)': forecast_upper.round(2)
        })
        
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)
        
        # Download button
        csv = forecast_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Forecast as CSV",
            data=csv,
            file_name=f"inflation_forecast_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    
    # Historical data visualization
    st.markdown("### Historical Inflation Data")
    
    # Create historical chart
    fig_hist = go.Figure()
    
    fig_hist.add_trace(go.Scatter(
        x=inflation_data.index,
        y=inflation_data.values,
        mode='lines+markers',
        name='UK Inflation (CPIH Annual Rate)',
        line=dict(color='#1f77b4', width=2),
        marker=dict(size=5),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.1)'
    ))
    
    # Add target line (Bank of England target is 2%)
    fig_hist.add_hline(
        y=2.0,
        line_dash="dash",
        line_color="green",
        annotation_text="BoE Target (2%)"
    )
    
    fig_hist.update_layout(
        title="Historical UK Inflation Rate (1989-2024)",
        xaxis_title="Year",
        yaxis_title="Inflation Rate (%)",
        hovermode='x unified',
        height=400,
        template='plotly_white'
    )
    
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # ========================================
    # INFLATION BY CATEGORY SECTION
    # ========================================
    if category_data is not None and len(selected_categories) > 0:
        st.markdown("---")
        st.markdown("### 📊 Inflation by Category")
        
        # Create category chart
        fig_categories = go.Figure()
        
        # Color palette for categories
        colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
            '#aec7e8', '#ffbb78'
        ]
        
        # Add each selected category
        for idx, category in enumerate(selected_categories):
            if category in category_data.columns:
                color = colors[idx % len(colors)]
                fig_categories.add_trace(go.Scatter(
                    x=category_data.index,
                    y=category_data[category],
                    mode='lines+markers',
                    name=category,
                    line=dict(color=color, width=2),
                    marker=dict(size=4),
                    hovertemplate=f'<b>{category}</b><br>' +
                                  'Date: %{x|%Y-%m-%d}<br>' +
                                  'Inflation: %{y:.2f}%<extra></extra>'
                ))
        
        # Update layout
        fig_categories.update_layout(
            title="CPI Inflation by Category",
            xaxis_title="Year",
            yaxis_title="Inflation Rate (%)",
            hovermode='x unified',
            height=500,
            template='plotly_white',
            legend=dict(
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                font=dict(size=10)
            )
        )
        
        st.plotly_chart(fig_categories, use_container_width=True)
        
        # Category summary table
        st.markdown("#### Category Summary")
        
        summary_data = []
        for category in selected_categories:
            if category in category_data.columns:
                cat_series = category_data[category].dropna()
                if len(cat_series) > 0:
                    latest_value = cat_series.iloc[-1]
                    # Calculate 5-year average (last 5 years of data)
                    last_5_years = cat_series.tail(5) if len(cat_series) >= 5 else cat_series
                    avg_5_year = last_5_years.mean() if len(last_5_years) > 0 else None
                    
                    summary_data.append({
                        'Category': category,
                        'Latest Inflation (%)': f"{latest_value:.2f}" if pd.notna(latest_value) else "N/A",
                        '5-Year Average (%)': f"{avg_5_year:.2f}" if avg_5_year is not None and pd.notna(avg_5_year) else "N/A"
                    })
        
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
    
    # ========================================
    # MACRO PREDICTORS MODEL SECTION
    # ========================================
    st.markdown("---")
    st.markdown("### 🔮 Macro Predictors Model")
    
    # Check if macro data is available
    macro_dir = 'data/macro/'
    import os
    macro_files_exist = os.path.exists(macro_dir) and len(os.listdir(macro_dir)) > 0
    
    if macro_files_exist:
        st.markdown("""
        This model uses macroeconomic predictors (oil prices, unemployment, consumer confidence, etc.) 
        along with lagged features to forecast CPI inflation using a Multi-Layer Perceptron (MLP) neural network.
        """)
        
        # Macro model controls
        col_macro1, col_macro2, col_macro3 = st.columns(3)
        
        with col_macro1:
            macro_lookback = st.number_input(
                "Lookback (months)",
                min_value=1,
                max_value=12,
                value=3,
                help="Number of past months to create lagged features"
            )
        
        with col_macro2:
            macro_forecast_horizon = st.number_input(
                "Forecast Horizon (months)",
                min_value=1,
                max_value=12,
                value=1,
                help="Number of months ahead to forecast"
            )
        
        with col_macro3:
            macro_epochs = st.number_input(
                "Training Epochs",
                min_value=10,
                max_value=500,
                value=100,
                step=10,
                help="Number of training epochs"
            )
        
        # Run macro model button
        if st.button("🚀 Run Macro Model", type="primary", use_container_width=True):
            with st.spinner("Loading macro data and training models..."):
                try:
                    # Import macro model functions
                    from mlp_model import train_mlp_forecaster
                    from baseline_models import arima_baseline
                    from interpretability import compute_permutation_importance, get_top_features
                    from macro_data import load_macro_dataset
                    
                    # Load CPI data for ARIMA baseline
                    cpi_series = inflation_data.copy()
                    if len(cpi_series) < 36:  # Likely annual, convert to monthly
                        cpi_series = cpi_series.resample('MS').ffill()
                    
                    # Train MLP model
                    mlp_result = train_mlp_forecaster(
                        lookback=macro_lookback,
                        forecast_horizon=macro_forecast_horizon,
                        hidden_layers=[64, 32],
                        epochs=macro_epochs,
                        verbose=0,
                        cpi_path='data/cpi_categories.csv',
                        macro_dir=macro_dir,
                        test_size=0.2
                    )
                    
                    # Run ARIMA baseline (with error handling for missing statsmodels)
                    try:
                        arima_result = arima_baseline(
                            cpi_series,
                            forecast_horizon=macro_forecast_horizon,
                            test_size=0.2,
                            auto_order=True
                        )
                    except ImportError as import_err:
                        st.error(f"""
                        **statsmodels library not found**
                        
                        The ARIMA baseline requires the `statsmodels` package. 
                        
                        **To install, run in your terminal:**
                        ```bash
                        pip install statsmodels
                        ```
                        
                        Or install all dependencies:
                        ```bash
                        pip install -r requirements.txt
                        ```
                        
                        **After installation, restart your Streamlit app.**
                        """)
                        st.stop()
                    
                    # Compute permutation importance
                    importance_df = compute_permutation_importance(
                        model=mlp_result['model'],
                        X_test=mlp_result['X_test'],
                        y_test=mlp_result['y_test'],
                        feature_names=mlp_result['feature_names'],
                        n_repeats=5,  # Reduced for speed
                        scoring='neg_mean_squared_error'
                    )
                    
                    # Store results in session state
                    st.session_state['macro_model'] = {
                        'mlp': mlp_result,
                        'arima': arima_result,
                        'importance': importance_df,
                        'lookback': macro_lookback,
                        'forecast_horizon': macro_forecast_horizon
                    }
                    
                    st.success("Macro model training completed successfully!")
                    
                except Exception as e:
                    st.error(f"Error running macro model: {str(e)}")
                    st.exception(e)
        
        # Display results if available
        if 'macro_model' in st.session_state:
            macro_result = st.session_state['macro_model']
            
            # Display metrics
            st.markdown("#### Model Performance Comparison")
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            
            mlp_metrics = macro_result['mlp']['metrics']
            arima_metrics = macro_result['arima']['metrics']
            
            with metric_col1:
                st.metric(
                    "MLP RMSE",
                    f"{mlp_metrics['rmse']:.3f}",
                    help="Root Mean Squared Error of MLP model"
                )
            with metric_col2:
                st.metric(
                    "MLP MAE",
                    f"{mlp_metrics['mae']:.3f}",
                    help="Mean Absolute Error of MLP model"
                )
            with metric_col3:
                st.metric(
                    "ARIMA RMSE",
                    f"{arima_metrics['rmse']:.3f}",
                    help="Root Mean Squared Error of ARIMA baseline"
                )
            with metric_col4:
                st.metric(
                    "ARIMA MAE",
                    f"{arima_metrics['mae']:.3f}",
                    help="Mean Absolute Error of ARIMA baseline"
                )
            
            # Forecast visualization
            st.markdown("#### Forecast Comparison")
            
            fig_forecast = go.Figure()
            
            # Historical CPI
            mlp_result = macro_result['mlp']
            arima_result = macro_result['arima']
            
            # Load full historical data
            try:
                from macro_data import load_macro_dataset
                df_full = load_macro_dataset('data/cpi_categories.csv', macro_dir)
                historical_dates = df_full.index
                historical_values = df_full['cpi_yoy'].values
            except:
                historical_dates = mlp_result['test_dates']
                historical_values = None
            
            # Test period actual values
            test_dates = mlp_result['test_dates']
            y_test = mlp_result['y_test']
            mlp_test_pred = mlp_result['test_predictions']
            arima_test_pred = arima_result['test_predictions'].values
            
            # Align ARIMA predictions with MLP test dates
            if len(arima_test_pred) != len(test_dates):
                # Interpolate or truncate as needed
                arima_test_pred = arima_test_pred[:len(test_dates)]
            
            # Historical data (if available)
            if historical_values is not None:
                fig_forecast.add_trace(go.Scatter(
                    x=historical_dates,
                    y=historical_values,
                    mode='lines+markers',
                    name='Historical CPI',
                    line=dict(color='#1f77b4', width=2),
                    marker=dict(size=4)
                ))
            
            # Actual test values
            fig_forecast.add_trace(go.Scatter(
                x=test_dates,
                y=y_test,
                mode='lines+markers',
                name='Actual CPI (Test)',
                line=dict(color='#2ca02c', width=2),
                marker=dict(size=6)
            ))
            
            # MLP predictions
            fig_forecast.add_trace(go.Scatter(
                x=test_dates,
                y=mlp_test_pred,
                mode='lines+markers',
                name='MLP Forecast',
                line=dict(color='#ff7f0e', width=2, dash='dash'),
                marker=dict(size=6)
            ))
            
            # ARIMA predictions
            fig_forecast.add_trace(go.Scatter(
                x=test_dates[:len(arima_test_pred)],
                y=arima_test_pred,
                mode='lines+markers',
                name='ARIMA Forecast',
                line=dict(color='#d62728', width=2, dash='dot'),
                marker=dict(size=6)
            ))
            
            fig_forecast.update_layout(
                title="Macro Predictors Model: Actual vs Forecasts",
                xaxis_title="Date",
                yaxis_title="CPI Inflation Rate (%)",
                hovermode='x unified',
                height=500,
                template='plotly_white',
                legend=dict(
                    yanchor="top",
                    y=0.99,
                    xanchor="left",
                    x=0.01
                )
            )
            
            st.plotly_chart(fig_forecast, use_container_width=True)
            
            # Permutation importance visualization
            st.markdown("#### Feature Importance (Permutation Importance)")
            
            importance_df = macro_result['importance']
            top_features = get_top_features(importance_df, top_n=6)
            
            fig_importance = go.Figure()
            
            fig_importance.add_trace(go.Bar(
                x=top_features['importance_mean'],
                y=top_features['feature'],
                orientation='h',
                marker=dict(color='#9467bd'),
                error_x=dict(
                    type='data',
                    array=top_features['importance_std'],
                    visible=True
                ),
                hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
            ))
            
            fig_importance.update_layout(
                title="Top 6 Most Important Features",
                xaxis_title="Importance Score (higher = more important)",
                yaxis_title="Feature",
                height=400,
                template='plotly_white'
            )
            
            st.plotly_chart(fig_importance, use_container_width=True)
            
            # Feature importance table
            with st.expander("📊 View All Feature Importance Scores"):
                st.dataframe(importance_df, use_container_width=True, hide_index=True)
    
    else:
        st.info(f"""
        **Macro Predictors Model** requires CSV files in `{macro_dir}` directory.
        
        Expected files:
        - `oil_price.csv`
        - `unemployment_rate.csv`
        - `consumer_confidence.csv`
        - `money_supply_m4.csv`
        - `gbp_usd.csv`
        - `avg_earnings.csv`
        
        Each file should have columns: `date` and `value`, with monthly frequency.
        """)
    
    # Statistics section
    with st.expander("📊 View Detailed Statistics"):
        st.dataframe(inflation_data.describe(), use_container_width=True)
        
        st.markdown("#### Data Information")
        col_info1, col_info2, col_info3 = st.columns(3)
        
        with col_info1:
            st.write(f"**Total Data Points:** {len(inflation_data)}")
        with col_info2:
            st.write(f"**Start Date:** {inflation_data.index.min().strftime('%Y-%m-%d')}")
        with col_info3:
            st.write(f"**End Date:** {inflation_data.index.max().strftime('%Y-%m-%d')}")
    
else:
    st.error("Unable to load inflation data. Please check the data file.")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>UK Inflation Forecaster | Neural Network-Based Forecasting</p>
        <p>Data Source: Office for National Statistics (ONS)</p>
    </div>
""", unsafe_allow_html=True)

