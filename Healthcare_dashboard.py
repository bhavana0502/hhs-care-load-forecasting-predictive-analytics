import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta

from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(page_title="HHS Care Load Dashboard", layout="wide")
st.title("🧒 HHS Unaccompanied Children Care Load Dashboard")
st.markdown("**Predictive Analytics Dashboard**")

# ====================== LOAD DATA ======================
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_uac_data.csv")
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    return df

df = load_data()

# ====================== SIDEBAR ======================
st.sidebar.header("Forecast Controls")

horizon = st.sidebar.slider("Forecast Horizon (Days)", 7, 60, 14)
model_choice = st.sidebar.selectbox(
    "Select Model", 
    ["SARIMAX", "Persistence Baseline"]
)
show_ci = st.sidebar.checkbox("Show Confidence Interval", value=True)

# ====================== TABS ======================
tab1, tab2, tab3 = st.tabs(["📈 Care Load Forecast", 
                           "📊 Model Comparison", 
                           "📉 Discharge & Pressure Analysis"])

# ====================== TAB 1: FORECAST ======================
with tab1:
    st.subheader(f"{model_choice} — {horizon}-Day Forecast")
    
    last_date = df.index[-1]
    forecast_dates = pd.date_range(start=last_date + timedelta(days=1), periods=horizon)
    
    if model_choice == "SARIMAX":
        with st.spinner("Training SARIMAX model..."):
            model = SARIMAX(df['hhs_in_care'], 
                           order=(1,1,1), 
                           seasonal_order=(1,1,1,7),
                           enforce_stationarity=False,
                           enforce_invertibility=False)
            results = model.fit(disp=False)
            
            forecast = results.get_forecast(steps=horizon)
            forecast_mean = forecast.predicted_mean
            conf_int = forecast.conf_int()
            
            model_name = "SARIMAX"
            
    else:  # Persistence Baseline
        with st.spinner("Generating Baseline Forecast..."):
            last_value = df['hhs_in_care'].iloc[-1]
            forecast_mean = pd.Series([last_value] * horizon, index=forecast_dates)
            conf_int = None
            model_name = "Persistence Baseline"
    
    # ====================== PLOT ======================
    fig = go.Figure()
    
    # Historical Data
    fig.add_trace(go.Scatter(
        x=df.index[-180:], 
        y=df['hhs_in_care'][-180:],
        name="Historical",
        line=dict(color="blue", width=2)
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_dates, 
        y=forecast_mean,
        name="Forecast",
        line=dict(color="green", width=3, dash='dash' if model_choice == "Persistence Baseline" else None)
    ))
    
    # Confidence Interval (only for SARIMAX)
    if model_choice == "SARIMAX" and show_ci and conf_int is not None:
        fig.add_trace(go.Scatter(
            x=forecast_dates, y=conf_int.iloc[:, 0],
            mode='lines', line=dict(color='rgba(0,255,0,0)'), showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=forecast_dates, y=conf_int.iloc[:, 1],
            mode='lines', fill='tonexty', 
            fillcolor='rgba(0,255,0,0.2)',
            line=dict(color='rgba(0,255,0,0)'),
            name='95% Confidence Interval'
        ))
    
    fig.update_layout(
        height=650,
        title=f"HHS Care Load Forecast - {model_name}",
        xaxis_title="Date",
        yaxis_title="Children in HHS Care",
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Current Load", f"{int(df['hhs_in_care'].iloc[-1]):,}")
    with col2:
        st.metric(f"Day {horizon} Forecast", f"{int(forecast_mean.iloc[-1]):,}")
    with col3:
        change = forecast_mean.iloc[-1] - df['hhs_in_care'].iloc[-1]
        st.metric("Net Change", f"{change:+.0f}", 
                 delta="Rising" if change > 0 else "Stable/Declining")

# ====================== TAB 2: MODEL COMPARISON ======================
with tab2:
    st.subheader("Model Performance Comparison")
    comparison = pd.DataFrame({
        "Model": ["SARIMAX", "Random Forest", "Gradient Boosting", "Persistence Baseline"],
        "MAE": [6.006, 38.7, 51.5, 6.65],
        "RMSE": [7.65, 60.4, 74.17, 8.25],
        "MAPE (%)": [0.26, 1.83, 2.44, 0.29]
    })
    st.dataframe(comparison, use_container_width=True, hide_index=True)

# ====================== TAB 3: DISCHARGE & PRESSURE ======================
with tab3:
    st.subheader("Discharge Demand & Net Pressure")
    df['net_pressure'] = df.get('cbp_transferred', 0) - df.get('hhs_discharged', 0)
    
    col1, col2 = st.columns(2)
    with col1:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df.index[-120:], y=df['hhs_discharged'][-120:],
                                mode='lines', name='Discharges', line=dict(color='orange')))
        fig2.update_layout(title="Daily Discharges", height=400)
        st.plotly_chart(fig2, use_container_width=True)
    
    with col2:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=df.index[-120:], y=df['net_pressure'][-120:],
                                mode='lines', name='Net Pressure'))
        fig3.update_layout(title="Net Pressure (Inflow - Outflow)", height=400)
        st.plotly_chart(fig3, use_container_width=True)

st.caption("Healthcare Predictive Analysis Project | Streamlit Dashboard")