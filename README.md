# Predictive Analysis of HHS Unaccompanied Children Care Load Forecasting

## Project Overview

This project focuses on forecasting the care load of unaccompanied children under the HHS care system using predictive analytics and time-series forecasting techniques.

The objective of the project is to analyze historical care demand patterns, evaluate forecasting performance, and predict future HHS care load for better planning and operational preparedness.

The project combines:

* Data Cleaning and Preprocessing
* Time Series Analysis
* Feature Engineering
* Machine Learning Models
* SARIMAX Forecasting
* Interactive Streamlit Dashboard

---

## Problem Statement

Organizations managing care systems often face uncertainty in predicting future care demand.

Without accurate forecasting, planning for staffing, resource allocation, and operational readiness becomes difficult.

Historical data provides past insights but does not help administrators proactively estimate future care load, surge periods, or operational pressure.

This project aims to solve this problem by building a predictive forecasting system capable of estimating future HHS care demand using historical trends and analytical models.

---

## Objectives

* Clean and preprocess historical care-load data
* Analyze trends and seasonality in HHS care demand
* Perform stationarity testing using the ADF test
* Create lag features and rolling statistics for prediction
* Compare forecasting models including Baseline, Random Forest, Gradient Boosting, and SARIMAX
* Evaluate forecasting accuracy using MAE, RMSE, and MAPE
* Forecast future HHS care load demand
* Build an interactive Streamlit dashboard for analytics and forecasting

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Plotly
* Scikit-learn
* Statsmodels
* Streamlit

---

## Dataset Features

The dataset includes:

* Date
* Children apprehended and placed in CBP custody
* Children in CBP custody
* Children transferred out of CBP custody
* Children in HHS Care
* Children discharged from HHS Care

Target Variable:

```text
Children in HHS Care (hhs_in_care)
```

---

## Methodology

### 1. Data Cleaning and Preprocessing

* Selected relevant variables
* Renamed columns
* Converted dates to datetime format
* Removed formatting inconsistencies
* Handled duplicate dates
* Interpolated missing daily observations

### 2. Time-Series Analysis

* Seasonal decomposition
* Stationarity testing using ADF
* Differencing

### 3. Feature Engineering

* Lag features (1, 7, 14 days)
* Rolling mean and standard deviation
* Net pressure indicator
* Calendar-based features

### 4. Model Development

Models implemented:

* Persistence Baseline
* Random Forest Regressor
* Gradient Boosting Regressor
* SARIMAX

### 5. Model Evaluation

Metrics used:

* MAE
* RMSE
* MAPE

---

## Streamlit Dashboard Features

The dashboard includes:

### Forecast Dashboard

* Forecast horizon selection
* Model selection
* Confidence interval visualization
* Historical vs forecast trend analysis

### Model Comparison Dashboard

* Performance comparison of forecasting models

### Discharge & Pressure Analysis

* Daily discharge trends
* Net pressure monitoring

---

## Project Structure

```text
├── main_project.py
├── HHS_dashboard.py
├── cleaned_uac_data.csv
├── requirements.txt
├── README.md
```

---

## Results

* Time-series forecasting successfully predicted short-term care demand.
* SARIMAX demonstrated superior forecasting performance.
* Feature engineering improved predictive capability.
* Dashboard visualization improved interpretability and monitoring.

---


## Author

**Sherolla Bhavana**
Master’s in Data Science


