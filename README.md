# DBD Dashboard — Jabodetabek (Big Data Project)

Project dashboard for exploratory analysis and simple risk prediction of Dengue Hemorrhagic Fever (DBD) in the Jabodetabek area (Indonesia). This repository contains a Streamlit app that visualizes historical case trends, compares urban vs rural risk, inspects weather-risk relationships, clusters profiles, and provides a small interactive risk prediction using a pre-trained XGBoost model.

## Contents

- `app.py`: Streamlit application — UI, visualizations, filters, and prediction UI.
- `requirements.txt`: Python dependencies required to run the app.
- `data/Indo_Dataset_DBD_BigData.csv`: Main dataset (monthly records by region).
- `data/model_xgboost.pkl`: Pre-trained XGBoost model used for interactive predictions.
- `data/scaler_xgboost.pkl`: Scaler used to transform inputs before prediction.
- `README.md`: This file.

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the Streamlit app:

```bash
streamlit run app.py
```

The app opens in your browser (default at `http://localhost:8501`) and provides a sidebar to filter regions and year range, plus tabs for the different visual analyses.

## What the app does

- Tab "Tren Tahunan": yearly totals of DBD cases and mean incidence rate (bar + line).
- Tab "Kota vs Kabupaten": boxplots and average incidence rate comparison by region type.
- Tab "Cuaca vs Risiko": scatter plots linking rainfall and temperature to incidence rate, with trendlines.
- Tab "Profil Cluster": K-Means clustering (k=3) on selected features and normalized cluster profiles.
- Tab "Prediksi Risiko": interactive fields to input weather/population features; model returns a risk class (Low / Medium / High).

## Dataset — columns

The dataset CSV `data/Indo_Dataset_DBD_BigData.csv` includes the following columns (sample):

- `region`, `region_type`, `province`, `year`, `month`, `date_month`
- `penderita_dbd`, `meninggal`, `population`, `population_scale`, `risk_multiplier`, `monthly_share`, `weather_multiplier`
- Meteorological and lag features: `T2M`, `T2M_MAX`, `T2M_MIN`, `RH2M`, `PRECTOTCORR`, `rainfall_lag_1`, `rainfall_lag_2`, `humidity_lag_1`, `temperature_lag_1`, `temperature_lag_2`
- Target/derived: `incidence_rate_per_100k`

Inspect the first rows in the CSV to confirm formats and ranges.

## Model artifacts

The `data` folder contains the trained model and scaler used by the app for prediction. If you want to retrain or replace them, update the filenames or the loading logic in `app.py`.

## Dependencies

Main packages (see `requirements.txt`): `streamlit`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `joblib`.

