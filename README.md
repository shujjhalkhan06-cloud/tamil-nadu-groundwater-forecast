# Groundwater forecasting in Tamil Nadu

This project uses quarterly CGWB measurements from 2021–2025 to forecast groundwater depth and flag stations for investigation. Increasing depth indicates a falling water table.

![Forecast dashboard](outputs/dashboard.png)

## Results

The [model comparison](outputs/model_comparison.csv) shows why the evaluation split matters. Gradient boosting achieved the lowest RMSE on unseen stations (3.032 m versus 3.567 m for persistence). On the chronological test, persistence had the lowest RMSE (4.461 m versus 4.643 m for gradient boosting).

Review the [risk metrics](outputs/risk_metrics.csv) and [station forecasts](outputs/station_forecast_and_risk.csv) before interpreting individual flags.

## Run locally

Place the original CGWB input file named `gwl_manual_quarterly_cgwb_tn_2021_2025.csv` beside `forecast.py`. It is excluded from this repository. From the project directory in a Python virtual environment, run

```sh
python -m pip install -r requirements.txt
python forecast.py
```

Running the script replaces the supplied results in `outputs/`.
