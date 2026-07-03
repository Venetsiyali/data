# Amu Darya Streamflow Forecasting

Hybrid CNN-LSTM model for monthly streamflow forecasting in the Amu Darya basin, benchmarked against LSTM, XGBoost, and ARIMA baselines.

## Data
- **Discharge:** CA-discharge dataset (Marti et al., 2023) — [10.5281/zenodo.8147591](https://doi.org/10.5281/zenodo.8147591)
- **Climate:** ERA5-Land reanalysis (Copernicus CDS) — [10.24381/cds.68d2bb30](https://doi.org/10.24381/cds.68d2bb30)

Stations: 17211, 17223 (1980–2016, monthly).

## Pipeline
`amu_darya_forecasting.py` — full pipeline: data loading → preprocessing → 4 models (CNN-LSTM, LSTM, XGBoost, ARIMA) → evaluation (R², RMSE, MAE, NSE) → SHAP explainability → export for MATLAB figures.

## Requirements
```
tensorflow, xgboost, statsmodels, scikit-learn, geopandas, xarray, shap, pandas, numpy
```

## Outputs
- `Table1_metrics.csv` — model comparison
- `matlab_data.csv`, `predictions.csv` — for figure generation

## Citation
If you use this code, please cite the associated manuscript (in preparation, *Hydrology*, MDPI).
