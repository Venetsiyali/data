"""
Hybrid CNN-LSTM Model for Streamflow Forecasting in the Amu Darya Basin
A Comparative Study with Baseline Models (LSTM, XGBoost, ARIMA)

Author: Rustamjon Nasridinov
Data: CA-discharge (Marti et al., 2023, DOI: 10.5281/zenodo.8147591)
      ERA5-Land (Copernicus CDS, DOI: 10.24381/cds.68d2bb30)
"""

import os
import zipfile
import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense
import shap

# ------------------------------------------------------------------
# 1. LOAD ERA5-LAND CLIMATE DATA
# ------------------------------------------------------------------
ERA5_ZIP = "era5_amu_1980_2016.nc"   # downloaded via CDS API (netcdf format)
if not os.path.exists("data_stream-moda.nc"):
    with zipfile.ZipFile(ERA5_ZIP, "r") as z:
        z.extractall(".")

ds = xr.open_dataset("data_stream-moda.nc", engine="h5netcdf")

STATIONS = {"17211": (37.2, 68.8), "17223": (37.8, 67.5)}

era5_frames = []
for code, (lat, lon) in STATIONS.items():
    t = ds["t2m"].sel(latitude=lat, longitude=lon, method="nearest") - 273.15
    p = ds["tp"].sel(latitude=lat, longitude=lon, method="nearest") * 1000 * 30
    era5_frames.append(pd.DataFrame({
        "date": pd.to_datetime(ds.valid_time.values),
        "CODE": code, "temp_c": t.values, "precip_mm": p.values
    }))
era5_df = pd.concat(era5_frames)
era5_df["date"] = era5_df["date"].dt.to_period("M").dt.to_timestamp()

# ------------------------------------------------------------------
# 2. LOAD CA-DISCHARGE DATA
# ------------------------------------------------------------------
ts = gpd.read_file("CA-discharge.gpkg", layer="discharge_time_series")
ts = ts[ts["CODE"].isin(STATIONS.keys())]
ts["date"] = pd.to_datetime(ts["date"]).dt.to_period("M").dt.to_timestamp()
ts = ts[ts["date"] >= "1980-01-01"]

merged = ts.merge(era5_df, on=["CODE", "date"])
monthly = merged.groupby(["CODE", "date"]).agg(
    q_m3s=("value", "mean"), temp_c=("temp_c", "first"), precip_mm=("precip_mm", "first")
).reset_index()

# ------------------------------------------------------------------
# 3. PREPROCESSING
# ------------------------------------------------------------------
scaler = MinMaxScaler()
monthly["q_scaled"] = scaler.fit_transform(monthly[["q_m3s"]])

def create_sequences(df, code, window=12):
    data = df[df["CODE"] == code][["temp_c", "precip_mm", "q_scaled"]].values
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window:i]); y.append(data[i, 2])
    return np.array(X), np.array(y)

X_list, y_list = zip(*(create_sequences(monthly, c) for c in STATIONS))
X, y = np.concatenate(X_list), np.concatenate(y_list)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

def nse(o, p):
    return 1 - np.sum((o - p) ** 2) / np.sum((o - np.mean(o)) ** 2)

# ------------------------------------------------------------------
# 4. MODELS
# ------------------------------------------------------------------
# 4.1 Hybrid CNN-LSTM
inp = Input(shape=(12, 3))
x = Conv1D(64, 3, activation="relu", padding="same")(inp)
x = LSTM(64)(x)
x = Dense(32, activation="relu")(x)
out = Dense(1)(x)
cnn_lstm = Model(inp, out)
cnn_lstm.compile(optimizer="adam", loss="mse")
cnn_lstm.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)

# 4.2 Standalone LSTM
lstm = Sequential([Input(shape=(12, 3)), LSTM(64), Dense(1)])
lstm.compile(optimizer="adam", loss="mse")
lstm.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)

# 4.3 XGBoost
X_tr, X_te = X_train.reshape(len(X_train), -1), X_test.reshape(len(X_test), -1)
xgb = XGBRegressor(n_estimators=100, random_state=42)
xgb.fit(X_tr, y_train)

# 4.4 ARIMA (rolling one-step-ahead)
y_arima, train_hist = [], list(y_train)
for i in range(len(y_test)):
    m = ARIMA(train_hist, order=(2, 1, 2)).fit()
    y_arima.append(m.forecast()[0])
    train_hist.append(y_test[i])

# ------------------------------------------------------------------
# 5. EVALUATION
# ------------------------------------------------------------------
preds = {
    "CNN-LSTM": cnn_lstm.predict(X_test, verbose=0).flatten(),
    "LSTM": lstm.predict(X_test, verbose=0).flatten(),
    "XGBoost": xgb.predict(X_te),
    "ARIMA": np.array(y_arima),
}

results = []
for name, p in preds.items():
    results.append({
        "Model": name,
        "R2": r2_score(y_test, p),
        "RMSE": np.sqrt(mean_squared_error(y_test, p)),
        "MAE": mean_absolute_error(y_test, p),
        "NSE": nse(y_test, p),
    })
metrics_df = pd.DataFrame(results)
metrics_df.to_csv("Table1_metrics.csv", index=False)
print(metrics_df)

# ------------------------------------------------------------------
# 6. SHAP EXPLAINABILITY (on CNN-LSTM)
# ------------------------------------------------------------------
explainer = shap.GradientExplainer(cnn_lstm, X_train)
shap_values = explainer.shap_values(X_test[:100])
shap.summary_plot(shap_values[0][:, :, 0], feature_names=["temp_c", "precip_mm", "q_scaled"])

# ------------------------------------------------------------------
# 7. EXPORT FOR MATLAB FIGURES
# ------------------------------------------------------------------
pd.DataFrame({
    "q_actual": scaler.inverse_transform(y_test.reshape(-1, 1)).flatten(),
    "q_cnn_lstm": scaler.inverse_transform(preds["CNN-LSTM"].reshape(-1, 1)).flatten(),
    "q_lstm": scaler.inverse_transform(preds["LSTM"].reshape(-1, 1)).flatten(),
    "q_xgb": scaler.inverse_transform(preds["XGBoost"].reshape(-1, 1)).flatten(),
}).to_csv("matlab_data.csv", index=False)

pd.DataFrame({**preds, "y_test": y_test}).to_csv("predictions.csv", index=False)

print("Pipeline complete. Outputs: Table1_metrics.csv, matlab_data.csv, predictions.csv")
