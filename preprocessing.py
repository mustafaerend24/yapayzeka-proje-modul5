import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

from config import RAW_DIR, SEASONAL_PERIOD, TEST_FRACTION, WINDOW_SIZE


def load_epias_series() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW_DIR / "*.csv")))
    if not files:
        raise FileNotFoundError(f"{RAW_DIR} icinde EPİAŞ CSV dosyasi bulunamadi!")
    dfs = []
    for fn in files:
        df = pd.read_csv(fn, sep=";", encoding="utf-8-sig", dtype=str)
        df.columns = ["Tarih", "Saat", "Tuketim"]
        df["Tuketim"] = (
            df["Tuketim"].str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False).astype(float)
        )
        dfs.append(df)
    full = pd.concat(dfs, ignore_index=True)
    full["dt"] = pd.to_datetime(
        full["Tarih"].str.strip() + " " + full["Saat"].str.strip(), format="%d.%m.%Y %H:%M"
    )
    full = full.sort_values("dt").drop_duplicates("dt").set_index("dt")
    full = full[["Tuketim"]].asfreq("h").interpolate(method="time")
    return full


def run_stationarity_and_stl(df: pd.DataFrame):
    y = df["Tuketim"]
    adf_raw = adfuller(y.dropna(), autolag="AIC")
    adf_diff1 = adfuller(y.diff().dropna(), autolag="AIC")
    adf_diff24 = adfuller(y.diff(SEASONAL_PERIOD).dropna(), autolag="AIC")

    res_df = pd.DataFrame([
        {"Seri": "Ham Seri (MWh)", "ADF_Stat": adf_raw[0], "p_value": adf_raw[1],
         "Duragan_mi": "Evet" if adf_raw[1] < 0.05 else "Hayir"},
        {"Seri": "1. Fark (d=1)", "ADF_Stat": adf_diff1[0], "p_value": adf_diff1[1],
         "Duragan_mi": "Evet" if adf_diff1[1] < 0.05 else "Hayir"},
        {"Seri": "Mevsimsel Fark (D=24)", "ADF_Stat": adf_diff24[0], "p_value": adf_diff24[1],
         "Duragan_mi": "Evet" if adf_diff24[1] < 0.05 else "Hayir"},
    ])
    stl = STL(y.iloc[-24 * 30:], period=SEASONAL_PERIOD, robust=True).fit()
    return res_df, stl


def make_supervised_windows(df: pd.DataFrame):
    """Kayan pencere (lag_1..lag_24) + dongusel saat/hafta ozellikleri."""
    d = df.copy()
    for lag in range(1, WINDOW_SIZE + 1):
        d[f"lag_{lag}"] = d["Tuketim"].shift(lag)
    hour = d.index.hour
    dow = d.index.dayofweek
    d["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    d["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    d["is_weekend"] = (dow >= 5).astype(float)
    d = d.dropna()

    n_train = int(len(d) * (1 - TEST_FRACTION))
    train_df, test_df = d.iloc[:n_train], d.iloc[n_train:]

    feature_cols = [c for c in d.columns if c != "Tuketim"]
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    # Data leakage onleme: sadece TRAIN setinde fit edilir
    X_train = scaler_X.fit_transform(train_df[feature_cols])
    X_test = scaler_X.transform(test_df[feature_cols])
    y_train = scaler_y.fit_transform(train_df[["Tuketim"]]).ravel()
    y_test = scaler_y.transform(test_df[["Tuketim"]]).ravel()

    return (X_train, X_test, y_train, y_test,
            train_df["Tuketim"].values, test_df["Tuketim"].values,
            test_df.index, feature_cols, scaler_X, scaler_y)
