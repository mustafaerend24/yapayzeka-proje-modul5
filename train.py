import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import FIG_DIR, RANDOM_STATE, REPORT_DIR, SEASONAL_PERIOD, WINDOW_SIZE
from preprocessing import load_epias_series, make_supervised_windows, run_stationarity_and_stl

warnings.filterwarnings("ignore")
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_ts_metrics(y_true, y_pred, y_train_ref):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    smape = float(np.mean(200.0 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)))
    naive_scale = np.mean(np.abs(y_train_ref[SEASONAL_PERIOD:] - y_train_ref[:-SEASONAL_PERIOD]))
    mase = float(np.mean(np.abs(y_true - y_pred)) / (naive_scale + 1e-8))
    dir_true = np.sign(np.diff(y_true))
    dir_pred = np.sign(np.diff(y_pred))
    dir_acc = float(np.mean(dir_true == dir_pred) * 100.0)
    return {"MASE": mase, "sMAPE_%": smape, "RMSE": rmse, "Dir_Acc_%": dir_acc}


class SeqNet(nn.Module):
    def __init__(self, cell_type="LSTM", hidden=48):
        super().__init__()
        cls = nn.LSTM if cell_type == "LSTM" else nn.GRU
        self.rnn = cls(input_size=1, hidden_size=hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_dl_model(cell_type, X_tr, y_tr, X_te, scaler_y, epochs=12, batch_size=128):
    seq_tr = X_tr[:, :WINDOW_SIZE][:, ::-1].copy()[..., None]
    seq_te = X_te[:, :WINDOW_SIZE][:, ::-1].copy()[..., None]

    ds = torch.utils.data.TensorDataset(torch.tensor(seq_tr, dtype=torch.float32),
                                        torch.tensor(y_tr, dtype=torch.float32))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = SeqNet(cell_type=cell_type, hidden=48).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.tensor(seq_te, dtype=torch.float32).to(DEVICE)).cpu().numpy()
    return scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_epias_series()
    adf_df, stl = run_stationarity_and_stl(df)
    adf_df.to_csv(REPORT_DIR / "adf_results.csv", index=False)

    fig = stl.plot()
    fig.set_size_inches(10, 6)
    plt.suptitle("STL Mevsimsellik ve Trend Ayristirmasi (Son 30 Gun)", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "stl_decomposition.png", dpi=200, bbox_inches="tight")
    plt.close()

    (X_train, X_test, y_train, y_test,
     y_train_raw, y_test_raw, test_idx, feature_cols, scaler_X, scaler_y) = make_supervised_windows(df)

    tscv = TimeSeriesSplit(n_splits=5)
    cv_rmse_naive = []
    for tr_i, va_i in tscv.split(y_train_raw):
        va_series = y_train_raw[va_i]
        cv_rmse_naive.append(np.sqrt(mean_squared_error(va_series[24:], va_series[:-24])))
    print(f"5-Katli TimeSeriesSplit CV (Mevsimsel Naif t-24) Ort. RMSE: {np.mean(cv_rmse_naive):.2f} MWh")

    lag24_idx = feature_cols.index("lag_24")
    pred_naive = scaler_X.inverse_transform(X_test)[:, lag24_idx]

    sarima_fit = SARIMAX(y_train_raw[-24 * 60:], order=(1, 1, 1),
                         seasonal_order=(1, 0, 1, 24), enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)
    sarima_ext = sarima_fit.apply(y_test_raw)
    pred_sarima = sarima_ext.fittedvalues
    pred_sarima[0] = pred_naive[0]

    pred_lstm = train_dl_model("LSTM", X_train, y_train, X_test, scaler_y, epochs=12)
    pred_gru = train_dl_model("GRU", X_train, y_train, X_test, scaler_y, epochs=12)

    preds = {
        "Mevsimsel Naif (t-24)": pred_naive,
        "SARIMAX (1,1,1)(1,0,1,24)": pred_sarima,
        "PyTorch LSTM (24h Window)": pred_lstm,
        "PyTorch GRU (24h Window)": pred_gru,
    }

    rows = []
    for name, p in preds.items():
        rows.append({"Model": name, **compute_ts_metrics(y_test_raw, p, y_train_raw)})
    res_df = pd.DataFrame(rows)
    res_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print("\nTest Seti Performans Karsilastirmasi:\n", res_df.round(3).to_string(index=False))

    sl = slice(-24 * 14, None)
    plt.figure(figsize=(11, 4.2))
    plt.plot(test_idx[sl], y_test_raw[sl], label="Gercek Tuketim (MWh)", color="black", lw=1.4)
    plt.plot(test_idx[sl], pred_sarima[sl], label="SARIMAX", alpha=0.8)
    plt.plot(test_idx[sl], pred_lstm[sl], label="LSTM", alpha=0.85)
    plt.plot(test_idx[sl], pred_gru[sl], label="GRU", alpha=0.85)
    plt.title("EPİAŞ Saatlik Elektrik Tuketimi: Gercek vs Model Ongoruleri (Test Son 14 Gun)")
    plt.ylabel("Tuketim (MWh)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "forecast_comparison.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
