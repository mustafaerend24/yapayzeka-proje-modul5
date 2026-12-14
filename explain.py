import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from config import FIG_DIR, RANDOM_STATE, REPORT_DIR
from preprocessing import load_epias_series, make_supervised_windows


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_epias_series()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    plot_acf(df["Tuketim"], lags=48, ax=ax[0], title="Otokorelasyon (ACF - 48 Saat)")
    plot_pacf(df["Tuketim"], lags=48, ax=ax[1], title="Kismi Otokorelasyon (PACF - 48 Saat)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "lag_correlations.png", dpi=200)
    plt.close()

    (X_train, X_test, y_train, y_test,
     _, y_test_raw, _, feature_cols, _, scaler_y) = make_supervised_windows(df)

    y_tr_mwh = scaler_y.inverse_transform(y_train.reshape(-1, 1)).ravel()
    surrogate = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=RANDOM_STATE)
    surrogate.fit(X_train, y_tr_mwh)

    X_te_df = pd.DataFrame(X_test[:600], columns=feature_cols)
    explainer = shap.TreeExplainer(surrogate)
    sv = explainer(X_te_df)

    plt.figure()
    shap.plots.beeswarm(sv, max_display=14, show=False)
    plt.title("SHAP Summary Plot: Gecikme (Lag) ve Saat Ozellikleri Katkisi")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=200)
    plt.close()

    ma = pd.Series(abs(sv.values).mean(0), index=feature_cols).sort_values(ascending=False)
    ma.to_csv(REPORT_DIR / "shap_mean_abs.csv", header=["mean_abs_shap"])
    print("En Etkili 8 Gecikme / Zaman Ozelligi (Ortalama |SHAP| MWh):\n", ma.head(8).round(2).to_string())


if __name__ == "__main__":
    main()
