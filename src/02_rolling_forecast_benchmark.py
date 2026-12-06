import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

df = pd.read_csv("data/mauna_loa_co2.csv", index_col=0, parse_dates=True)
y = df['co2_ppm'].asfreq('M')

# Build deterministic time + Fourier harmonic features for Ridge AR baseline
def make_fourier_features(index, start_idx=0):
    t = np.arange(start_idx, start_idx + len(index))
    m = index.month.values
    return pd.DataFrame({
        't': t,
        't2': (t / 100.0) ** 2,
        'sin1': np.sin(2 * np.pi * m / 12.0),
        'cos1': np.cos(2 * np.pi * m / 12.0),
        'sin2': np.sin(4 * np.pi * m / 12.0),
        'cos2': np.cos(4 * np.pi * m / 12.0),
    }, index=index)

X_all = make_fourier_features(y.index)

# 5 Expanding-Window Splits, each forecasting a 24-month (2-year) horizon
horizon = 24
n_splits = 5
total_len = len(y)

results = {m: {'RMSE': [], 'MAE': [], 'MAPE': []}
           for m in ['Seasonal Naive', 'Holt-Winters', 'SARIMA(1,1,1)(1,1,1)[12]', 'Ridge Harmonic']}

print("=== 5-FOLD EXPANDING-WINDOW CROSS-VALIDATION (24-MONTH HORIZON) ===")
for fold in range(n_splits):
    test_end = total_len - (n_splits - 1 - fold) * horizon
    test_start = test_end - horizon
    y_train, y_test = y.iloc[:test_start], y.iloc[test_start:test_end]
    X_train, X_test = X_all.iloc[:test_start], X_all.iloc[test_start:test_end]

    # 1. Seasonal Naive (repeat last 12 months twice)
    last_year = y_train.iloc[-12:].values
    pred_naive = np.tile(last_year, 2)[:horizon]

    # 2. Holt-Winters Triple Exponential Smoothing
    hw = ExponentialSmoothing(y_train, trend='add', seasonal='add', seasonal_periods=12).fit()
    pred_hw = hw.forecast(horizon).values

    # 3. SARIMA(1,1,1)(1,1,1)[12]
    sarima = SARIMAX(y_train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                     enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    pred_sarima = sarima.forecast(horizon).values

    # 4. Ridge Harmonic Trend-Seasonality Regression
    ridge = Ridge(alpha=1.0).fit(X_train, y_train)
    pred_ridge = ridge.predict(X_test)

    preds = {
        'Seasonal Naive': pred_naive,
        'Holt-Winters': pred_hw,
        'SARIMA(1,1,1)(1,1,1)[12]': pred_sarima,
        'Ridge Harmonic': pred_ridge
    }

    for name, p in preds.items():
        rmse = np.sqrt(mean_squared_error(y_test, p))
        mae = mean_absolute_error(y_test, p)
        mape = np.mean(np.abs((y_test.values - p) / y_test.values)) * 100
        results[name]['RMSE'].append(rmse)
        results[name]['MAE'].append(mae)
        results[name]['MAPE'].append(mape)

summary_rows = []
for name, metrics in results.items():
    row = {
        'Model': name,
        'RMSE_Mean': round(np.mean(metrics['RMSE']), 4),
        'RMSE_SD': round(np.std(metrics['RMSE']), 4),
        'MAE_Mean': round(np.mean(metrics['MAE']), 4),
        'MAPE_Pct': round(np.mean(metrics['MAPE']), 4)
    }
    summary_rows.append(row)
    print(f"{name:26s} | RMSE: {row['RMSE_Mean']:.4f} ± {row['RMSE_SD']:.4f} ppm | "
          f"MAE: {row['MAE_Mean']:.4f} ppm | MAPE: {row['MAPE_Pct']:.3f}%")

pd.DataFrame(summary_rows).to_csv("report/table1_forecast_benchmark.csv", index=False)
print("\nSaved report/table1_forecast_benchmark.csv successfully!")
