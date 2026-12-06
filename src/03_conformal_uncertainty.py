import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy import stats

df = pd.read_csv("data/mauna_loa_co2.csv", index_col=0, parse_dates=True)
y = df['co2_ppm'].asfreq('M')

# Split: Train (1958–1995), Calibration (36 mos: 1996–1998), Test (36 mos: 1999–2001)
test_h = 36
cal_h = 36
y_train = y.iloc[:-(cal_h + test_h)]
y_cal = y.iloc[-(cal_h + test_h):-test_h]
y_test = y.iloc[-test_h:]

# 1. Calibrate Split Conformal Residuals on Calibration Window
hw_cal = ExponentialSmoothing(y_train, trend='add', seasonal='add', seasonal_periods=12).fit()
cal_pred = hw_cal.forecast(cal_h).values
cal_abs_residuals = np.abs(y_cal.values - cal_pred)

# Finite-sample conformal quantile formula: ceil((n + 1) * (1 - alpha)) / n
n_cal = len(cal_abs_residuals)
q90 = np.quantile(cal_abs_residuals, np.ceil((n_cal + 1) * 0.90) / n_cal, method='higher')
q95 = np.quantile(cal_abs_residuals, np.ceil((n_cal + 1) * 0.95) / n_cal, method='higher')

# 2. Refit on Train + Calibration and Forecast 36-Month Test Set
y_train_cal = y.iloc[:-test_h]
hw_final = ExponentialSmoothing(y_train_cal, trend='add', seasonal='add', seasonal_periods=12).fit()
test_pred_hw = hw_final.forecast(test_h).values

# Also fit SARIMA(1,1,1)(1,1,1)[12] for Parametric Gaussian Intervals & Residual Audit
sarima_final = SARIMAX(y_train_cal, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                       enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
sarima_res = sarima_final.get_forecast(test_h)
test_pred_sarima = sarima_res.predicted_mean.values
ci90_param = sarima_res.conf_int(alpha=0.10).values
ci95_param = sarima_res.conf_int(alpha=0.05).values

# 3. Evaluate Empirical Coverage & Interval Width
def eval_interval(y_true, low, high):
    covered = (y_true >= low) & (y_true <= high)
    return round(np.mean(covered) * 100, 2), round(np.mean(high - low), 4)

cov90_conf, width90_conf = eval_interval(y_test.values, test_pred_hw - q90, test_pred_hw + q90)
cov95_conf, width95_conf = eval_interval(y_test.values, test_pred_hw - q95, test_pred_hw + q95)
cov90_param, width90_param = eval_interval(y_test.values, ci90_param[:, 0], ci90_param[:, 1])
cov95_param, width95_param = eval_interval(y_test.values, ci95_param[:, 0], ci95_param[:, 1])

cov_df = pd.DataFrame([
    {'Method': 'Split Conformal (Holt-Winters)', 'Nominal_Level': '90%', 'Empirical_Coverage_Pct': cov90_conf, 'Mean_Width_ppm': width90_conf},
    {'Method': 'Split Conformal (Holt-Winters)', 'Nominal_Level': '95%', 'Empirical_Coverage_Pct': cov95_conf, 'Mean_Width_ppm': width95_conf},
    {'Method': 'Parametric Gaussian (SARIMA)',   'Nominal_Level': '90%', 'Empirical_Coverage_Pct': cov90_param, 'Mean_Width_ppm': width90_param},
    {'Method': 'Parametric Gaussian (SARIMA)',   'Nominal_Level': '95%', 'Empirical_Coverage_Pct': cov95_param, 'Mean_Width_ppm': width95_param},
])
cov_df.to_csv("report/table2_uncertainty_coverage.csv", index=False)

print("=== UNCERTAINTY QUANTIFICATION & EMPIRICAL COVERAGE (36-MONTH TEST) ===")
print(cov_df.to_string(index=False))

# 4. Ljung-Box White Noise Test on SARIMA Residuals
resid = sarima_final.resid.iloc[13:]
lb_test = acorr_ljungbox(resid, lags=[12, 24], return_df=True)
print("\n=== SARIMA RESIDUAL LJUNG-BOX DIAGNOSTICS ===")
print(lb_test.round(4).to_string())

# 5. Plot Probabilistic Forecast with 90% & 95% Conformal Prediction Bands
plt.figure(figsize=(10.5, 5))
history = y_train_cal.iloc[-60:]
plt.plot(history.index, history.values, color='#334155', lw=1.4, label='Observed Training History (1994–1998)')
plt.plot(y_test.index, y_test.values, color='#0f172a', lw=1.8, marker='o', markersize=3.5, label='Actual Held-Out CO2 (1999–2001)')
plt.plot(y_test.index, test_pred_hw, color='#1e3a8a', lw=1.8, linestyle='--', label='Point Forecast (Holt-Winters)')

plt.fill_between(y_test.index, test_pred_hw - q95, test_pred_hw + q95,
                 color='#93c5fd', alpha=0.35, label=f'95% Conformal Interval (Cov: {cov95_conf}%)')
plt.fill_between(y_test.index, test_pred_hw - q90, test_pred_hw + q90,
                 color='#2563eb', alpha=0.30, label=f'90% Conformal Interval (Cov: {cov90_conf}%)')

plt.axvline(y_test.index[0], color='#dc2626', linestyle=':', lw=1.2, label='Forecast Origin (Jan 1999)')
plt.ylabel('Atmospheric CO2 Concentration (ppm)')
plt.title('36-Month Out-of-Sample CO2 Forecast with Split Conformal Prediction Intervals', fontweight='bold')
plt.legend(loc='upper left', fontsize=8.8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/probabilistic_forecast.png", dpi=300)

# 6. Plot Residual Diagnostics (Standardized Residuals + Q-Q Plot)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
std_resid = (resid - resid.mean()) / resid.std()
axes[0].plot(std_resid.index, std_resid.values, color='#0d9488', lw=0.8)
axes[0].axhline(0, color='black', lw=1)
axes[0].axhline(1.96, color='#dc2626', linestyle='--', lw=0.9)
axes[0].axhline(-1.96, color='#dc2626', linestyle='--', lw=0.9)
axes[0].set_title('SARIMA Standardized Residuals Over Time', fontweight='bold')
axes[0].set_ylabel('Standardized Residual')
axes[0].grid(alpha=0.3)

stats.probplot(std_resid, dist="norm", plot=axes[1])
axes[1].get_lines()[0].set_markerfacecolor('#1e3a8a')
axes[1].get_lines()[0].set_markersize(4)
axes[1].get_lines()[1].set_color('#dc2626')
axes[1].set_title('Normal Q-Q Plot of Innovation Residuals', fontweight='bold')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/residual_diagnostics.png", dpi=300)
print("\nSaved figures/probabilistic_forecast.png and figures/residual_diagnostics.png!")
