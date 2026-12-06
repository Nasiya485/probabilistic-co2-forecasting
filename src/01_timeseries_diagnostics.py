import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

# 1. Load built-in Mauna Loa weekly CO2 time series from statsmodels (1958–2001)
raw = sm.datasets.co2.load_pandas().data
# Interpolate minor weekly gaps and resample to monthly mean (526 months)
monthly = raw['co2'].interpolate(method='time').resample('M').mean().dropna()
monthly.to_csv("data/mauna_loa_co2.csv", header=['co2_ppm'])

print("=== MAUNA LOA ATMOSPHERIC CO2 AUDIT (1958–2001) ===")
print(f"Total months: {len(monthly)} | Mean: {monthly.mean():.2f} ppm | SD: {monthly.std():.2f} ppm")
print(f"Min: {monthly.min():.2f} ppm | Median: {monthly.median():.2f} ppm | Max: {monthly.max():.2f} ppm\n")

# 2. Stationarity Diagnostics (ADF & KPSS)
adf_stat, adf_p, _, _, _, _ = adfuller(monthly)
kpss_stat, kpss_p, _, _ = kpss(monthly, regression='c', nlags='auto')

# First + Seasonal Differencing (lag 1 and lag 12)
diff_1_12 = monthly.diff(1).diff(12).dropna()
adf_d_stat, adf_d_p, _, _, _, _ = adfuller(diff_1_12)
kpss_d_stat, kpss_d_p, _, _ = kpss(diff_1_12, regression='c', nlags='auto')

print("=== STATIONARITY DIAGNOSTICS ===")
print(f"Raw Series          | ADF: {adf_stat:.4f} (p = {adf_p:.4f}) | KPSS: {kpss_stat:.4f} (p = {kpss_p:.4f})")
print(f"Diff(1) + Diff(12)  | ADF: {adf_d_stat:.4f} (p = {adf_d_p:.4e}) | KPSS: {kpss_d_stat:.4f} (p = {kpss_d_p:.4f})\n")

# 3. Plot Seasonal Decomposition & ACF/PACF
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))

axes[0, 0].plot(monthly.index, monthly.values, color='#1e3a8a', lw=1.1)
axes[0, 0].set_title('Monthly Mean Atmospheric CO2 (Mauna Loa, 1958–2001)', fontweight='bold')
axes[0, 0].set_ylabel('CO2 Concentration (ppm)')
axes[0, 0].grid(alpha=0.3)

decomp = seasonal_decompose(monthly, model='additive', period=12)
axes[0, 1].plot(decomp.seasonal.iloc[:36], color='#0d9488', marker='o', markersize=3.5)
axes[0, 1].set_title('Annual Seasonal Cycle (First 36 Months)', fontweight='bold')
axes[0, 1].set_ylabel('Seasonal Effect (ppm)')
axes[0, 1].tick_params(axis='x', rotation=30)
axes[0, 1].grid(alpha=0.3)

plot_acf(diff_1_12, lags=36, ax=axes[1, 0], color='#1e3a8a')
axes[1, 0].set_title('ACF of Seasonally Differenced Series (Lags 1–36)', fontweight='bold')
axes[1, 0].grid(alpha=0.3)

plot_pacf(diff_1_12, lags=36, ax=axes[1, 1], color='#0d9488', method='ywm')
axes[1, 1].set_title('PACF of Seasonally Differenced Series (Lags 1–36)', fontweight='bold')
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("figures/diagnostics_acf_pacf.png", dpi=300)
print("Saved figures/diagnostics_acf_pacf.png successfully!")
