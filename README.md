# Probabilistic Time-Series Forecasting & Uncertainty Quantification (Mauna Loa CO2)

A time-series modeling and uncertainty quantification project on the monthly Mauna Loa atmospheric CO2 record (1958–2001; N = 526 months). Rather than evaluating point accuracy alone, this study compares state-space exponential smoothing, Box–Jenkins SARIMA, and harmonic regression across expanding-window cross-validation, then evaluates 90% and 95% prediction interval calibration using both Parametric Gaussian and Split Conformal methods.

## What I Found

* **Stationarity & Box–Jenkins Identification:** Augmented Dickey–Fuller (ADF = 2.40, p = 0.999) and KPSS (3.37, p < 0.01) tests confirmed strong non-stationarity from upward trend and annual seasonality. Applying first-order and 12-month seasonal differencing produced covariance stationarity (ADF = -8.48, p = 1.37e-13; KPSS = 0.024, p > 0.10), supporting a SARIMA(1,1,1)(1,1,1)[12] specification.
* **Expanding-Window Point Forecast Benchmark:** Across 5 rolling 24-month test windows (zero look-ahead leakage), **Holt-Winters Exponential Smoothing** achieved the lowest error (**RMSE = 0.7197 ± 0.3551 ppm**, **MAPE = 0.177%**), cutting RMSE by **71.3%** compared to Seasonal Naive (2.5099 ppm), closely followed by **SARIMA(1,1,1)(1,1,1)[12]** (**RMSE = 0.7713 ± 0.3215 ppm**).
* **Residual Diagnostics & Interval Calibration:** Ljung–Box tests on SARIMA residuals (lag 12 p = 0.9985; lag 24 p = 1.0000) confirmed white-noise behavior. On a held-out 36-month test horizon (1999–2001), **Parametric Gaussian SARIMA intervals** achieved sharp, well-calibrated coverage (**94.44%** at 90% nominal; **97.22%** at 95% nominal; mean width 2.66–3.17 ppm), while **Split Conformal intervals** guaranteed conservative **100.0% finite-sample coverage** (mean width 3.94–4.05 ppm) without distributional assumptions.

### Point Forecast Benchmark (5-Fold Expanding-Window CV, 24-Month Horizon)

| Model | RMSE (Mean ± SD, ppm) | MAE (ppm) | MAPE (%) |
| :--- | :---: | :---: | :---: |
| **Holt-Winters (Additive)** | **0.7197 ± 0.3551** | **0.6408** | **0.177%** |
| **SARIMA(1,1,1)(1,1,1)[12]** | 0.7713 ± 0.3215 | 0.6785 | 0.187% |
| **Ridge Harmonic Regression** | 1.5149 ± 0.6610 | 1.4354 | 0.397% |
| **Seasonal Naive (s = 12)** | 2.5099 ± 0.8844 | 2.3763 | 0.652% |

### Uncertainty Quantification (Held-Out 36-Month Test Window, 1999–2001)

| Interval Method | Nominal Level | Empirical Coverage (%) | Mean Interval Width (ppm) |
| :--- | :---: | :---: | :---: |
| **Parametric Gaussian (SARIMA)** | 90% | 94.44% | 2.6574 |
| **Parametric Gaussian (SARIMA)** | 95% | 97.22% | 3.1665 |
| **Split Conformal (Holt-Winters)** | 90% | 100.00% | 3.9395 |
| **Split Conformal (Holt-Winters)** | 95% | 100.00% | 4.0467 |

## Plots

### Stationarity & Seasonal ACF/PACF Diagnostics
![Diagnostics](figures/diagnostics_acf_pacf.png)

### 36-Month Probabilistic Forecast with Split Conformal Bands
![Probabilistic Forecast](figures/probabilistic_forecast.png)

### SARIMA Innovation Residual & Q-Q Diagnostics
![Residual Diagnostics](figures/residual_diagnostics.png)

## Limitations & Next Steps

* **Horizon-Adaptive Conformal Widths:** Standard split conformal prediction produces constant-width intervals across the 36-month horizon, whereas forecast variance naturally grows with lead time. Extending this with **Conformalized Quantile Regression (CQR)** or horizon-stratified calibration residuals would allow interval widths to widen dynamically at longer horizons.
* **Exogenous Climate Covariates:** Incorporating El Niño–Southern Oscillation (ENSO) indices via **SARIMAX** could help explain inter-annual growth-rate anomalies in the residual series.

## Project Structure

* `data/` — Monthly Mauna Loa CO2 concentration series (1958–2001)
* `src/01_timeseries_diagnostics.py` — ADF & KPSS stationarity tests, seasonal decomposition, ACF/PACF
* `src/02_rolling_forecast_benchmark.py` — 5-fold expanding-window CV benchmark across four model families
* `src/03_conformal_uncertainty.py` — Split conformal vs. parametric Gaussian intervals & Ljung–Box diagnostics
* `figures/` — High-resolution (300 DPI) diagnostic and forecast plots
* `report/` — Generated benchmark and coverage summary CSV tables

## Running the Code

    pip install -r requirements.txt
    python3 src/01_timeseries_diagnostics.py
    python3 src/02_rolling_forecast_benchmark.py
    python3 src/03_conformal_uncertainty.py
