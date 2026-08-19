# Demand Forecasting for Retail Inventory Planning

**Business question:** How much of a given product will sell at a given store over the next 90 days, and how should that inform inventory decisions?

## Overview

This project forecasts daily product demand using two fundamentally different approaches — Prophet's built-in seasonal decomposition and LightGBM with hand-engineered time series features — and evaluates both against naive baselines.

## Data

[Store Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only) (Kaggle) — 5 years (2013–2017) of daily sales across 10 stores × 50 items (913,000 rows). This analysis focuses on a single representative series (Store 1, Item 1) to keep the modeling comparison interpretable; the pipeline generalizes to any store/item combination.

## Key EDA Findings

- **Strong weekly seasonality:** Sunday sales (23.80 units/day avg) are 53% higher than Monday (15.58)
- **Strong yearly seasonality:** July peaks (25.97) vs. January/December troughs (~14) — an 89% swing
- **Consistent growth trend:** average daily sales grew 34.4% from 2013 to 2017 (~7.6%/year)
- **Seasonality dominates:** decomposition shows the seasonal component's range (21.89 units) is ~4x the trend range (5.74) and ~4.8x the residual noise (4.59) — confirming seasonality-aware models should meaningfully outperform naive approaches

![Seasonality patterns](reports/figures/seasonality_patterns.png)

## Model Comparison

Evaluated on a strict time-based 90-day holdout (never randomly split time series data — this would leak future information into training):

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Naive (last value) | 8.78 | 10.15 | 40.6% |
| Seasonal Naive (last week repeated) | 6.46 | 7.76 | 39.1% |
| Prophet | 3.76 | 4.57 | 23.3% |
| LightGBM (engineered features) | 3.92 | 4.57 | 22.5% |

**Both Prophet and LightGBM cut error by ~55-57% versus the naive baseline**, confirming the EDA's finding that seasonality is the dominant, learnable signal in this series. Prophet and LightGBM perform essentially equivalently to each other despite using completely different mechanisms — Prophet's explicit decomposition vs. LightGBM's learned patterns from lag/rolling-window features.

![Forecast comparison](reports/figures/forecast_comparison.png)

**Recommendation:** Deploy Prophet in production — equivalent accuracy to LightGBM, with no manual feature engineering required and native handling of missing dates/holidays. LightGBM becomes preferable only if incorporating additional external features (promotions, pricing, weather) that don't fit Prophet's decomposition framework.

## LightGBM Feature Importance

![Feature importance](reports/figures/lgb_feature_importance.png)

Recent volatility (`rolling_std_7`) and recent trend level (`rolling_mean_30`) ranked above raw lag values and calendar features — suggesting the model leans on local recent behavior more than long-range yearly patterns, a different mechanism than Prophet's explicit seasonality decomposition, yet arriving at similar accuracy.

## Repository Structure


## How to Run

```bash
git clone https://github.com/SanketP0913/demand-forecasting-retail.git
cd demand-forecasting-retail
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

**Note:** Prophet requires a compiled CmdStan backend. If installation fails, run:
```bash
python3 -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```
This project also pins `numpy<2.0` and `cmdstanpy==1.2.0` for Prophet compatibility (Prophet 1.1.5 is not yet compatible with NumPy 2.0).

Download the dataset from Kaggle and place `train.csv` at `data/raw/demand_train.csv`. Run notebooks in order.

## Future Improvements

- Extend to all 500 store/item combinations with a batched forecasting pipeline
- Incorporate a cost-asymmetric evaluation metric (understocking a popular item is usually more costly than overstocking a slow one)
- Add external regressors to Prophet (holidays, promotions) if such data becomes available
- Build a hierarchical forecast that reconciles store-level and item-level totals

## Tech Stack

Python · Prophet · LightGBM · statsmodels · pandas