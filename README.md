# Quant Testing - Prediction Module

This document explains how the stock prediction feature in this project works end-to-end: what data it uses, how features and targets are built, how models are trained, how inference is done for an as-of date and horizon, and how to interpret the results.

## Overview
- All predictions are computed locally using data cached on disk (no API call during prediction).
- The predictor estimates the forward return over a configurable horizon (in trading days, derived from “months”).
- It provides:
  - Predicted price at the horizon
  - Low/High bands (quantile estimates of return)
  - Probability the price will be higher than today (Prob Up)
  - A direction and a “direction probability” aligned to that direction

Relevant files:
- predictor.py: Core logic (feature engineering, dataset build, modeling, inference)
- predictor_gui.py: GUI to select a cached ticker, horizon (months), and as-of date
- data_manager.py: Loads cached OHLCV and moving averages from c:/quant/quantTesting/
- analyzer.py: Technical indicators used by the predictor

## Data source and caching
- Data is cached previously via the Analysis GUI. The predictor only reads from the cache (c:/quant/quantTesting/). If your ticker is not cached, run an analysis first to populate it.
- Index is normalized to timezone-naive for consistent date comparisons when using custom as-of dates.

## Feature engineering
Built in StockPredictor._prepare_features using analyzer functions and derived features:
- Returns: Daily_Return, Cumulative_Return (intermediate for other indicators)
- Volatility: Rolling stdev of daily returns annualized (sqrt(252))
- RSI: 14-period Relative Strength Index
- Bollinger Bands: 20-period middle, upper, lower
- MACD: MACD, Signal, Histogram (12/26/9 EMA defaults)
- Moving averages provided by cache step:
  - 50_DMA (simple 50-day)
  - 200_DMA (simple 200-day)
  - 4_YMA (~1008 trading days)
- Distance to trend features:
  - Dist_50 = Close / 50_DMA - 1
  - Dist_200 = Close / 200_DMA - 1
  - Dist_4Y = Close / 4_YMA - 1
- Bollinger position: BB_Pos = (Close - BB_Lower) / (BB_Upper - BB_Lower)
- Momentum returns: Mom_5, Mom_21, Mom_63 (close-to-close % change over windows)

Notes:
- Rows with NaN features are dropped for modeling/inference. Long lookbacks (e.g., 4_YMA) require many prior days before features become available.

## Target construction (forward return)
Given a horizon H in trading days (H ≈ months × 21), we construct:
- y_reg = Close[t+H] / Close[t] - 1 (forward horizon return)
- y_cls = 1 if y_reg > 0 else 0 (direction label)

## Dataset building and leakage prevention
Two feature matrices are created:
- X_all: all rows with complete feature values (no target required). Used for inference so you can predict “today” or any as-of date even when y_reg isn’t known.
- Training set (X_train, y_reg, y_cls): rows where both features and targets exist.

Leakage prevention for historical as-of dates:
- For training, only rows with index <= (as_of_date - H trading days) are used. This ensures the model “does not see” future data relative to the as-of date and horizon.

Minimum training size:
- The predictor requires a minimum number of training rows (default 100) after the as-of filter.
- If you see “Not enough training samples”: fetch more history via Analysis GUI (choose 10y or max) or use a smaller horizon.

## Models
- Point estimate (return): GradientBoostingRegressor(loss='squared_error')
- Quantile bands (low/high): GradientBoostingRegressor(loss='quantile', alpha=0.1) and (alpha=0.9)
- Direction probability: LogisticRegression(max_iter=1000) trained on y_cls

Why these models?
- Gradient Boosting handles non-linear relationships and interactions without heavy feature scaling.
- Quantile GB gives predictive intervals (bands) without assuming normal residuals.
- Logistic Regression is a fast and robust baseline for direction probability.

## Inference pipeline (as-of and horizon)
1) Choose H = round(months × 21).
2) Build features on the entire cached history.
3) Build X_all (for inference) and X_train/y targets (for training).
4) Select training rows <= (as_of - H) to avoid look-ahead.
5) Fit models on training rows only.
6) Select the feature row for the chosen as-of date from X_all:
   - If the exact as-of index is not present or lacks features, use the closest prior date that has complete features.
7) Predict:
   - Predicted return (point)
   - Low/High return quantiles
   - Prob Up from classifier
8) Convert returns to prices using current Close at as-of: price × (1 + return)
9) Report:
   - Predicted Direction = Up if point return ≥ 0 else Down
   - Direction Probability = Prob Up if Up was predicted, else (1 - Prob Up)
   - Also show Prob Up and Prob Down for transparency

Important: The as-of date shown is the date actually used for features (the selected date or nearest prior with complete features). Increasing the horizon does not change the as-of date used for inference; it only changes which rows are eligible for training (shifting the max training date backward).

## Interpreting the output
- Current Price: Close at the as-of date
- Predicted Price: Current Price × (1 + predicted return)
- Bands: Low/High are quantile estimates of the future return; they are NOT guarantees
- Predicted Direction: Based on sign of point return
- Direction Probability: Confidence aligned to that direction
- Prob Up / Prob Down: Classifier probabilities without alignment

## Typical issues and fixes
- “Not enough training samples…”
  - Use Analysis GUI to cache more history (10y or max) and re-run predictor
  - Reduce horizon (months)
  - Optionally remove long lookback features (e.g., switch 4_YMA to EMA) if you customize code
- “Invalid comparison between tz-aware DatetimeIndex and Timestamp”
  - Index is normalized to timezone-naive in predictor (tz_localize(None)); update to latest code if you see this
- As-of date seems to move earlier when horizon increases
  - Fixed: inference now uses X_all; as-of remains the selected date (or nearest-prior with complete features)

## Using the Predictor GUI
1) Run: `python predictor_gui.py`
2) Select a ticker from the cache list
3) Set Horizon (months). Each month ≈ 21 trading days
4) As-of: choose Latest or Custom date (YYYY-MM-DD)
5) Click “Run Prediction”
6) Review predicted price, bands, and probabilities; click “Show Feature Snapshot” to view the features used for the as-of point

## Limitations & considerations
- The model is intentionally simple; it does not perform walk-forward cross-validation or hyperparameter tuning.
- Market regimes change; relationships learned from history may not hold in the future.
- Bands are quantile model outputs, not strict statistical confidence intervals.
- Long lookback features (4YMA) reduce the number of usable rows at the beginning of the series.
- No transaction costs, slippage, or risk constraints are considered.

## Extending the predictor
- Add more features (e.g., volume-based indicators, seasonality, macro proxies).
- Replace Logistic Regression with tree-based classifiers (e.g., XGBoost/LightGBM).
- Add proper cross-validation and hyperparameter tuning.
- Implement walk-forward evaluation for more realistic backtesting.
- Replace long SMA with EMA to shorten warmup and increase usable samples.

## Reproducibility
- Gradient boosting and logistic regression are seeded with a fixed random_state where applicable (e.g., 42) to improve reproducibility.

## Disclaimer
This tool is for research and educational purposes only. It does not constitute financial advice, and predictions are not guarantees of future performance.

