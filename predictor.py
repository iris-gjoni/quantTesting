import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from analyzer import StockAnalyzer
from data_manager import DataManager

@dataclass
class PredictionResult:
    symbol: str
    as_of_date: pd.Timestamp
    horizon_days: int
    current_price: float
    predicted_return: float
    predicted_price: float
    lower_return: float
    upper_return: float
    lower_price: float
    upper_price: float
    prob_up: float
    confidence: float
    features_used: Dict[str, float]

class StockPredictor:
    """Train simple models on cached data to predict forward return and direction."""

    def __init__(self, data_manager: Optional[DataManager] = None, analyzer: Optional[StockAnalyzer] = None):
        self.dm = data_manager or DataManager()
        self.analyzer = analyzer or StockAnalyzer()

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Compute indicators using analyzer
        feat = df.copy()
        feat = self.analyzer.calculate_returns(feat)
        feat = self.analyzer.calculate_volatility(feat)
        feat = self.analyzer.calculate_rsi(feat)
        feat = self.analyzer.calculate_bollinger_bands(feat)
        feat = self.analyzer.calculate_macd(feat)
        feat = self.analyzer.calculate_sma_signals(feat)
        # Derived features
        feat['Dist_50'] = feat['Close'] / feat['50_DMA'] - 1
        feat['Dist_200'] = feat['Close'] / feat['200_DMA'] - 1
        feat['Dist_4Y'] = feat['Close'] / feat['4_YMA'] - 1
        # Bollinger z position
        bb_width = (feat['BB_Upper'] - feat['BB_Lower']).replace(0, np.nan)
        feat['BB_Pos'] = (feat['Close'] - feat['BB_Lower']) / bb_width
        # Momentum returns
        for w in [5, 21, 63]:
            feat[f'Mom_{w}'] = feat['Close'].pct_change(w)
        # Fill inf/na
        feat = feat.replace([np.inf, -np.inf], np.nan)
        return feat

    def _make_dataset(self, feat: pd.DataFrame, horizon_days: int) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
        """Build training dataset and return full feature matrix for inference.
        Returns (X_train, y_reg, y_cls, X_all_features_only)"""
        # Target: forward return over horizon
        y_reg = (feat['Close'].shift(-horizon_days) / feat['Close'] - 1).rename('y_reg')
        y_cls = (y_reg > 0).astype(float).rename('y_cls')
        # Feature columns
        cols = [c for c in [
            'Close', 'Volume', 'RSI', 'MACD', 'MACD_Signal', 'MACD_Histogram',
            'BB_Middle', 'BB_Upper', 'BB_Lower', 'Volatility',
            'Dist_50', 'Dist_200', 'Dist_4Y', 'BB_Pos',
            '50_DMA', '200_DMA', '4_YMA', 'Mom_5', 'Mom_21', 'Mom_63'
        ] if c in feat.columns]
        # All feature rows (drop rows where features are NaN, but do not require targets)
        X_all = feat[cols].dropna()
        # Training set requires both features and targets
        data = pd.concat([X_all, y_reg, y_cls], axis=1).dropna()
        X_train = data[cols]
        y_reg_train = data['y_reg']
        y_cls_train = data['y_cls']
        return X_train, y_reg_train, y_cls_train, X_all

    def _select_training_range(self, X: pd.DataFrame, y_reg: pd.Series, y_cls: pd.Series, as_of_date: pd.Timestamp, horizon_days: int):
        # Only use rows with index + horizon <= as_of_date for training (no leakage in historical mode)
        max_train_date = as_of_date - pd.Timedelta(days=horizon_days)
        mask = X.index <= max_train_date
        return X[mask], y_reg[mask], y_cls[mask]

    def predict(self, symbol: str, months: int = 1, as_of_date: Optional[str] = None) -> PredictionResult:
        symbol = symbol.upper()
        df = self.dm.load_from_cache(symbol)
        if df is None or df.empty:
            raise RuntimeError(f"No cached data for {symbol}. Run analysis first to cache data.")
        # Ensure DateTimeIndex and make it timezone-naive to avoid comparison issues
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df = df.sort_index()

        # As-of date handling
        if as_of_date:
            as_of = pd.to_datetime(as_of_date)
            # Snap to last available date <= as_of
            available_dates = df.index[df.index <= as_of]
            if len(available_dates) == 0:
                raise RuntimeError("As-of date is before the first available data point.")
            as_of = available_dates.max()
        else:
            as_of = df.index.max()

        horizon_days = int(max(1, round(months * 21)))

        # Prepare features
        feat = self._prepare_features(df)
        X_train_full, y_reg, y_cls, X_all = self._make_dataset(feat, horizon_days)
        if X_train_full.empty or X_all.empty:
            raise RuntimeError("Not enough data to build dataset.")

        # Filter training data to avoid future leakage in historical mode
        X_train, y_reg_train, y_cls_train = self._select_training_range(X_train_full, y_reg, y_cls, as_of, horizon_days)
        min_required = 100
        if len(X_train) < min_required:
            raise RuntimeError(
                f"Not enough training samples after as-of filter. Need at least {min_required}, got {len(X_train)}. "
                f"Tip: Increase cached history (e.g., fetch 10y) or shorten the horizon/months."
            )

        # Current feature row at as_of (use all feature rows, not training-trimmed)
        if as_of not in X_all.index:
            prior_dates = X_all.index[X_all.index <= as_of]
            if len(prior_dates) == 0:
                raise RuntimeError("No features available at or before as-of date.")
            as_of_feat_date = prior_dates.max()
        else:
            as_of_feat_date = as_of
        x_cur = X_all.loc[[as_of_feat_date]]

        # Train models
        point_model = GradientBoostingRegressor(loss='squared_error', random_state=42)
        q_low_model = GradientBoostingRegressor(loss='quantile', alpha=0.1, random_state=42)
        q_high_model = GradientBoostingRegressor(loss='quantile', alpha=0.9, random_state=42)
        cls_model = LogisticRegression(max_iter=1000)

        point_model.fit(X_train, y_reg_train)
        q_low_model.fit(X_train, y_reg_train)
        q_high_model.fit(X_train, y_reg_train)
        cls_model.fit(X_train, y_cls_train)

        # Predictions
        pred_ret = float(point_model.predict(x_cur)[0])
        low_ret = float(q_low_model.predict(x_cur)[0])
        high_ret = float(q_high_model.predict(x_cur)[0])
        prob_up = float(cls_model.predict_proba(x_cur)[0, 1])

        cur_price = float(df.loc[as_of_feat_date, 'Close'])
        pred_price = cur_price * (1.0 + pred_ret)
        low_price = cur_price * (1.0 + low_ret)
        high_price = cur_price * (1.0 + high_ret)

        # Confidence: probability the predicted direction is correct
        conf = prob_up if pred_ret >= 0 else (1.0 - prob_up)

        # Collect features used
        features_used = {k: float(v) for k, v in x_cur.iloc[0].to_dict().items()}

        return PredictionResult(
            symbol=symbol,
            as_of_date=as_of_feat_date,
            horizon_days=horizon_days,
            current_price=cur_price,
            predicted_return=pred_ret,
            predicted_price=float(pred_price),
            lower_return=low_ret,
            upper_return=high_ret,
            lower_price=float(low_price),
            upper_price=float(high_price),
            prob_up=prob_up,
            confidence=float(conf),
            features_used=features_used,
        )
