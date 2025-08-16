import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class StockAnalyzer:
    """Performs statistical analysis on stock data"""

    def __init__(self):
        pass

    def calculate_returns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate daily and cumulative returns"""
        df = df.copy()
        df['Daily_Return'] = df['Close'].pct_change()
        df['Cumulative_Return'] = (1 + df['Daily_Return']).cumprod() - 1
        return df

    def calculate_volatility(self, df: pd.DataFrame, window: int = 30) -> pd.DataFrame:
        """Calculate rolling volatility"""
        df = df.copy()
        df['Volatility'] = df['Daily_Return'].rolling(window=window).std() * np.sqrt(252)  # Annualized
        return df

    def calculate_rsi(self, df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
        """Calculate Relative Strength Index"""
        df = df.copy()
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        return df

    def calculate_bollinger_bands(self, df: pd.DataFrame, window: int = 20, num_std: float = 2) -> pd.DataFrame:
        """Calculate Bollinger Bands"""
        df = df.copy()
        rolling_mean = df['Close'].rolling(window=window).mean()
        rolling_std = df['Close'].rolling(window=window).std()
        df['BB_Upper'] = rolling_mean + (rolling_std * num_std)
        df['BB_Lower'] = rolling_mean - (rolling_std * num_std)
        df['BB_Middle'] = rolling_mean
        return df

    def calculate_macd(self, df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """Calculate MACD (Moving Average Convergence Divergence)"""
        df = df.copy()
        ema_fast = df['Close'].ewm(span=fast).mean()
        ema_slow = df['Close'].ewm(span=slow).mean()
        df['MACD'] = ema_fast - ema_slow
        df['MACD_Signal'] = df['MACD'].ewm(span=signal).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        return df

    def calculate_sma_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate moving average crossover signals"""
        df = df.copy()

        # Golden Cross (50 DMA crosses above 200 DMA)
        df['Golden_Cross'] = (df['50_DMA'] > df['200_DMA']) & (df['50_DMA'].shift(1) <= df['200_DMA'].shift(1))

        # Death Cross (50 DMA crosses below 200 DMA)
        df['Death_Cross'] = (df['50_DMA'] < df['200_DMA']) & (df['50_DMA'].shift(1) >= df['200_DMA'].shift(1))

        # Price above/below long-term trend
        df['Above_4YMA'] = df['Close'] > df['4_YMA']

        return df

    def calculate_support_resistance(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """Calculate support and resistance levels"""
        df = df.copy()

        # Rolling min/max for support/resistance
        df['Support'] = df['Low'].rolling(window=window).min()
        df['Resistance'] = df['High'].rolling(window=window).max()

        return df

    def calculate_statistics(self, df: pd.DataFrame) -> Dict[str, float]:
        """Calculate comprehensive statistics for the stock"""
        returns = df['Daily_Return'].dropna()

        stats_dict = {
            # Basic statistics
            'mean_return': returns.mean(),
            'median_return': returns.median(),
            'std_return': returns.std(),
            'min_return': returns.min(),
            'max_return': returns.max(),

            # Annualized metrics
            'annualized_return': returns.mean() * 252,
            'annualized_volatility': returns.std() * np.sqrt(252),

            # Risk metrics
            'sharpe_ratio': (returns.mean() * 252) / (returns.std() * np.sqrt(252)) if returns.std() > 0 else 0,
            'sortino_ratio': self._calculate_sortino_ratio(returns),
            'max_drawdown': self._calculate_max_drawdown(df),

            # Distribution statistics
            'skewness': stats.skew(returns),
            'kurtosis': stats.kurtosis(returns),
            'jarque_bera_stat': stats.jarque_bera(returns)[0],
            'jarque_bera_pvalue': stats.jarque_bera(returns)[1],

            # Value at Risk (VaR)
            'var_95': np.percentile(returns, 5),
            'var_99': np.percentile(returns, 1),

            # Current levels vs moving averages
            'current_vs_50dma': (df['Close'].iloc[-1] / df['50_DMA'].iloc[-1] - 1) * 100 if not df.empty else 0,
            'current_vs_200dma': (df['Close'].iloc[-1] / df['200_DMA'].iloc[-1] - 1) * 100 if not df.empty else 0,
            'current_vs_4yma': (df['Close'].iloc[-1] / df['4_YMA'].iloc[-1] - 1) * 100 if not df.empty else 0,
        }

        return stats_dict

    def _calculate_sortino_ratio(self, returns: pd.Series) -> float:
        """Calculate Sortino ratio (downside deviation instead of total volatility)"""
        downside_returns = returns[returns < 0]
        if len(downside_returns) == 0:
            return 0
        downside_deviation = downside_returns.std() * np.sqrt(252)
        return (returns.mean() * 252) / downside_deviation if downside_deviation > 0 else 0

    def _calculate_max_drawdown(self, df: pd.DataFrame) -> float:
        """Calculate maximum drawdown"""
        if 'Cumulative_Return' not in df.columns:
            return 0

        cumulative = (1 + df['Daily_Return']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()

    def analyze_trend(self, df: pd.DataFrame) -> Dict[str, str]:
        """Analyze current trend based on multiple indicators"""
        latest = df.iloc[-1]

        trends = {
            'short_term': 'Neutral',
            'medium_term': 'Neutral',
            'long_term': 'Neutral',
            'overall': 'Neutral'
        }

        # Short-term trend (price vs 50 DMA)
        if pd.notna(latest['50_DMA']):
            if latest['Close'] > latest['50_DMA'] * 1.02:
                trends['short_term'] = 'Bullish'
            elif latest['Close'] < latest['50_DMA'] * 0.98:
                trends['short_term'] = 'Bearish'

        # Medium-term trend (50 DMA vs 200 DMA)
        if pd.notna(latest['50_DMA']) and pd.notna(latest['200_DMA']):
            if latest['50_DMA'] > latest['200_DMA']:
                trends['medium_term'] = 'Bullish'
            else:
                trends['medium_term'] = 'Bearish'

        # Long-term trend (price vs 4Y MA)
        if pd.notna(latest['4_YMA']):
            if latest['Close'] > latest['4_YMA']:
                trends['long_term'] = 'Bullish'
            else:
                trends['long_term'] = 'Bearish'

        # Overall trend
        bullish_count = sum(1 for trend in trends.values() if trend == 'Bullish')
        bearish_count = sum(1 for trend in trends.values() if trend == 'Bearish')

        if bullish_count >= 2:
            trends['overall'] = 'Bullish'
        elif bearish_count >= 2:
            trends['overall'] = 'Bearish'

        return trends

    def full_analysis(self, df: pd.DataFrame) -> Dict:
        """Perform complete analysis and return all results"""
        # Calculate all indicators
        df = self.calculate_returns(df)
        df = self.calculate_volatility(df)
        df = self.calculate_rsi(df)
        df = self.calculate_bollinger_bands(df)
        df = self.calculate_macd(df)
        df = self.calculate_sma_signals(df)
        df = self.calculate_support_resistance(df)

        # Get statistics and trends
        statistics = self.calculate_statistics(df)
        trends = self.analyze_trend(df)

        return {
            'data': df,
            'statistics': statistics,
            'trends': trends,
            'latest_values': {
                'rsi': df['RSI'].iloc[-1] if pd.notna(df['RSI'].iloc[-1]) else None,
                'macd': df['MACD'].iloc[-1] if pd.notna(df['MACD'].iloc[-1]) else None,
                'bb_position': ((df['Close'].iloc[-1] - df['BB_Lower'].iloc[-1]) /
                               (df['BB_Upper'].iloc[-1] - df['BB_Lower'].iloc[-1])) if pd.notna(df['BB_Lower'].iloc[-1]) else None
            }
        }

    def perform_full_analysis(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """Perform complete technical and statistical analysis"""
        # Make a copy to avoid modifying original
        analysis_df = df.copy()

        # Calculate all technical indicators
        analysis_df = self.calculate_returns(analysis_df)
        analysis_df = self.calculate_volatility(analysis_df)
        analysis_df = self.calculate_rsi(analysis_df)
        analysis_df = self.calculate_bollinger_bands(analysis_df)
        analysis_df = self.calculate_macd(analysis_df)
        analysis_df = self.calculate_sma_signals(analysis_df)
        analysis_df = self.calculate_support_resistance(analysis_df)

        # Calculate comprehensive statistics
        statistics = self.calculate_statistics(analysis_df)

        return analysis_df, statistics
