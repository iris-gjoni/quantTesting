import yfinance as yf
import pandas as pd
import os
from datetime import datetime
from typing import Optional, Dict, List
import pickle
import json
import logging

# Configure logging to print API requests
logging.basicConfig(level=logging.INFO)
yf_logger = logging.getLogger('yfinance')
yf_logger.setLevel(logging.INFO)

class DataManager:
    """Manages stock data fetching, caching, and processing"""

    def __init__(self, cache_dir: str = "c:/quant/quantTesting/"):
        self.cache_dir = cache_dir
        self.ensure_cache_directory()

    def ensure_cache_directory(self):
        """Create cache directory if it doesn't exist"""
        os.makedirs(self.cache_dir, exist_ok=True)

    def get_cache_filepath(self, symbol: str) -> str:
        """Get the cache file path for a symbol"""
        return os.path.join(self.cache_dir, f"{symbol.upper()}_data.pkl")

    def get_metadata_filepath(self, symbol: str) -> str:
        """Get the metadata file path for a symbol"""
        return os.path.join(self.cache_dir, f"{symbol.upper()}_metadata.json")

    def is_cache_valid(self, symbol: str, max_age_hours: int = 6) -> bool:
        """Check if cached data is still valid"""
        metadata_path = self.get_metadata_filepath(symbol)

        if not os.path.exists(metadata_path):
            return False

        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            last_updated = datetime.fromisoformat(metadata['last_updated'])
            age = datetime.now() - last_updated

            return age.total_seconds() / 3600 < max_age_hours
        except Exception:
            return False

    def save_to_cache(self, symbol: str, data: pd.DataFrame):
        """Save data to cache with metadata"""
        cache_path = self.get_cache_filepath(symbol)
        metadata_path = self.get_metadata_filepath(symbol)

        # Save data
        with open(cache_path, 'wb') as f:
            pickle.dump(data, f)

        # Save metadata
        metadata = {
            'symbol': symbol.upper(),
            'last_updated': datetime.now().isoformat(),
            'rows': len(data),
            'date_range': {
                'start': data.index.min().isoformat() if not data.empty else None,
                'end': data.index.max().isoformat() if not data.empty else None
            }
        }

        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

    def load_from_cache(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load data from cache"""
        cache_path = self.get_cache_filepath(symbol)

        if not os.path.exists(cache_path):
            return None

        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Error loading cache for {symbol}: {e}")
            return None

    def fetch_stock_data(self, symbol: str, period: str = "5y", force_refresh: bool = False) -> pd.DataFrame:
        """Fetch stock data from API or cache"""
        symbol = symbol.upper()

        # Check cache first (unless force refresh)
        if not force_refresh and self.is_cache_valid(symbol):
            cached_data = self.load_from_cache(symbol)
            if cached_data is not None:
                print(f"Loading {symbol} from cache...")
                return cached_data

        print(f"Fetching {symbol} from Yahoo Finance...")
        print(f"API Request: Fetching data for ticker '{symbol}' with period '{period}' and interval '1d'")

        try:
            # Fetch data from yfinance
            ticker = yf.Ticker(symbol)
            print(f"Yahoo Finance URL being accessed: https://query1.finance.yahoo.com/v8/finance/chart/{symbol}")
            data = ticker.history(period=period, interval="1d")

            if data.empty:
                raise ValueError(f"No data found for symbol {symbol}")

            # Add moving averages
            data = self.add_moving_averages(data)

            # Cache the data
            self.save_to_cache(symbol, data)

            return data

        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")

            # Try to return cached data as fallback
            cached_data = self.load_from_cache(symbol)
            if cached_data is not None:
                print(f"Using cached data for {symbol} as fallback...")
                return cached_data
            else:
                raise e

    def add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add required moving averages to the dataframe"""
        df = df.copy()

        # 50-day moving average
        df['50_DMA'] = df['Close'].rolling(window=50).mean()

        # 200-day moving average
        df['200_DMA'] = df['Close'].rolling(window=200).mean()

        # 4-year moving average (approximately 1008 trading days)
        df['4_YMA'] = df['Close'].rolling(window=1008).mean()

        return df

    def get_stock_info(self, symbol: str) -> Dict:
        """Get additional stock information"""
        try:
            print(f"API Request: Fetching info for ticker '{symbol.upper()}'")
            print(f"Yahoo Finance Info URL: https://query1.finance.yahoo.com/v1/finance/quoteSummary/{symbol.upper()}")
            ticker = yf.Ticker(symbol.upper())
            info = ticker.info

            # Extract relevant information
            return {
                'symbol': symbol.upper(),
                'name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 'N/A'),
                'pe_ratio': info.get('trailingPE', 'N/A'),
                'dividend_yield': info.get('dividendYield', 'N/A'),
                'beta': info.get('beta', 'N/A'),
                '52_week_high': info.get('fiftyTwoWeekHigh', 'N/A'),
                '52_week_low': info.get('fiftyTwoWeekLow', 'N/A'),
                'currency': info.get('currency', 'USD')
            }
        except Exception as e:
            print(f"Error fetching info for {symbol}: {e}")
            return {'symbol': symbol.upper(), 'error': str(e)}

    def get_available_symbols(self) -> List[str]:
        """Get list of symbols that have cached data"""
        if not os.path.exists(self.cache_dir):
            return []

        symbols = []
        for file in os.listdir(self.cache_dir):
            if file.endswith('_data.pkl'):
                symbol = file.replace('_data.pkl', '')
                symbols.append(symbol)

        return sorted(symbols)

    def clear_cache(self, symbol: Optional[str] = None):
        """Clear cache for specific symbol or all symbols"""
        if symbol:
            # Clear specific symbol
            symbol = symbol.upper()
            cache_path = self.get_cache_filepath(symbol)
            metadata_path = self.get_metadata_filepath(symbol)

            for path in [cache_path, metadata_path]:
                if os.path.exists(path):
                    os.remove(path)
                    print(f"Removed {path}")
        else:
            # Clear all cache
            if os.path.exists(self.cache_dir):
                for file in os.listdir(self.cache_dir):
                    file_path = os.path.join(self.cache_dir, file)
                    os.remove(file_path)
                print("Cleared all cached data")

    def update_data(self, symbol: str) -> pd.DataFrame:
        """Force update data for a symbol"""
        return self.fetch_stock_data(symbol, force_refresh=True)

    def validate_symbol(self, symbol: str) -> bool:
        """Validate if a symbol exists"""
        try:
            print(f"API Request: Validating ticker '{symbol.upper()}'")
            ticker = yf.Ticker(symbol.upper())
            info = ticker.info
            return 'symbol' in info or 'shortName' in info
        except:
            return False
