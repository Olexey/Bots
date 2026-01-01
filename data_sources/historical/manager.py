"""
Historical Data Manager
Manages historical market data and technical indicators
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from loguru import logger


class HistoricalDataManager:
    """
    Manages historical candlestick data and calculates technical indicators
    """

    def __init__(self):
        """Initialize Historical Data Manager"""
        self.data: Dict[str, pd.DataFrame] = {}
        logger.info("Initialized Historical Data Manager")

    def add_candles(self, symbol: str, timeframe: str, df: pd.DataFrame):
        """
        Add candlestick data

        Args:
            symbol: Trading pair
            timeframe: Timeframe (1m, 5m, 1h, etc.)
            df: DataFrame with OHLCV data
        """
        key = f"{symbol}_{timeframe}"
        self.data[key] = df
        logger.info(f"Added {len(df)} candles for {key}")

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: Optional[int] = None
    ) -> Optional[pd.DataFrame]:
        """
        Get candlestick data

        Args:
            symbol: Trading pair
            timeframe: Timeframe
            limit: Number of candles to return (from end)

        Returns:
            DataFrame with OHLCV data
        """
        key = f"{symbol}_{timeframe}"
        df = self.data.get(key)

        if df is not None and limit:
            return df.tail(limit)

        return df

    def calculate_sma(
        self,
        symbol: str,
        timeframe: str,
        period: int,
        column: str = 'close'
    ) -> Optional[pd.Series]:
        """Calculate Simple Moving Average"""
        df = self.get_candles(symbol, timeframe)
        if df is not None and column in df.columns:
            return df[column].rolling(window=period).mean()
        return None

    def calculate_ema(
        self,
        symbol: str,
        timeframe: str,
        period: int,
        column: str = 'close'
    ) -> Optional[pd.Series]:
        """Calculate Exponential Moving Average"""
        df = self.get_candles(symbol, timeframe)
        if df is not None and column in df.columns:
            return df[column].ewm(span=period, adjust=False).mean()
        return None

    def calculate_rsi(
        self,
        symbol: str,
        timeframe: str,
        period: int = 14
    ) -> Optional[pd.Series]:
        """Calculate Relative Strength Index"""
        df = self.get_candles(symbol, timeframe)
        if df is None or 'close' not in df.columns:
            return None

        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    def calculate_bollinger_bands(
        self,
        symbol: str,
        timeframe: str,
        period: int = 20,
        std_dev: int = 2
    ) -> Optional[Dict[str, pd.Series]]:
        """Calculate Bollinger Bands"""
        df = self.get_candles(symbol, timeframe)
        if df is None or 'close' not in df.columns:
            return None

        sma = df['close'].rolling(window=period).mean()
        std = df['close'].rolling(window=period).std()

        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)

        return {
            'upper': upper,
            'middle': sma,
            'lower': lower
        }

    def calculate_macd(
        self,
        symbol: str,
        timeframe: str,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> Optional[Dict[str, pd.Series]]:
        """Calculate MACD"""
        df = self.get_candles(symbol, timeframe)
        if df is None or 'close' not in df.columns:
            return None

        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()

        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return {
            'macd': macd_line,
            'signal': signal_line,
            'histogram': histogram
        }

    def calculate_atr(
        self,
        symbol: str,
        timeframe: str,
        period: int = 14
    ) -> Optional[pd.Series]:
        """Calculate Average True Range"""
        df = self.get_candles(symbol, timeframe)
        if df is None:
            return None

        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())

        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()

        return atr
