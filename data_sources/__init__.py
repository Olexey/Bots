"""
Data Sources Module
Handles all data ingestion for the trading bot
"""

from .market_data import MarketDataCollector
from .news_sentiment import NewsSentimentAnalyzer
from .historical import HistoricalDataManager
from .alternative import WhaleAlertMonitor

__all__ = [
    'MarketDataCollector',
    'NewsSentimentAnalyzer',
    'HistoricalDataManager',
    'WhaleAlertMonitor'
]
