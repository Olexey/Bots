"""
Market Data Collector
Collects and manages real-time market data from exchanges
"""

import asyncio
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Callable
from collections import deque
from datetime import datetime
from loguru import logger

from exchange.bybit_v5 import BybitV5Client, MarketDataStream


class OrderBookSnapshot:
    """Order book snapshot data"""

    def __init__(self, symbol: str, timestamp: datetime):
        self.symbol = symbol
        self.timestamp = timestamp
        self.bids: List[tuple] = []  # [(price, size), ...]
        self.asks: List[tuple] = []  # [(price, size), ...]

    def get_mid_price(self) -> Optional[float]:
        """Get mid price (average of best bid and ask)"""
        if self.bids and self.asks:
            best_bid = float(self.bids[0][0])
            best_ask = float(self.asks[0][0])
            return (best_bid + best_ask) / 2
        return None

    def get_spread(self) -> Optional[float]:
        """Get bid-ask spread"""
        if self.bids and self.asks:
            best_bid = float(self.bids[0][0])
            best_ask = float(self.asks[0][0])
            return best_ask - best_bid
        return None

    def get_spread_bps(self) -> Optional[float]:
        """Get spread in basis points"""
        spread = self.get_spread()
        mid_price = self.get_mid_price()
        if spread and mid_price:
            return (spread / mid_price) * 10000
        return None

    def get_liquidity(self, depth: int = 5) -> Dict[str, float]:
        """
        Get liquidity at specified depth

        Args:
            depth: Number of levels to consider

        Returns:
            Dictionary with bid/ask liquidity
        """
        bid_liquidity = sum(float(size) for _, size in self.bids[:depth])
        ask_liquidity = sum(float(size) for _, size in self.asks[:depth])

        return {
            'bid_liquidity': bid_liquidity,
            'ask_liquidity': ask_liquidity,
            'total_liquidity': bid_liquidity + ask_liquidity,
            'liquidity_imbalance': (bid_liquidity - ask_liquidity) / (bid_liquidity + ask_liquidity) if (bid_liquidity + ask_liquidity) > 0 else 0
        }


class TradeData:
    """Trade data"""

    def __init__(self, symbol: str, timestamp: datetime, price: float, size: float, side: str):
        self.symbol = symbol
        self.timestamp = timestamp
        self.price = price
        self.size = size
        self.side = side  # Buy or Sell


class MarketDataCollector:
    """
    Collects and manages real-time market data
    """

    def __init__(
        self,
        client: BybitV5Client,
        symbols: List[str],
        orderbook_depth: int = 20,
        max_trades: int = 1000,
        demo: bool = True
    ):
        """
        Initialize Market Data Collector

        Args:
            client: Bybit V5 client
            symbols: List of symbols to track
            orderbook_depth: Order book depth to maintain
            max_trades: Maximum number of trades to store
            demo: Demo mode flag
        """
        self.client = client
        self.symbols = symbols
        self.orderbook_depth = orderbook_depth
        self.max_trades = max_trades

        # Data storage
        self.orderbooks: Dict[str, OrderBookSnapshot] = {}
        self.trades: Dict[str, deque] = {symbol: deque(maxlen=max_trades) for symbol in symbols}
        self.tickers: Dict[str, Dict] = {}
        self.candles: Dict[str, pd.DataFrame] = {}

        # WebSocket stream
        self.stream = MarketDataStream(demo=demo)

        # Callbacks
        self.orderbook_callbacks: List[Callable] = []
        self.trade_callbacks: List[Callable] = []

        logger.info(f"Initialized Market Data Collector for {len(symbols)} symbols")

    async def start(self):
        """Start collecting market data"""
        try:
            # Connect to WebSocket
            await self.stream.connect()

            # Subscribe to order books
            for symbol in self.symbols:
                await self.stream.subscribe_orderbook(
                    symbol,
                    self.orderbook_depth,
                    self._handle_orderbook
                )

                await self.stream.subscribe_trades(
                    symbol,
                    self._handle_trade
                )

                await self.stream.subscribe_ticker(
                    symbol,
                    self._handle_ticker
                )

            logger.info("Market data collection started")

            # Start listening
            await self.stream.listen()

        except Exception as e:
            logger.error(f"Error starting market data collection: {str(e)}")
            raise

    async def stop(self):
        """Stop collecting market data"""
        await self.stream.close()
        logger.info("Market data collection stopped")

    async def _handle_orderbook(self, data: Dict):
        """Handle order book updates"""
        try:
            topic = data.get('topic', '')
            symbol = topic.split('.')[-1]

            if 'data' in data:
                orderbook_data = data['data']

                # Create snapshot
                snapshot = OrderBookSnapshot(symbol, datetime.now())
                snapshot.bids = [(item[0], item[1]) for item in orderbook_data.get('b', [])]
                snapshot.asks = [(item[0], item[1]) for item in orderbook_data.get('a', [])]

                # Store snapshot
                self.orderbooks[symbol] = snapshot

                # Call registered callbacks
                for callback in self.orderbook_callbacks:
                    await callback(symbol, snapshot)

        except Exception as e:
            logger.error(f"Error handling orderbook: {str(e)}")

    async def _handle_trade(self, data: Dict):
        """Handle trade updates"""
        try:
            topic = data.get('topic', '')
            symbol = topic.split('.')[-1]

            if 'data' in data:
                for trade_data in data['data']:
                    trade = TradeData(
                        symbol=symbol,
                        timestamp=datetime.fromtimestamp(int(trade_data.get('T', 0)) / 1000),
                        price=float(trade_data.get('p', 0)),
                        size=float(trade_data.get('v', 0)),
                        side=trade_data.get('S', 'Buy')
                    )

                    # Store trade
                    self.trades[symbol].append(trade)

                    # Call registered callbacks
                    for callback in self.trade_callbacks:
                        await callback(symbol, trade)

        except Exception as e:
            logger.error(f"Error handling trade: {str(e)}")

    async def _handle_ticker(self, data: Dict):
        """Handle ticker updates"""
        try:
            topic = data.get('topic', '')
            symbol = topic.split('.')[-1]

            if 'data' in data:
                self.tickers[symbol] = data['data']

        except Exception as e:
            logger.error(f"Error handling ticker: {str(e)}")

    def get_orderbook(self, symbol: str) -> Optional[OrderBookSnapshot]:
        """Get current order book snapshot"""
        return self.orderbooks.get(symbol)

    def get_recent_trades(self, symbol: str, limit: int = 100) -> List[TradeData]:
        """Get recent trades"""
        if symbol in self.trades:
            trades = list(self.trades[symbol])
            return trades[-limit:]
        return []

    def get_ticker(self, symbol: str) -> Optional[Dict]:
        """Get current ticker"""
        return self.tickers.get(symbol)

    def get_vwap(self, symbol: str, lookback: int = 100) -> Optional[float]:
        """
        Calculate Volume Weighted Average Price

        Args:
            symbol: Trading pair
            lookback: Number of recent trades to consider

        Returns:
            VWAP value
        """
        trades = self.get_recent_trades(symbol, lookback)
        if not trades:
            return None

        total_volume = sum(trade.size for trade in trades)
        if total_volume == 0:
            return None

        vwap = sum(trade.price * trade.size for trade in trades) / total_volume
        return vwap

    def get_trade_flow(self, symbol: str, lookback: int = 100) -> Dict[str, float]:
        """
        Calculate trade flow (buy vs sell pressure)

        Args:
            symbol: Trading pair
            lookback: Number of recent trades to consider

        Returns:
            Dictionary with buy/sell volumes and imbalance
        """
        trades = self.get_recent_trades(symbol, lookback)
        if not trades:
            return {'buy_volume': 0, 'sell_volume': 0, 'imbalance': 0}

        buy_volume = sum(trade.size for trade in trades if trade.side == 'Buy')
        sell_volume = sum(trade.size for trade in trades if trade.side == 'Sell')
        total_volume = buy_volume + sell_volume

        imbalance = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0

        return {
            'buy_volume': buy_volume,
            'sell_volume': sell_volume,
            'total_volume': total_volume,
            'imbalance': imbalance
        }

    def register_orderbook_callback(self, callback: Callable):
        """Register callback for order book updates"""
        self.orderbook_callbacks.append(callback)

    def register_trade_callback(self, callback: Callable):
        """Register callback for trade updates"""
        self.trade_callbacks.append(callback)

    async def fetch_historical_candles(
        self,
        symbol: str,
        interval: str,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Fetch historical candlestick data

        Args:
            symbol: Trading pair
            interval: Timeframe
            limit: Number of candles

        Returns:
            DataFrame with OHLCV data
        """
        try:
            response = self.client.get_kline(symbol, interval, limit)

            if response.get('retCode') == 0:
                candles = response['result'].get('list', [])

                # Convert to DataFrame
                df = pd.DataFrame(candles, columns=[
                    'timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover'
                ])

                # Convert types
                df['timestamp'] = pd.to_datetime(df['timestamp'].astype(int), unit='ms')
                df[['open', 'high', 'low', 'close', 'volume']] = df[['open', 'high', 'low', 'close', 'volume']].astype(float)

                # Sort by timestamp
                df = df.sort_values('timestamp').reset_index(drop=True)

                # Store
                self.candles[f"{symbol}_{interval}"] = df

                logger.info(f"Fetched {len(df)} candles for {symbol} {interval}")
                return df

            else:
                logger.error(f"Failed to fetch candles: {response.get('retMsg')}")
                return pd.DataFrame()

        except Exception as e:
            logger.error(f"Error fetching candles: {str(e)}")
            return pd.DataFrame()
