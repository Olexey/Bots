"""
Bybit V5 Market Data WebSocket Stream
Real-time market data streaming
"""

import json
import asyncio
import websockets
from typing import Callable, List, Optional
from loguru import logger


class MarketDataStream:
    """
    WebSocket client for real-time market data from Bybit V5
    """

    def __init__(self, demo: bool = True):
        """
        Initialize Market Data Stream

        Args:
            demo: Use demo/testnet environment
        """
        if demo:
            self.ws_url = "wss://stream-testnet.bybit.com/v5/public/linear"
            logger.info("Initialized Market Data Stream in DEMO mode")
        else:
            self.ws_url = "wss://stream.bybit.com/v5/public/linear"
            logger.info("Initialized Market Data Stream in PRODUCTION mode")

        self.websocket = None
        self.subscriptions = []
        self.callbacks = {}
        self.running = False

    async def connect(self):
        """Establish WebSocket connection"""
        try:
            self.websocket = await websockets.connect(self.ws_url)
            self.running = True
            logger.info(f"Connected to Bybit WebSocket: {self.ws_url}")
        except Exception as e:
            logger.error(f"Failed to connect: {str(e)}")
            raise

    async def subscribe(self, topic: str, callback: Callable):
        """
        Subscribe to a topic

        Args:
            topic: Topic to subscribe (e.g., "orderbook.50.BTCUSDT")
            callback: Callback function to handle messages
        """
        if topic not in self.subscriptions:
            subscribe_msg = {
                "op": "subscribe",
                "args": [topic]
            }

            await self.websocket.send(json.dumps(subscribe_msg))
            self.subscriptions.append(topic)
            self.callbacks[topic] = callback
            logger.info(f"Subscribed to: {topic}")

    async def unsubscribe(self, topic: str):
        """
        Unsubscribe from a topic

        Args:
            topic: Topic to unsubscribe
        """
        if topic in self.subscriptions:
            unsubscribe_msg = {
                "op": "unsubscribe",
                "args": [topic]
            }

            await self.websocket.send(json.dumps(unsubscribe_msg))
            self.subscriptions.remove(topic)
            if topic in self.callbacks:
                del self.callbacks[topic]
            logger.info(f"Unsubscribed from: {topic}")

    async def _handle_message(self, message: str):
        """
        Handle incoming WebSocket messages

        Args:
            message: Raw message from WebSocket
        """
        try:
            data = json.loads(message)

            # Handle subscription responses
            if data.get("op") == "subscribe":
                if data.get("success"):
                    logger.info(f"Subscription confirmed: {data.get('conn_id')}")
                else:
                    logger.error(f"Subscription failed: {data}")
                return

            # Handle pings
            if data.get("op") == "ping":
                pong_msg = {"op": "pong"}
                await self.websocket.send(json.dumps(pong_msg))
                return

            # Handle data messages
            if "topic" in data:
                topic = data["topic"]

                # Find matching callback
                for subscribed_topic, callback in self.callbacks.items():
                    if subscribed_topic in topic or topic.startswith(subscribed_topic.split(".")[0]):
                        await callback(data)
                        break

        except Exception as e:
            logger.error(f"Error handling message: {str(e)}")

    async def listen(self):
        """Listen for incoming messages"""
        try:
            while self.running:
                message = await self.websocket.recv()
                await self._handle_message(message)

        except websockets.exceptions.ConnectionClosed:
            logger.warning("WebSocket connection closed")
            self.running = False
        except Exception as e:
            logger.error(f"Error in listen loop: {str(e)}")
            self.running = False

    async def close(self):
        """Close WebSocket connection"""
        self.running = False
        if self.websocket:
            await self.websocket.close()
            logger.info("Market Data Stream closed")

    # ============================================
    # Convenience Methods for Common Subscriptions
    # ============================================

    async def subscribe_orderbook(self, symbol: str, depth: int, callback: Callable):
        """
        Subscribe to order book

        Args:
            symbol: Trading pair (e.g., "BTCUSDT")
            depth: Order book depth (1, 50, 200, 500)
            callback: Callback function
        """
        topic = f"orderbook.{depth}.{symbol}"
        await self.subscribe(topic, callback)

    async def subscribe_trades(self, symbol: str, callback: Callable):
        """
        Subscribe to public trades

        Args:
            symbol: Trading pair
            callback: Callback function
        """
        topic = f"publicTrade.{symbol}"
        await self.subscribe(topic, callback)

    async def subscribe_kline(self, symbol: str, interval: str, callback: Callable):
        """
        Subscribe to candlestick data

        Args:
            symbol: Trading pair
            interval: Timeframe (1, 3, 5, 15, 30, 60, 120, 240, 360, 720, D, W, M)
            callback: Callback function
        """
        topic = f"kline.{interval}.{symbol}"
        await self.subscribe(topic, callback)

    async def subscribe_ticker(self, symbol: str, callback: Callable):
        """
        Subscribe to ticker data

        Args:
            symbol: Trading pair
            callback: Callback function
        """
        topic = f"tickers.{symbol}"
        await self.subscribe(topic, callback)

    async def subscribe_liquidation(self, symbol: str, callback: Callable):
        """
        Subscribe to liquidation data

        Args:
            symbol: Trading pair
            callback: Callback function
        """
        topic = f"liquidation.{symbol}"
        await self.subscribe(topic, callback)


# Example usage
async def example_orderbook_callback(data):
    """Example callback for order book data"""
    logger.info(f"Order book update: {data['topic']}")
    if 'data' in data:
        bids = data['data'].get('b', [])[:5]  # Top 5 bids
        asks = data['data'].get('a', [])[:5]  # Top 5 asks
        logger.debug(f"Bids: {bids}")
        logger.debug(f"Asks: {asks}")


async def example_trades_callback(data):
    """Example callback for trades data"""
    logger.info(f"Trade update: {data['topic']}")
    if 'data' in data:
        for trade in data['data']:
            logger.debug(f"Trade: {trade}")


async def main():
    """Example usage of Market Data Stream"""
    stream = MarketDataStream(demo=True)

    try:
        # Connect
        await stream.connect()

        # Subscribe to order book
        await stream.subscribe_orderbook("BTCUSDT", 50, example_orderbook_callback)

        # Subscribe to trades
        await stream.subscribe_trades("BTCUSDT", example_trades_callback)

        # Listen for messages
        await stream.listen()

    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        await stream.close()


if __name__ == "__main__":
    asyncio.run(main())
