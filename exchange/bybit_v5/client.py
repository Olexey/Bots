"""
Bybit V5 API Client
Handles authentication and API requests to Bybit V5
"""

import hashlib
import hmac
import time
from typing import Dict, Any, Optional
import requests
from loguru import logger


class BybitV5Client:
    """
    Bybit V5 API Client for REST API operations
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        demo: bool = True,
        recv_window: int = 5000
    ):
        """
        Initialize Bybit V5 Client

        Args:
            api_key: API key
            api_secret: API secret
            demo: Use demo/testnet environment
            recv_window: Receiving window for requests (ms)
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.recv_window = recv_window

        # Set base URL based on environment
        if demo:
            self.base_url = "https://api-testnet.bybit.com"
            logger.info("Initialized Bybit V5 Client in DEMO mode")
        else:
            self.base_url = "https://api.bybit.com"
            logger.info("Initialized Bybit V5 Client in PRODUCTION mode")

        self.session = requests.Session()

    def _generate_signature(self, timestamp: int, params_str: str) -> str:
        """
        Generate HMAC SHA256 signature for API requests

        Args:
            timestamp: Current timestamp in milliseconds
            params_str: String of parameters

        Returns:
            Signature string
        """
        param_str = f"{timestamp}{self.api_key}{self.recv_window}{params_str}"
        signature = hmac.new(
            bytes(self.api_secret, "utf-8"),
            param_str.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()
        return signature

    def _prepare_headers(self, params: str = "") -> Dict[str, str]:
        """
        Prepare headers for authenticated requests

        Args:
            params: Request parameters as string

        Returns:
            Headers dictionary
        """
        timestamp = int(time.time() * 1000)
        signature = self._generate_signature(timestamp, params)

        headers = {
            "X-BAPI-API-KEY": self.api_key,
            "X-BAPI-SIGN": signature,
            "X-BAPI-SIGN-TYPE": "2",
            "X-BAPI-TIMESTAMP": str(timestamp),
            "X-BAPI-RECV-WINDOW": str(self.recv_window),
            "Content-Type": "application/json"
        }
        return headers

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        signed: bool = True
    ) -> Dict[str, Any]:
        """
        Make HTTP request to Bybit API

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint
            params: Request parameters
            signed: Whether request requires authentication

        Returns:
            Response data
        """
        url = f"{self.base_url}{endpoint}"
        params = params or {}

        try:
            if signed:
                # Prepare parameters string for signature
                if method == "GET":
                    params_str = "&".join([f"{k}={v}" for k, v in sorted(params.items())])
                else:
                    import json
                    params_str = json.dumps(params) if params else ""

                headers = self._prepare_headers(params_str)

                if method == "GET":
                    response = self.session.get(url, params=params, headers=headers)
                elif method == "POST":
                    response = self.session.post(url, json=params, headers=headers)
                else:
                    raise ValueError(f"Unsupported method: {method}")
            else:
                # Public endpoint
                if method == "GET":
                    response = self.session.get(url, params=params)
                else:
                    response = self.session.post(url, json=params)

            response.raise_for_status()
            data = response.json()

            # Check Bybit API response
            if data.get("retCode") != 0:
                logger.error(f"Bybit API error: {data.get('retMsg')}")
                raise Exception(f"Bybit API error: {data.get('retMsg')}")

            return data

        except Exception as e:
            logger.error(f"Request failed: {str(e)}")
            raise

    # ============================================
    # Market Data Endpoints
    # ============================================

    def get_kline(
        self,
        symbol: str,
        interval: str,
        limit: int = 200,
        category: str = "linear"
    ) -> Dict[str, Any]:
        """
        Get candlestick data

        Args:
            symbol: Trading pair (e.g., "BTCUSDT")
            interval: Timeframe (1, 3, 5, 15, 30, 60, 120, 240, 360, 720, D, W, M)
            limit: Number of candles (max 1000)
            category: Product type (linear, inverse, spot)

        Returns:
            Kline data
        """
        endpoint = "/v5/market/kline"
        params = {
            "category": category,
            "symbol": symbol,
            "interval": interval,
            "limit": limit
        }
        return self._request("GET", endpoint, params, signed=False)

    def get_orderbook(
        self,
        symbol: str,
        limit: int = 25,
        category: str = "linear"
    ) -> Dict[str, Any]:
        """
        Get order book data

        Args:
            symbol: Trading pair
            limit: Depth (1, 25, 50, 100, 200, 500)
            category: Product type

        Returns:
            Order book data
        """
        endpoint = "/v5/market/orderbook"
        params = {
            "category": category,
            "symbol": symbol,
            "limit": limit
        }
        return self._request("GET", endpoint, params, signed=False)

    def get_tickers(
        self,
        symbol: str,
        category: str = "linear"
    ) -> Dict[str, Any]:
        """
        Get latest ticker information

        Args:
            symbol: Trading pair
            category: Product type

        Returns:
            Ticker data
        """
        endpoint = "/v5/market/tickers"
        params = {
            "category": category,
            "symbol": symbol
        }
        return self._request("GET", endpoint, params, signed=False)

    def get_recent_trades(
        self,
        symbol: str,
        limit: int = 60,
        category: str = "linear"
    ) -> Dict[str, Any]:
        """
        Get recent trades

        Args:
            symbol: Trading pair
            limit: Number of trades (max 1000)
            category: Product type

        Returns:
            Recent trades data
        """
        endpoint = "/v5/market/recent-trade"
        params = {
            "category": category,
            "symbol": symbol,
            "limit": limit
        }
        return self._request("GET", endpoint, params, signed=False)

    # ============================================
    # Trading Endpoints
    # ============================================

    def place_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        qty: float,
        price: Optional[float] = None,
        time_in_force: str = "GTC",
        category: str = "linear",
        position_idx: int = 0,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Place a new order

        Args:
            symbol: Trading pair
            side: Buy or Sell
            order_type: Market, Limit
            qty: Order quantity
            price: Order price (required for Limit orders)
            time_in_force: GTC, IOC, FOK, PostOnly
            category: Product type
            position_idx: Position index (0: one-way, 1: buy hedge, 2: sell hedge)
            **kwargs: Additional parameters

        Returns:
            Order response
        """
        endpoint = "/v5/order/create"
        params = {
            "category": category,
            "symbol": symbol,
            "side": side,
            "orderType": order_type,
            "qty": str(qty),
            "timeInForce": time_in_force,
            "positionIdx": position_idx
        }

        if price is not None:
            params["price"] = str(price)

        # Add additional parameters
        params.update(kwargs)

        logger.info(f"Placing {side} order: {symbol} {qty} @ {price}")
        return self._request("POST", endpoint, params, signed=True)

    def cancel_order(
        self,
        symbol: str,
        order_id: Optional[str] = None,
        order_link_id: Optional[str] = None,
        category: str = "linear"
    ) -> Dict[str, Any]:
        """
        Cancel an order

        Args:
            symbol: Trading pair
            order_id: Order ID
            order_link_id: User customized order ID
            category: Product type

        Returns:
            Cancel response
        """
        endpoint = "/v5/order/cancel"
        params = {
            "category": category,
            "symbol": symbol
        }

        if order_id:
            params["orderId"] = order_id
        elif order_link_id:
            params["orderLinkId"] = order_link_id
        else:
            raise ValueError("Either order_id or order_link_id must be provided")

        logger.info(f"Cancelling order: {order_id or order_link_id}")
        return self._request("POST", endpoint, params, signed=True)

    def get_open_orders(
        self,
        symbol: Optional[str] = None,
        category: str = "linear",
        limit: int = 50
    ) -> Dict[str, Any]:
        """
        Get open orders

        Args:
            symbol: Trading pair (optional)
            category: Product type
            limit: Number of orders (max 50)

        Returns:
            Open orders data
        """
        endpoint = "/v5/order/realtime"
        params = {
            "category": category,
            "limit": limit
        }

        if symbol:
            params["symbol"] = symbol

        return self._request("GET", endpoint, params, signed=True)

    # ============================================
    # Account Endpoints
    # ============================================

    def get_wallet_balance(
        self,
        account_type: str = "UNIFIED"
    ) -> Dict[str, Any]:
        """
        Get wallet balance

        Args:
            account_type: Account type (UNIFIED, CONTRACT, SPOT)

        Returns:
            Wallet balance data
        """
        endpoint = "/v5/account/wallet-balance"
        params = {
            "accountType": account_type
        }
        return self._request("GET", endpoint, params, signed=True)

    def get_positions(
        self,
        symbol: Optional[str] = None,
        category: str = "linear",
        settle_coin: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get position information

        Args:
            symbol: Trading pair (optional)
            category: Product type
            settle_coin: Settle coin (optional)

        Returns:
            Position data
        """
        endpoint = "/v5/position/list"
        params = {
            "category": category
        }

        if symbol:
            params["symbol"] = symbol
        if settle_coin:
            params["settleCoin"] = settle_coin

        return self._request("GET", endpoint, params, signed=True)

    def set_leverage(
        self,
        symbol: str,
        buy_leverage: str,
        sell_leverage: str,
        category: str = "linear"
    ) -> Dict[str, Any]:
        """
        Set leverage

        Args:
            symbol: Trading pair
            buy_leverage: Leverage for buy side
            sell_leverage: Leverage for sell side
            category: Product type

        Returns:
            Response data
        """
        endpoint = "/v5/position/set-leverage"
        params = {
            "category": category,
            "symbol": symbol,
            "buyLeverage": buy_leverage,
            "sellLeverage": sell_leverage
        }

        logger.info(f"Setting leverage for {symbol}: Buy={buy_leverage}, Sell={sell_leverage}")
        return self._request("POST", endpoint, params, signed=True)

    def close(self):
        """Close the session"""
        self.session.close()
        logger.info("Bybit V5 Client closed")
