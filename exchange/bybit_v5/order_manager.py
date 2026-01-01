"""
Order Manager for Bybit V5
Handles order placement, cancellation, and tracking
"""

from typing import Dict, List, Optional, Any
from enum import Enum
from dataclasses import dataclass
from datetime import datetime
from loguru import logger

from .client import BybitV5Client


class OrderSide(Enum):
    """Order side enum"""
    BUY = "Buy"
    SELL = "Sell"


class OrderType(Enum):
    """Order type enum"""
    MARKET = "Market"
    LIMIT = "Limit"


class OrderStatus(Enum):
    """Order status enum"""
    NEW = "New"
    PARTIALLY_FILLED = "PartiallyFilled"
    FILLED = "Filled"
    CANCELLED = "Cancelled"
    REJECTED = "Rejected"


@dataclass
class Order:
    """Order data class"""
    symbol: str
    side: OrderSide
    order_type: OrderType
    qty: float
    price: Optional[float] = None
    order_id: Optional[str] = None
    order_link_id: Optional[str] = None
    status: Optional[OrderStatus] = None
    filled_qty: float = 0.0
    avg_price: float = 0.0
    created_time: Optional[datetime] = None
    updated_time: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'symbol': self.symbol,
            'side': self.side.value,
            'orderType': self.order_type.value,
            'qty': self.qty,
            'price': self.price,
            'orderId': self.order_id,
            'orderLinkId': self.order_link_id,
            'status': self.status.value if self.status else None,
            'filledQty': self.filled_qty,
            'avgPrice': self.avg_price,
            'createdTime': self.created_time.isoformat() if self.created_time else None,
            'updatedTime': self.updated_time.isoformat() if self.updated_time else None
        }


class OrderManager:
    """
    Order Manager for handling trading operations
    """

    def __init__(self, client: BybitV5Client, category: str = "linear"):
        """
        Initialize Order Manager

        Args:
            client: BybitV5Client instance
            category: Product category (linear, inverse, spot)
        """
        self.client = client
        self.category = category
        self.active_orders: Dict[str, Order] = {}
        self.order_history: List[Order] = []

        logger.info(f"Initialized Order Manager for category: {category}")

    def create_market_order(
        self,
        symbol: str,
        side: OrderSide,
        qty: float,
        reduce_only: bool = False,
        **kwargs
    ) -> Optional[Order]:
        """
        Create a market order

        Args:
            symbol: Trading pair
            side: Order side (BUY/SELL)
            qty: Order quantity
            reduce_only: Reduce only flag
            **kwargs: Additional parameters

        Returns:
            Order object if successful
        """
        try:
            # Prepare order
            order = Order(
                symbol=symbol,
                side=side,
                order_type=OrderType.MARKET,
                qty=qty
            )

            # Place order
            params = {
                "reduceOnly": reduce_only
            }
            params.update(kwargs)

            response = self.client.place_order(
                symbol=symbol,
                side=side.value,
                order_type=OrderType.MARKET.value,
                qty=qty,
                category=self.category,
                **params
            )

            # Update order with response
            if response.get('retCode') == 0:
                result = response['result']
                order.order_id = result.get('orderId')
                order.order_link_id = result.get('orderLinkId')
                order.created_time = datetime.now()

                # Store order
                if order.order_id:
                    self.active_orders[order.order_id] = order

                logger.info(f"Market order created: {order.order_id} - {side.value} {qty} {symbol}")
                return order
            else:
                logger.error(f"Failed to create market order: {response.get('retMsg')}")
                return None

        except Exception as e:
            logger.error(f"Error creating market order: {str(e)}")
            return None

    def create_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        qty: float,
        price: float,
        time_in_force: str = "GTC",
        post_only: bool = False,
        reduce_only: bool = False,
        **kwargs
    ) -> Optional[Order]:
        """
        Create a limit order

        Args:
            symbol: Trading pair
            side: Order side (BUY/SELL)
            qty: Order quantity
            price: Order price
            time_in_force: Time in force (GTC, IOC, FOK, PostOnly)
            post_only: Post only flag
            reduce_only: Reduce only flag
            **kwargs: Additional parameters

        Returns:
            Order object if successful
        """
        try:
            # Prepare order
            order = Order(
                symbol=symbol,
                side=side,
                order_type=OrderType.LIMIT,
                qty=qty,
                price=price
            )

            # Prepare parameters
            if post_only:
                time_in_force = "PostOnly"

            params = {
                "timeInForce": time_in_force,
                "reduceOnly": reduce_only
            }
            params.update(kwargs)

            # Place order
            response = self.client.place_order(
                symbol=symbol,
                side=side.value,
                order_type=OrderType.LIMIT.value,
                qty=qty,
                price=price,
                time_in_force=time_in_force,
                category=self.category,
                **params
            )

            # Update order with response
            if response.get('retCode') == 0:
                result = response['result']
                order.order_id = result.get('orderId')
                order.order_link_id = result.get('orderLinkId')
                order.created_time = datetime.now()

                # Store order
                if order.order_id:
                    self.active_orders[order.order_id] = order

                logger.info(f"Limit order created: {order.order_id} - {side.value} {qty} {symbol} @ {price}")
                return order
            else:
                logger.error(f"Failed to create limit order: {response.get('retMsg')}")
                return None

        except Exception as e:
            logger.error(f"Error creating limit order: {str(e)}")
            return None

    def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel an order

        Args:
            order_id: Order ID
            symbol: Trading pair

        Returns:
            True if successful
        """
        try:
            response = self.client.cancel_order(
                symbol=symbol,
                order_id=order_id,
                category=self.category
            )

            if response.get('retCode') == 0:
                # Remove from active orders
                if order_id in self.active_orders:
                    order = self.active_orders.pop(order_id)
                    order.status = OrderStatus.CANCELLED
                    order.updated_time = datetime.now()
                    self.order_history.append(order)

                logger.info(f"Order cancelled: {order_id}")
                return True
            else:
                logger.error(f"Failed to cancel order: {response.get('retMsg')}")
                return False

        except Exception as e:
            logger.error(f"Error cancelling order: {str(e)}")
            return False

    def cancel_all_orders(self, symbol: Optional[str] = None) -> int:
        """
        Cancel all open orders

        Args:
            symbol: Trading pair (optional, cancel all if not specified)

        Returns:
            Number of cancelled orders
        """
        cancelled_count = 0

        try:
            # Get active orders to cancel
            orders_to_cancel = [
                order for order in self.active_orders.values()
                if symbol is None or order.symbol == symbol
            ]

            for order in orders_to_cancel:
                if self.cancel_order(order.order_id, order.symbol):
                    cancelled_count += 1

            logger.info(f"Cancelled {cancelled_count} orders")
            return cancelled_count

        except Exception as e:
            logger.error(f"Error cancelling all orders: {str(e)}")
            return cancelled_count

    def update_orders(self) -> List[Order]:
        """
        Update status of all active orders

        Returns:
            List of updated orders
        """
        try:
            # Get open orders from exchange
            response = self.client.get_open_orders(category=self.category)

            if response.get('retCode') != 0:
                logger.error(f"Failed to get open orders: {response.get('retMsg')}")
                return []

            # Parse response
            open_orders = response['result'].get('list', [])
            open_order_ids = set()

            # Update existing orders
            for order_data in open_orders:
                order_id = order_data.get('orderId')
                open_order_ids.add(order_id)

                if order_id in self.active_orders:
                    order = self.active_orders[order_id]
                    order.status = OrderStatus[order_data.get('orderStatus', 'NEW').upper().replace(' ', '_')]
                    order.filled_qty = float(order_data.get('cumExecQty', 0))
                    order.avg_price = float(order_data.get('avgPrice', 0))
                    order.updated_time = datetime.now()

            # Move filled/cancelled orders to history
            completed_orders = []
            for order_id, order in list(self.active_orders.items()):
                if order_id not in open_order_ids:
                    completed_orders.append(order)
                    order.status = OrderStatus.FILLED
                    order.updated_time = datetime.now()
                    self.order_history.append(order)
                    del self.active_orders[order_id]

            if completed_orders:
                logger.info(f"Moved {len(completed_orders)} orders to history")

            return list(self.active_orders.values())

        except Exception as e:
            logger.error(f"Error updating orders: {str(e)}")
            return []

    def get_active_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """
        Get active orders

        Args:
            symbol: Trading pair (optional)

        Returns:
            List of active orders
        """
        if symbol:
            return [order for order in self.active_orders.values() if order.symbol == symbol]
        return list(self.active_orders.values())

    def get_order_history(self, symbol: Optional[str] = None, limit: int = 100) -> List[Order]:
        """
        Get order history

        Args:
            symbol: Trading pair (optional)
            limit: Maximum number of orders to return

        Returns:
            List of historical orders
        """
        history = self.order_history
        if symbol:
            history = [order for order in history if order.symbol == symbol]

        return history[-limit:]

    def get_order_by_id(self, order_id: str) -> Optional[Order]:
        """
        Get order by ID

        Args:
            order_id: Order ID

        Returns:
            Order object if found
        """
        # Check active orders
        if order_id in self.active_orders:
            return self.active_orders[order_id]

        # Check history
        for order in self.order_history:
            if order.order_id == order_id:
                return order

        return None

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get order statistics

        Returns:
            Dictionary with statistics
        """
        total_orders = len(self.active_orders) + len(self.order_history)
        filled_orders = len([o for o in self.order_history if o.status == OrderStatus.FILLED])
        cancelled_orders = len([o for o in self.order_history if o.status == OrderStatus.CANCELLED])

        stats = {
            'total_orders': total_orders,
            'active_orders': len(self.active_orders),
            'filled_orders': filled_orders,
            'cancelled_orders': cancelled_orders,
            'fill_rate': filled_orders / total_orders if total_orders > 0 else 0
        }

        return stats
