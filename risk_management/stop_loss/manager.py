"""
Stop Loss Manager
Manages stop-loss and trailing stop orders
"""

from typing import Dict, Optional
from dataclasses import dataclass
from loguru import logger


@dataclass
class StopLoss:
    """Stop loss configuration"""
    symbol: str
    entry_price: float
    stop_price: float
    is_trailing: bool = False
    trailing_deviation: float = 0.005
    highest_price: Optional[float] = None  # For trailing stops


class StopLossManager:
    """
    Manages stop-loss orders for positions
    """

    def __init__(
        self,
        default_stop_percentage: float = 0.02,
        trailing_enabled: bool = True,
        trailing_deviation: float = 0.005
    ):
        """
        Initialize Stop Loss Manager

        Args:
            default_stop_percentage: Default stop loss percentage
            trailing_enabled: Enable trailing stops
            trailing_deviation: Trailing stop deviation
        """
        self.default_stop_percentage = default_stop_percentage
        self.trailing_enabled = trailing_enabled
        self.trailing_deviation = trailing_deviation

        # Active stop losses
        self.stop_losses: Dict[str, StopLoss] = {}

        logger.info(
            f"Initialized Stop Loss Manager "
            f"(default: {default_stop_percentage:.2%}, "
            f"trailing: {trailing_enabled})"
        )

    def create_stop_loss(
        self,
        symbol: str,
        entry_price: float,
        stop_percentage: Optional[float] = None,
        is_long: bool = True
    ) -> StopLoss:
        """
        Create stop loss for position

        Args:
            symbol: Trading pair
            entry_price: Entry price
            stop_percentage: Stop loss percentage (optional)
            is_long: True for long position, False for short

        Returns:
            StopLoss object
        """
        if stop_percentage is None:
            stop_percentage = self.default_stop_percentage

        # Calculate stop price
        if is_long:
            stop_price = entry_price * (1 - stop_percentage)
        else:
            stop_price = entry_price * (1 + stop_percentage)

        # Create stop loss
        stop_loss = StopLoss(
            symbol=symbol,
            entry_price=entry_price,
            stop_price=stop_price,
            is_trailing=self.trailing_enabled,
            trailing_deviation=self.trailing_deviation,
            highest_price=entry_price if is_long else entry_price
        )

        self.stop_losses[symbol] = stop_loss

        logger.info(
            f"Created stop loss for {symbol}: "
            f"Entry=${entry_price:.2f}, Stop=${stop_price:.2f} "
            f"({'trailing' if self.trailing_enabled else 'fixed'})"
        )

        return stop_loss

    def update_trailing_stop(
        self,
        symbol: str,
        current_price: float,
        is_long: bool = True
    ) -> bool:
        """
        Update trailing stop

        Args:
            symbol: Trading pair
            current_price: Current market price
            is_long: True for long position

        Returns:
            True if stop was updated
        """
        if symbol not in self.stop_losses:
            return False

        stop_loss = self.stop_losses[symbol]

        if not stop_loss.is_trailing:
            return False

        updated = False

        if is_long:
            # Update highest price
            if current_price > stop_loss.highest_price:
                stop_loss.highest_price = current_price

                # Update stop price
                new_stop = stop_loss.highest_price * (1 - stop_loss.trailing_deviation)

                if new_stop > stop_loss.stop_price:
                    stop_loss.stop_price = new_stop
                    updated = True

                    logger.debug(
                        f"Updated trailing stop for {symbol}: "
                        f"New stop=${new_stop:.2f}"
                    )
        else:
            # Short position
            if current_price < stop_loss.highest_price:
                stop_loss.highest_price = current_price

                # Update stop price
                new_stop = stop_loss.highest_price * (1 + stop_loss.trailing_deviation)

                if new_stop < stop_loss.stop_price:
                    stop_loss.stop_price = new_stop
                    updated = True

                    logger.debug(
                        f"Updated trailing stop for {symbol}: "
                        f"New stop=${new_stop:.2f}"
                    )

        return updated

    def check_stop_triggered(
        self,
        symbol: str,
        current_price: float,
        is_long: bool = True
    ) -> bool:
        """
        Check if stop loss is triggered

        Args:
            symbol: Trading pair
            current_price: Current market price
            is_long: True for long position

        Returns:
            True if stop is triggered
        """
        if symbol not in self.stop_losses:
            return False

        stop_loss = self.stop_losses[symbol]

        # Update trailing stop first
        self.update_trailing_stop(symbol, current_price, is_long)

        # Check if triggered
        if is_long:
            triggered = current_price <= stop_loss.stop_price
        else:
            triggered = current_price >= stop_loss.stop_price

        if triggered:
            logger.warning(
                f"Stop loss triggered for {symbol}: "
                f"Price=${current_price:.2f}, Stop=${stop_loss.stop_price:.2f}"
            )

        return triggered

    def remove_stop_loss(self, symbol: str):
        """Remove stop loss"""
        if symbol in self.stop_losses:
            del self.stop_losses[symbol]
            logger.info(f"Removed stop loss for {symbol}")

    def get_stop_loss(self, symbol: str) -> Optional[StopLoss]:
        """Get stop loss for symbol"""
        return self.stop_losses.get(symbol)

    def get_all_stops(self) -> Dict[str, StopLoss]:
        """Get all active stop losses"""
        return self.stop_losses.copy()
