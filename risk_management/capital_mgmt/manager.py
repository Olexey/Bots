"""
Capital Manager
Manages position sizing and capital allocation
"""

from typing import Dict, Optional
from loguru import logger


class CapitalManager:
    """
    Manages capital allocation and position sizing
    """

    def __init__(
        self,
        initial_capital: float,
        max_position_size: float = 0.02,
        max_total_exposure: float = 0.10,
        risk_per_trade: float = 0.01,
        max_daily_loss: float = 0.05,
        max_drawdown: float = 0.15
    ):
        """
        Initialize Capital Manager

        Args:
            initial_capital: Initial capital in USDT
            max_position_size: Maximum position size as fraction of capital
            max_total_exposure: Maximum total exposure
            risk_per_trade: Risk per trade as fraction of capital
            max_daily_loss: Maximum daily loss threshold
            max_drawdown: Maximum drawdown threshold
        """
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.max_position_size = max_position_size
        self.max_total_exposure = max_total_exposure
        self.risk_per_trade = risk_per_trade
        self.max_daily_loss = max_daily_loss
        self.max_drawdown = max_drawdown

        # Tracking
        self.daily_pnl = 0.0
        self.peak_capital = initial_capital
        self.total_exposure = 0.0

        logger.info(
            f"Initialized Capital Manager with ${initial_capital:,.2f} "
            f"(max position: {max_position_size:.2%}, "
            f"max exposure: {max_total_exposure:.2%})"
        )

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        stop_price: float,
        confidence: float = 1.0
    ) -> float:
        """
        Calculate position size based on risk management

        Args:
            symbol: Trading pair
            entry_price: Entry price
            stop_price: Stop loss price
            confidence: Trading signal confidence (0-1)

        Returns:
            Position size in base currency
        """
        # Calculate risk per unit
        risk_per_unit = abs(entry_price - stop_price)

        # Calculate maximum capital at risk
        max_risk_capital = self.current_capital * self.risk_per_trade * confidence

        # Calculate position size based on risk
        position_size_risk = max_risk_capital / risk_per_unit

        # Calculate position size based on max position size
        max_position_value = self.current_capital * self.max_position_size
        position_size_max = max_position_value / entry_price

        # Take the smaller of the two
        position_size = min(position_size_risk, position_size_max)

        # Check total exposure
        position_value = position_size * entry_price
        if self.total_exposure + position_value > self.current_capital * self.max_total_exposure:
            # Reduce position size to stay within exposure limit
            available_exposure = (self.current_capital * self.max_total_exposure) - self.total_exposure
            position_size = available_exposure / entry_price

        logger.info(
            f"Calculated position size for {symbol}: "
            f"{position_size:.4f} units (${position_size * entry_price:,.2f})"
        )

        return max(position_size, 0)

    def can_open_position(self) -> bool:
        """
        Check if new position can be opened

        Returns:
            True if position can be opened
        """
        # Check daily loss limit
        if self.daily_pnl < -self.current_capital * self.max_daily_loss:
            logger.warning(f"Daily loss limit reached: ${self.daily_pnl:,.2f}")
            return False

        # Check drawdown limit
        current_drawdown = (self.peak_capital - self.current_capital) / self.peak_capital
        if current_drawdown > self.max_drawdown:
            logger.warning(f"Max drawdown exceeded: {current_drawdown:.2%}")
            return False

        # Check total exposure
        if self.total_exposure >= self.current_capital * self.max_total_exposure:
            logger.warning(f"Max exposure reached: ${self.total_exposure:,.2f}")
            return False

        return True

    def update_capital(self, new_capital: float):
        """
        Update current capital

        Args:
            new_capital: New capital value
        """
        pnl = new_capital - self.current_capital
        self.daily_pnl += pnl
        self.current_capital = new_capital

        # Update peak capital
        if new_capital > self.peak_capital:
            self.peak_capital = new_capital

        logger.debug(f"Capital updated: ${new_capital:,.2f} (PnL: ${pnl:+,.2f})")

    def update_exposure(self, exposure: float):
        """
        Update total exposure

        Args:
            exposure: Total exposure value
        """
        self.total_exposure = exposure

    def add_exposure(self, amount: float):
        """Add to total exposure"""
        self.total_exposure += amount

    def remove_exposure(self, amount: float):
        """Remove from total exposure"""
        self.total_exposure = max(0, self.total_exposure - amount)

    def reset_daily_pnl(self):
        """Reset daily PnL (call at end of day)"""
        logger.info(f"Daily PnL reset: ${self.daily_pnl:+,.2f}")
        self.daily_pnl = 0.0

    def get_risk_metrics(self) -> Dict[str, float]:
        """
        Get current risk metrics

        Returns:
            Dictionary with risk metrics
        """
        current_drawdown = (self.peak_capital - self.current_capital) / self.peak_capital
        total_return = (self.current_capital - self.initial_capital) / self.initial_capital
        exposure_ratio = self.total_exposure / self.current_capital

        return {
            'current_capital': self.current_capital,
            'initial_capital': self.initial_capital,
            'peak_capital': self.peak_capital,
            'total_return': total_return,
            'daily_pnl': self.daily_pnl,
            'daily_return': self.daily_pnl / self.current_capital,
            'current_drawdown': current_drawdown,
            'total_exposure': self.total_exposure,
            'exposure_ratio': exposure_ratio,
            'available_capital': self.current_capital - self.total_exposure
        }

    def check_risk_limits(self) -> Dict[str, bool]:
        """
        Check all risk limits

        Returns:
            Dictionary with limit check results
        """
        metrics = self.get_risk_metrics()

        return {
            'within_daily_loss_limit': metrics['daily_pnl'] >= -self.current_capital * self.max_daily_loss,
            'within_drawdown_limit': metrics['current_drawdown'] <= self.max_drawdown,
            'within_exposure_limit': metrics['exposure_ratio'] <= self.max_total_exposure,
            'can_trade': self.can_open_position()
        }
