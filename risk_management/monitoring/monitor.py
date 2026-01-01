"""
Portfolio Monitor
Real-time portfolio monitoring and alerts
"""

from typing import Dict, List, Optional
from datetime import datetime, timedelta
from collections import deque
from loguru import logger


class PortfolioMonitor:
    """
    Monitors portfolio performance and sends alerts
    """

    def __init__(
        self,
        check_interval: int = 60,
        alert_on_drawdown: float = 0.10,
        performance_window: int = 100
    ):
        """
        Initialize Portfolio Monitor

        Args:
            check_interval: Check interval in seconds
            alert_on_drawdown: Alert threshold for drawdown
            performance_window: Window size for performance tracking
        """
        self.check_interval = check_interval
        self.alert_on_drawdown = alert_on_drawdown
        self.performance_window = performance_window

        # Performance tracking
        self.equity_curve: deque = deque(maxlen=performance_window)
        self.returns: deque = deque(maxlen=performance_window)

        # Alerts
        self.alerts: List[Dict] = []

        # Last check time
        self.last_check = datetime.now()

        logger.info(
            f"Initialized Portfolio Monitor "
            f"(interval: {check_interval}s, drawdown alert: {alert_on_drawdown:.2%})"
        )

    def update(self, portfolio_value: float, timestamp: Optional[datetime] = None):
        """
        Update portfolio value

        Args:
            portfolio_value: Current portfolio value
            timestamp: Timestamp (optional)
        """
        if timestamp is None:
            timestamp = datetime.now()

        # Add to equity curve
        self.equity_curve.append({
            'timestamp': timestamp,
            'value': portfolio_value
        })

        # Calculate return
        if len(self.equity_curve) > 1:
            prev_value = self.equity_curve[-2]['value']
            ret = (portfolio_value - prev_value) / prev_value
            self.returns.append(ret)

        # Check for alerts
        self._check_alerts(portfolio_value)

    def _check_alerts(self, current_value: float):
        """Check for alert conditions"""
        if len(self.equity_curve) < 2:
            return

        # Calculate current drawdown
        peak_value = max(item['value'] for item in self.equity_curve)
        drawdown = (peak_value - current_value) / peak_value

        # Drawdown alert
        if drawdown > self.alert_on_drawdown:
            self.add_alert(
                'DRAWDOWN',
                f"Drawdown alert: {drawdown:.2%}",
                severity='HIGH'
            )

    def add_alert(
        self,
        alert_type: str,
        message: str,
        severity: str = 'MEDIUM'
    ):
        """
        Add alert

        Args:
            alert_type: Type of alert
            message: Alert message
            severity: Severity level (LOW, MEDIUM, HIGH)
        """
        alert = {
            'timestamp': datetime.now(),
            'type': alert_type,
            'message': message,
            'severity': severity
        }

        self.alerts.append(alert)

        # Log based on severity
        if severity == 'HIGH':
            logger.error(f"ALERT [{alert_type}]: {message}")
        elif severity == 'MEDIUM':
            logger.warning(f"ALERT [{alert_type}]: {message}")
        else:
            logger.info(f"ALERT [{alert_type}]: {message}")

    def get_performance_metrics(self) -> Dict[str, float]:
        """
        Get performance metrics

        Returns:
            Dictionary with performance metrics
        """
        if not self.equity_curve:
            return {}

        values = [item['value'] for item in self.equity_curve]
        initial_value = values[0]
        current_value = values[-1]
        peak_value = max(values)

        # Calculate metrics
        total_return = (current_value - initial_value) / initial_value
        drawdown = (peak_value - current_value) / peak_value

        # Calculate volatility
        if len(self.returns) > 1:
            import numpy as np
            volatility = np.std(list(self.returns))
            sharpe_ratio = (np.mean(list(self.returns)) / volatility) if volatility > 0 else 0
        else:
            volatility = 0
            sharpe_ratio = 0

        # Win rate
        if self.returns:
            winning_trades = sum(1 for r in self.returns if r > 0)
            win_rate = winning_trades / len(self.returns)
        else:
            win_rate = 0

        return {
            'total_return': total_return,
            'current_drawdown': drawdown,
            'peak_value': peak_value,
            'current_value': current_value,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'win_rate': win_rate,
            'num_trades': len(self.returns)
        }

    def get_recent_alerts(self, limit: int = 10) -> List[Dict]:
        """
        Get recent alerts

        Args:
            limit: Maximum number of alerts to return

        Returns:
            List of recent alerts
        """
        return self.alerts[-limit:]

    def clear_alerts(self):
        """Clear all alerts"""
        self.alerts.clear()
        logger.info("Alerts cleared")

    def get_equity_curve(self) -> List[Dict]:
        """Get equity curve data"""
        return list(self.equity_curve)

    def export_performance_report(self) -> Dict:
        """
        Export comprehensive performance report

        Returns:
            Performance report dictionary
        """
        metrics = self.get_performance_metrics()

        return {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'equity_curve': self.get_equity_curve(),
            'recent_alerts': self.get_recent_alerts(),
            'monitoring_period': {
                'start': self.equity_curve[0]['timestamp'].isoformat() if self.equity_curve else None,
                'end': self.equity_curve[-1]['timestamp'].isoformat() if self.equity_curve else None
            }
        }
