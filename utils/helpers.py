"""
Helper Functions
"""

import numpy as np
import pandas as pd
from typing import Union, List


def normalize_data(
    data: Union[np.ndarray, pd.DataFrame],
    method: str = 'minmax'
) -> Union[np.ndarray, pd.DataFrame]:
    """
    Normalize data

    Args:
        data: Input data
        method: Normalization method ('minmax', 'zscore')

    Returns:
        Normalized data
    """
    if method == 'minmax':
        data_min = np.min(data, axis=0)
        data_max = np.max(data, axis=0)
        normalized = (data - data_min) / (data_max - data_min + 1e-10)

    elif method == 'zscore':
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        normalized = (data - mean) / (std + 1e-10)

    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return normalized


def calculate_returns(prices: Union[List, np.ndarray, pd.Series]) -> np.ndarray:
    """
    Calculate returns from prices

    Args:
        prices: Price series

    Returns:
        Returns array
    """
    prices = np.array(prices)
    returns = np.diff(prices) / prices[:-1]
    return returns


def format_currency(amount: float, symbol: str = '$') -> str:
    """
    Format currency amount

    Args:
        amount: Amount to format
        symbol: Currency symbol

    Returns:
        Formatted string
    """
    return f"{symbol}{amount:,.2f}"


def calculate_sharpe_ratio(
    returns: Union[List, np.ndarray],
    risk_free_rate: float = 0.02,
    periods_per_year: int = 365
) -> float:
    """
    Calculate Sharpe Ratio

    Args:
        returns: Returns array
        risk_free_rate: Annual risk-free rate
        periods_per_year: Number of periods per year

    Returns:
        Sharpe ratio
    """
    returns = np.array(returns)
    excess_returns = returns - (risk_free_rate / periods_per_year)

    if len(excess_returns) == 0:
        return 0.0

    return np.mean(excess_returns) / (np.std(excess_returns) + 1e-10) * np.sqrt(periods_per_year)


def calculate_max_drawdown(equity_curve: Union[List, np.ndarray]) -> float:
    """
    Calculate maximum drawdown

    Args:
        equity_curve: Equity curve

    Returns:
        Maximum drawdown (as positive value)
    """
    equity = np.array(equity_curve)
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak
    return np.max(drawdown)
