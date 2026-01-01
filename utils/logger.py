"""
Logger Setup
"""

from loguru import logger
import sys


def setup_logger(
    log_level: str = "INFO",
    log_file: str = "logs/trading_bot.log",
    rotation: str = "1 day",
    retention: str = "7 days"
):
    """
    Setup logger configuration

    Args:
        log_level: Logging level
        log_file: Log file path
        rotation: Log rotation interval
        retention: Log retention period
    """
    # Remove default logger
    logger.remove()

    # Add console logger
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True
    )

    # Add file logger
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=log_level,
        rotation=rotation,
        retention=retention,
        compression="zip"
    )

    logger.info(f"Logger initialized (level: {log_level})")
