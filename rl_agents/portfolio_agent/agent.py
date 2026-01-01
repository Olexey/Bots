"""
Portfolio Agent using Reinforcement Learning
Portfolio management and risk allocation
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, List, Tuple, Optional
from loguru import logger
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv


class PortfolioEnvironment(gym.Env):
    """
    Custom Gym environment for portfolio management
    """

    def __init__(
        self,
        num_assets: int = 3,
        initial_balance: float = 10000.0,
        max_steps: int = 1000,
        transaction_fee: float = 0.0006
    ):
        """
        Initialize Portfolio Environment

        Args:
            num_assets: Number of trading pairs
            initial_balance: Starting balance
            max_steps: Maximum steps per episode
            transaction_fee: Transaction fee
        """
        super(PortfolioEnvironment, self).__init__()

        self.num_assets = num_assets
        self.initial_balance = initial_balance
        self.max_steps = max_steps
        self.transaction_fee = transaction_fee

        # State space
        # [balance, asset_weights (num_assets),
        #  asset_returns (num_assets), asset_volatilities (num_assets),
        #  portfolio_return, portfolio_volatility, sharpe_ratio]
        state_dim = 1 + (num_assets * 3) + 3

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )

        # Action space: portfolio weights for each asset (continuous)
        # Sum of weights should be <= 1 (remaining is cash)
        self.action_space = spaces.Box(
            low=0,
            high=1,
            shape=(num_assets,),
            dtype=np.float32
        )

        # State variables
        self.balance = initial_balance
        self.weights = np.zeros(num_assets)
        self.current_step = 0

        # Market data
        self.asset_prices = np.ones(num_assets) * 50000.0
        self.asset_returns = np.zeros(num_assets)
        self.asset_volatilities = np.ones(num_assets) * 0.02

        logger.info(f"Initialized Portfolio Environment with {num_assets} assets")

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """Reset environment"""
        super().reset(seed=seed)

        self.balance = self.initial_balance
        self.weights = np.zeros(self.num_assets)
        self.current_step = 0

        # Initialize market data
        self.asset_prices = np.ones(self.num_assets) * 50000.0
        self.asset_returns = np.zeros(self.num_assets)
        self.asset_volatilities = np.ones(self.num_assets) * 0.02

        return self._get_observation(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute portfolio rebalancing action

        Args:
            action: Target weights for each asset

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Normalize action to ensure sum <= 1
        action = np.clip(action, 0, 1)
        action = action / (np.sum(action) + 1e-10)
        action = np.clip(action, 0, 1)

        # Calculate rebalancing costs
        weight_change = np.abs(action - self.weights)
        rebalancing_cost = np.sum(weight_change) * self.transaction_fee * self.balance

        # Update weights
        old_weights = self.weights.copy()
        self.weights = action

        # Update market
        self.current_step += 1
        self._update_market()

        # Calculate portfolio return
        portfolio_return = np.sum(self.weights * self.asset_returns)

        # Update balance
        self.balance *= (1 + portfolio_return)
        self.balance -= rebalancing_cost

        # Calculate portfolio metrics
        portfolio_volatility = self._calculate_portfolio_volatility()
        sharpe_ratio = portfolio_return / (portfolio_volatility + 1e-10)

        # Reward function
        # Maximize return while minimizing risk and transaction costs
        reward = (
            portfolio_return * 10 +  # Returns
            sharpe_ratio * 5 -  # Risk-adjusted returns
            (rebalancing_cost / self.initial_balance) * 100  # Penalty for rebalancing
        )

        # Terminal conditions
        terminated = self.balance <= 0 or self.current_step >= self.max_steps
        truncated = False

        info = {
            'balance': self.balance,
            'weights': self.weights.copy(),
            'portfolio_return': portfolio_return,
            'portfolio_volatility': portfolio_volatility,
            'sharpe_ratio': sharpe_ratio
        }

        return self._get_observation(), reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        portfolio_return = np.sum(self.weights * self.asset_returns)
        portfolio_volatility = self._calculate_portfolio_volatility()
        sharpe_ratio = portfolio_return / (portfolio_volatility + 1e-10)

        obs = np.concatenate([
            [self.balance / self.initial_balance],
            self.weights,
            self.asset_returns,
            self.asset_volatilities,
            [portfolio_return, portfolio_volatility, sharpe_ratio]
        ])

        return obs.astype(np.float32)

    def _calculate_portfolio_volatility(self) -> float:
        """Calculate portfolio volatility"""
        # Simplified: weighted average of asset volatilities
        return np.sum(self.weights * self.asset_volatilities)

    def _update_market(self):
        """Update market data (simplified simulation)"""
        # Generate random returns
        self.asset_returns = np.random.randn(self.num_assets) * 0.01

        # Update prices
        self.asset_prices *= (1 + self.asset_returns)

        # Update volatilities (moving average)
        self.asset_volatilities = 0.9 * self.asset_volatilities + 0.1 * np.abs(self.asset_returns)

    def update_market_data(
        self,
        asset_returns: np.ndarray,
        asset_volatilities: np.ndarray
    ):
        """Update market data from real data"""
        self.asset_returns = asset_returns
        self.asset_volatilities = asset_volatilities


class PortfolioAgent:
    """
    Portfolio Agent using SAC (Soft Actor-Critic)
    """

    def __init__(
        self,
        num_assets: int = 3,
        learning_rate: float = 0.0003,
        buffer_size: int = 100000,
        tau: float = 0.005,
        gamma: float = 0.99,
        device: str = 'cuda'
    ):
        """
        Initialize Portfolio Agent

        Args:
            num_assets: Number of trading pairs
            learning_rate: Learning rate
            buffer_size: Replay buffer size
            tau: Soft update coefficient
            gamma: Discount factor
            device: Device (cuda/cpu)
        """
        self.num_assets = num_assets

        # Create environment
        self.env = PortfolioEnvironment(num_assets=num_assets)
        self.vec_env = DummyVecEnv([lambda: self.env])

        # Initialize SAC model
        self.model = SAC(
            'MlpPolicy',
            self.vec_env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            tau=tau,
            gamma=gamma,
            device=device,
            verbose=1
        )

        logger.info(f"Initialized Portfolio Agent with SAC on {device}")

    def train(self, total_timesteps: int = 100000):
        """
        Train the agent

        Args:
            total_timesteps: Total training timesteps
        """
        logger.info(f"Training Portfolio Agent for {total_timesteps} timesteps...")
        self.model.learn(total_timesteps=total_timesteps)
        logger.info("Training completed")

    def predict(self, observation: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Predict portfolio weights

        Args:
            observation: Current observation

        Returns:
            Tuple of (weights, confidence)
        """
        weights, _states = self.model.predict(observation, deterministic=True)

        # Normalize weights
        weights = np.clip(weights, 0, 1)
        weights = weights / (np.sum(weights) + 1e-10)

        # Simple confidence
        confidence = 0.8

        return weights, confidence

    def get_portfolio_allocation(
        self,
        balance: float,
        current_weights: np.ndarray,
        asset_returns: np.ndarray,
        asset_volatilities: np.ndarray
    ) -> Dict[str, any]:
        """
        Get portfolio allocation recommendation

        Args:
            balance: Current balance
            current_weights: Current portfolio weights
            asset_returns: Recent returns for each asset
            asset_volatilities: Volatility for each asset

        Returns:
            Dictionary with allocation recommendations
        """
        # Calculate portfolio metrics
        portfolio_return = np.sum(current_weights * asset_returns)
        portfolio_volatility = np.sum(current_weights * asset_volatilities)
        sharpe_ratio = portfolio_return / (portfolio_volatility + 1e-10)

        # Prepare observation
        obs = np.concatenate([
            [balance / 10000.0],
            current_weights,
            asset_returns,
            asset_volatilities,
            [portfolio_return, portfolio_volatility, sharpe_ratio]
        ]).astype(np.float32)

        # Get recommended weights
        recommended_weights, confidence = self.predict(obs)

        # Calculate rebalancing needs
        weight_changes = recommended_weights - current_weights

        return {
            'recommended_weights': recommended_weights.tolist(),
            'current_weights': current_weights.tolist(),
            'weight_changes': weight_changes.tolist(),
            'confidence': confidence,
            'metrics': {
                'portfolio_return': float(portfolio_return),
                'portfolio_volatility': float(portfolio_volatility),
                'sharpe_ratio': float(sharpe_ratio)
            }
        }

    def should_rebalance(
        self,
        current_weights: np.ndarray,
        recommended_weights: np.ndarray,
        threshold: float = 0.05
    ) -> bool:
        """
        Determine if portfolio should be rebalanced

        Args:
            current_weights: Current weights
            recommended_weights: Recommended weights
            threshold: Minimum weight change to trigger rebalance

        Returns:
            True if should rebalance
        """
        max_weight_change = np.max(np.abs(recommended_weights - current_weights))
        return max_weight_change >= threshold

    def save(self, path: str):
        """Save model"""
        self.model.save(path)
        logger.info(f"Portfolio Agent model saved to {path}")

    def load(self, path: str):
        """Load model"""
        self.model = SAC.load(path, env=self.vec_env)
        logger.info(f"Portfolio Agent model loaded from {path}")
