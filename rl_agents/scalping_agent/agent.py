"""
Scalping Agent using Reinforcement Learning
High-frequency trading with order book analysis
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Optional, Any
from loguru import logger
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class ScalpingEnvironment(gym.Env):
    """
    Custom Gym environment for scalping strategy
    """

    def __init__(
        self,
        initial_balance: float = 10000.0,
        max_position_size: float = 0.02,
        transaction_fee: float = 0.0006,
        max_steps: int = 1000
    ):
        """
        Initialize Scalping Environment

        Args:
            initial_balance: Starting balance in USDT
            max_position_size: Maximum position size (as fraction of balance)
            transaction_fee: Transaction fee (taker fee)
            max_steps: Maximum steps per episode
        """
        super(ScalpingEnvironment, self).__init__()

        self.initial_balance = initial_balance
        self.max_position_size = max_position_size
        self.transaction_fee = transaction_fee
        self.max_steps = max_steps

        # State space
        # [balance, position, entry_price, current_price,
        #  bid_price, ask_price, bid_volume, ask_volume,
        #  spread, liquidity_imbalance, recent_trades_imbalance]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(11,),
            dtype=np.float32
        )

        # Action space
        # [0: HOLD, 1: BUY, 2: SELL, 3: CLOSE]
        self.action_space = spaces.Discrete(4)

        # State variables
        self.balance = initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.current_step = 0

        # Market data
        self.current_price = 0.0
        self.bid_price = 0.0
        self.ask_price = 0.0
        self.bid_volume = 0.0
        self.ask_volume = 0.0

        logger.info("Initialized Scalping Environment")

    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict]:
        """Reset environment"""
        super().reset(seed=seed)

        self.balance = self.initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.current_step = 0

        # Initialize with dummy market data
        self.current_price = 50000.0
        self.bid_price = 49995.0
        self.ask_price = 50005.0
        self.bid_volume = 100.0
        self.ask_volume = 100.0

        return self._get_observation(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute action

        Args:
            action: 0=HOLD, 1=BUY, 2=SELL, 3=CLOSE

        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        reward = 0.0
        info = {}

        # Execute action
        if action == 1:  # BUY
            if self.position <= 0:  # Only buy if not long
                position_size = self.balance * self.max_position_size
                quantity = position_size / self.ask_price
                cost = quantity * self.ask_price * (1 + self.transaction_fee)

                if cost <= self.balance:
                    self.balance -= cost
                    self.position = quantity
                    self.entry_price = self.ask_price
                    reward = -self.transaction_fee  # Penalty for fees

        elif action == 2:  # SELL
            if self.position >= 0:  # Only sell if not short
                position_size = self.balance * self.max_position_size
                quantity = position_size / self.bid_price
                revenue = quantity * self.bid_price * (1 - self.transaction_fee)

                self.balance += revenue
                self.position = -quantity
                self.entry_price = self.bid_price
                reward = -self.transaction_fee

        elif action == 3:  # CLOSE
            if self.position != 0:
                if self.position > 0:  # Close long
                    revenue = self.position * self.bid_price * (1 - self.transaction_fee)
                    pnl = revenue - (self.position * self.entry_price)
                else:  # Close short
                    cost = abs(self.position) * self.ask_price * (1 + self.transaction_fee)
                    pnl = (abs(self.position) * self.entry_price) - cost

                self.balance += revenue if self.position > 0 else -cost
                reward = pnl / self.initial_balance  # Normalized PnL
                self.position = 0.0
                self.entry_price = 0.0

        # Update market (simplified)
        self.current_step += 1
        self._update_market()

        # Calculate unrealized PnL
        if self.position != 0:
            if self.position > 0:
                unrealized_pnl = self.position * (self.current_price - self.entry_price)
            else:
                unrealized_pnl = abs(self.position) * (self.entry_price - self.current_price)

            # Reward for profitable positions
            reward += unrealized_pnl / self.initial_balance * 0.1

        # Terminal conditions
        terminated = self.balance <= 0 or self.current_step >= self.max_steps
        truncated = False

        info = {
            'balance': self.balance,
            'position': self.position,
            'total_value': self.balance + (self.position * self.current_price if self.position > 0 else 0)
        }

        return self._get_observation(), reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        spread = self.ask_price - self.bid_price
        liquidity_imbalance = (self.bid_volume - self.ask_volume) / (self.bid_volume + self.ask_volume + 1e-10)

        obs = np.array([
            self.balance / self.initial_balance,
            self.position / 10.0,  # Normalize
            self.entry_price / 50000.0,  # Normalize
            self.current_price / 50000.0,
            self.bid_price / 50000.0,
            self.ask_price / 50000.0,
            self.bid_volume / 100.0,  # Normalize
            self.ask_volume / 100.0,
            spread / 50000.0,
            liquidity_imbalance,
            0.0  # Recent trades imbalance (placeholder)
        ], dtype=np.float32)

        return obs

    def _update_market(self):
        """Update market data (simplified simulation)"""
        # Random walk
        price_change = np.random.randn() * 0.001
        self.current_price *= (1 + price_change)

        # Update bid/ask
        spread = np.random.uniform(5, 20)
        self.bid_price = self.current_price - spread / 2
        self.ask_price = self.current_price + spread / 2

        # Update volumes
        self.bid_volume = np.random.uniform(50, 200)
        self.ask_volume = np.random.uniform(50, 200)

    def update_market_data(
        self,
        current_price: float,
        bid_price: float,
        ask_price: float,
        bid_volume: float,
        ask_volume: float
    ):
        """Update market data from real data"""
        self.current_price = current_price
        self.bid_price = bid_price
        self.ask_price = ask_price
        self.bid_volume = bid_volume
        self.ask_volume = ask_volume


class ScalpingAgent:
    """
    Scalping Agent using PPO
    """

    def __init__(
        self,
        learning_rate: float = 0.0003,
        n_steps: int = 2048,
        batch_size: int = 64,
        gamma: float = 0.99,
        device: str = 'cuda'
    ):
        """
        Initialize Scalping Agent

        Args:
            learning_rate: Learning rate
            n_steps: Number of steps per update
            batch_size: Batch size
            gamma: Discount factor
            device: Device (cuda/cpu)
        """
        self.env = ScalpingEnvironment()
        self.vec_env = DummyVecEnv([lambda: self.env])

        # Initialize PPO model
        self.model = PPO(
            'MlpPolicy',
            self.vec_env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=gamma,
            device=device,
            verbose=1
        )

        logger.info(f"Initialized Scalping Agent with PPO on {device}")

    def train(self, total_timesteps: int = 100000):
        """
        Train the agent

        Args:
            total_timesteps: Total training timesteps
        """
        logger.info(f"Training Scalping Agent for {total_timesteps} timesteps...")
        self.model.learn(total_timesteps=total_timesteps)
        logger.info("Training completed")

    def predict(self, observation: np.ndarray) -> Tuple[int, float]:
        """
        Predict action

        Args:
            observation: Current observation

        Returns:
            Tuple of (action, confidence)
        """
        action, _states = self.model.predict(observation, deterministic=True)

        # Simple confidence based on value function
        # In practice, you'd want to use the policy's probability
        confidence = 0.8

        return int(action), confidence

    def get_action(
        self,
        balance: float,
        position: float,
        entry_price: float,
        current_price: float,
        bid_price: float,
        ask_price: float,
        bid_volume: float,
        ask_volume: float
    ) -> str:
        """
        Get trading action based on market data

        Args:
            balance: Current balance
            position: Current position
            entry_price: Entry price
            current_price: Current market price
            bid_price: Best bid price
            ask_price: Best ask price
            bid_volume: Bid volume
            ask_volume: Ask volume

        Returns:
            Action string: 'HOLD', 'BUY', 'SELL', or 'CLOSE'
        """
        # Prepare observation
        initial_balance = 10000.0  # Should match training
        spread = ask_price - bid_price
        liquidity_imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume + 1e-10)

        obs = np.array([
            balance / initial_balance,
            position / 10.0,
            entry_price / 50000.0,
            current_price / 50000.0,
            bid_price / 50000.0,
            ask_price / 50000.0,
            bid_volume / 100.0,
            ask_volume / 100.0,
            spread / 50000.0,
            liquidity_imbalance,
            0.0
        ], dtype=np.float32)

        # Get action
        action, confidence = self.predict(obs)

        action_map = {
            0: 'HOLD',
            1: 'BUY',
            2: 'SELL',
            3: 'CLOSE'
        }

        return action_map.get(action, 'HOLD')

    def save(self, path: str):
        """Save model"""
        self.model.save(path)
        logger.info(f"Scalping Agent model saved to {path}")

    def load(self, path: str):
        """Load model"""
        self.model = PPO.load(path, env=self.vec_env)
        logger.info(f"Scalping Agent model loaded from {path}")
