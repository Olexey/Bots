"""
LSTM and Transformer Models for Price Prediction
GPU-accelerated models for trend prediction
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, Dict, Any
from loguru import logger


class LSTMModel(nn.Module):
    """
    LSTM Model for time series prediction
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
        output_size: int = 1
    ):
        """
        Initialize LSTM Model

        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            output_size: Number of output features
        """
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, output_size)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor (batch_size, sequence_length, input_size)

        Returns:
            Output tensor
        """
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Take last time step
        last_output = lstm_out[:, -1, :]

        # Fully connected layers
        out = self.fc1(last_output)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)

        return out


class TransformerModel(nn.Module):
    """
    Transformer Model for time series prediction
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.2,
        output_size: int = 1
    ):
        """
        Initialize Transformer Model

        Args:
            input_size: Number of input features
            d_model: Dimension of model
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            output_size: Number of output features
        """
        super(TransformerModel, self).__init__()

        self.d_model = d_model

        # Input embedding
        self.input_embedding = nn.Linear(input_size, d_model)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, dropout)

        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers,
            num_layers=num_layers
        )

        # Output layers
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor (batch_size, sequence_length, input_size)

        Returns:
            Output tensor
        """
        # Embed input
        x = self.input_embedding(x)

        # Add positional encoding
        x = self.positional_encoding(x)

        # Transformer encoding
        transformer_out = self.transformer_encoder(x)

        # Take last time step
        last_output = transformer_out[:, -1, :]

        # Output layer
        out = self.fc(last_output)

        return out


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer"""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:x.size(1), 0, :].unsqueeze(0)
        return self.dropout(x)


class LSTMPredictor:
    """
    LSTM-based predictor for price forecasting
    """

    def __init__(
        self,
        input_size: int,
        sequence_length: int = 100,
        hidden_size: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize LSTM Predictor

        Args:
            input_size: Number of input features
            sequence_length: Length of input sequences
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            learning_rate: Learning rate
            device: Device to use (cuda/cpu)
        """
        self.input_size = input_size
        self.sequence_length = sequence_length
        self.device = device

        # Initialize model
        self.model = LSTMModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(device)

        # Optimizer and loss
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()

        # Training history
        self.train_losses = []
        self.val_losses = []

        logger.info(f"Initialized LSTM Predictor on {device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None
    ) -> Dict[str, float]:
        """
        Train for one epoch

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)

        Returns:
            Dictionary with train and validation losses
        """
        self.model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        self.train_losses.append(avg_train_loss)

        # Validation
        metrics = {'train_loss': avg_train_loss}

        if val_loader is not None:
            val_loss = self.evaluate(val_loader)
            self.val_losses.append(val_loss)
            metrics['val_loss'] = val_loss

        return metrics

    def evaluate(self, data_loader: torch.utils.data.DataLoader) -> float:
        """
        Evaluate model

        Args:
            data_loader: Data loader

        Returns:
            Average loss
        """
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in data_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)

                total_loss += loss.item()

        return total_loss / len(data_loader)

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Make prediction

        Args:
            x: Input sequence (sequence_length, input_size)

        Returns:
            Tuple of (prediction, confidence)
        """
        self.model.eval()

        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).unsqueeze(0).to(self.device)
            output = self.model(x_tensor)
            prediction = output.cpu().numpy()[0]

            # Simple confidence based on recent validation loss
            confidence = 1.0 / (1.0 + self.val_losses[-1]) if self.val_losses else 0.5

        return prediction, confidence

    def save_model(self, path: str):
        """Save model weights"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str):
        """Load model weights"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        logger.info(f"Model loaded from {path}")


class TransformerPredictor:
    """
    Transformer-based predictor for price forecasting
    """

    def __init__(
        self,
        input_size: int,
        sequence_length: int = 100,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """Initialize Transformer Predictor"""
        self.input_size = input_size
        self.sequence_length = sequence_length
        self.device = device

        # Initialize model
        self.model = TransformerModel(
            input_size=input_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        ).to(device)

        # Optimizer and loss
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()

        # Training history
        self.train_losses = []
        self.val_losses = []

        logger.info(f"Initialized Transformer Predictor on {device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader] = None
    ) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        self.train_losses.append(avg_train_loss)

        # Validation
        metrics = {'train_loss': avg_train_loss}

        if val_loader is not None:
            val_loss = self.evaluate(val_loader)
            self.val_losses.append(val_loss)
            metrics['val_loss'] = val_loss

        return metrics

    def evaluate(self, data_loader: torch.utils.data.DataLoader) -> float:
        """Evaluate model"""
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for batch_x, batch_y in data_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                outputs = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)

                total_loss += loss.item()

        return total_loss / len(data_loader)

    def predict(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        """Make prediction"""
        self.model.eval()

        with torch.no_grad():
            x_tensor = torch.FloatTensor(x).unsqueeze(0).to(self.device)
            output = self.model(x_tensor)
            prediction = output.cpu().numpy()[0]

            # Simple confidence
            confidence = 1.0 / (1.0 + self.val_losses[-1]) if self.val_losses else 0.5

        return prediction, confidence

    def save_model(self, path: str):
        """Save model weights"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str):
        """Load model weights"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        logger.info(f"Model loaded from {path}")
