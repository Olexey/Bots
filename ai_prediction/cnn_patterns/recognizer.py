"""
CNN Pattern Recognizer
Recognizes chart patterns using Convolutional Neural Networks
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
from typing import Tuple, Dict, Optional
from loguru import logger


class CNNModel(nn.Module):
    """
    CNN Model for chart pattern recognition
    """

    def __init__(
        self,
        num_classes: int = 10,
        input_channels: int = 3
    ):
        """
        Initialize CNN Model

        Args:
            num_classes: Number of pattern classes
            input_channels: Number of input channels (3 for RGB, 1 for grayscale)
        """
        super(CNNModel, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)

        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        # Pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Activation
        self.relu = nn.ReLU()

        # Dropout
        self.dropout = nn.Dropout(0.5)

        # Fully connected layers
        # Assuming input image size is 224x224
        # After 4 pooling layers: 224 -> 112 -> 56 -> 28 -> 14
        self.fc1 = nn.Linear(256 * 14 * 14, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input tensor (batch_size, channels, height, width)

        Returns:
            Output tensor with class probabilities
        """
        # Conv block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool(x)

        # Conv block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.pool(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)

        return x


class CNNPatternRecognizer:
    """
    CNN-based pattern recognizer for chart patterns
    """

    # Pattern classes
    PATTERNS = [
        'bullish_engulfing',
        'bearish_engulfing',
        'head_shoulders',
        'inverse_head_shoulders',
        'double_top',
        'double_bottom',
        'ascending_triangle',
        'descending_triangle',
        'bull_flag',
        'bear_flag'
    ]

    def __init__(
        self,
        num_classes: int = 10,
        image_size: Tuple[int, int] = (224, 224),
        learning_rate: float = 0.0001,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        """
        Initialize CNN Pattern Recognizer

        Args:
            num_classes: Number of pattern classes
            image_size: Input image size
            learning_rate: Learning rate
            device: Device to use (cuda/cpu)
        """
        self.num_classes = num_classes
        self.image_size = image_size
        self.device = device

        # Initialize model
        self.model = CNNModel(
            num_classes=num_classes,
            input_channels=3
        ).to(device)

        # Optimizer and loss
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()

        # Image transforms
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Training history
        self.train_losses = []
        self.val_losses = []

        logger.info(f"Initialized CNN Pattern Recognizer on {device}")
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
            Dictionary with metrics
        """
        self.model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100 * correct / total

        self.train_losses.append(avg_train_loss)

        metrics = {
            'train_loss': avg_train_loss,
            'train_accuracy': train_acc
        }

        # Validation
        if val_loader is not None:
            val_loss, val_acc = self.evaluate(val_loader)
            self.val_losses.append(val_loss)
            metrics['val_loss'] = val_loss
            metrics['val_accuracy'] = val_acc

        return metrics

    def evaluate(self, data_loader: torch.utils.data.DataLoader) -> Tuple[float, float]:
        """
        Evaluate model

        Args:
            data_loader: Data loader

        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(data_loader)
        accuracy = 100 * correct / total

        return avg_loss, accuracy

    def predict(self, image: np.ndarray) -> Tuple[float, float]:
        """
        Predict pattern from chart image

        Args:
            image: Chart image (H, W, C) as numpy array

        Returns:
            Tuple of (prediction, confidence)
        """
        self.model.eval()

        with torch.no_grad():
            # Preprocess image
            if isinstance(image, np.ndarray):
                image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            else:
                image_tensor = image.to(self.device)

            # Forward pass
            outputs = self.model(image_tensor)

            # Get probabilities
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            # Convert to price direction prediction
            # Positive patterns (bullish) -> positive prediction
            # Negative patterns (bearish) -> negative prediction
            bullish_patterns = [0, 3, 5, 6, 8]  # Indices of bullish patterns
            bearish_patterns = [1, 2, 4, 7, 9]  # Indices of bearish patterns

            predicted_class = predicted.item()
            confidence_score = confidence.item()

            if predicted_class in bullish_patterns:
                prediction = confidence_score  # Positive for bullish
            elif predicted_class in bearish_patterns:
                prediction = -confidence_score  # Negative for bearish
            else:
                prediction = 0.0

        return prediction, confidence_score

    def get_pattern_name(self, class_idx: int) -> str:
        """
        Get pattern name from class index

        Args:
            class_idx: Class index

        Returns:
            Pattern name
        """
        if 0 <= class_idx < len(self.PATTERNS):
            return self.PATTERNS[class_idx]
        return "unknown"

    def predict_with_details(self, image: np.ndarray) -> Dict[str, any]:
        """
        Predict pattern with detailed information

        Args:
            image: Chart image

        Returns:
            Dictionary with prediction details
        """
        self.model.eval()

        with torch.no_grad():
            # Preprocess image
            if isinstance(image, np.ndarray):
                image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            else:
                image_tensor = image.to(self.device)

            # Forward pass
            outputs = self.model(image_tensor)

            # Get probabilities
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            predicted_class = predicted.item()
            confidence_score = confidence.item()

            # Get all pattern probabilities
            all_probs = probabilities.cpu().numpy()[0]
            pattern_probs = {
                self.get_pattern_name(i): float(prob)
                for i, prob in enumerate(all_probs)
            }

            # Sort patterns by probability
            top_patterns = sorted(
                pattern_probs.items(),
                key=lambda x: x[1],
                reverse=True
            )[:3]

        return {
            'predicted_pattern': self.get_pattern_name(predicted_class),
            'confidence': confidence_score,
            'all_patterns': pattern_probs,
            'top_3_patterns': top_patterns
        }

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
