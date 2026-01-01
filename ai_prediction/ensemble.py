"""
Ensemble Predictor
Combines LSTM and CNN predictions
"""

import numpy as np
from typing import Dict, Tuple, Optional
from loguru import logger


class EnsemblePredictor:
    """
    Ensemble predictor combining multiple AI models
    """

    def __init__(
        self,
        lstm_predictor=None,
        transformer_predictor=None,
        cnn_predictor=None,
        lstm_weight: float = 0.4,
        transformer_weight: float = 0.3,
        cnn_weight: float = 0.3
    ):
        """
        Initialize Ensemble Predictor

        Args:
            lstm_predictor: LSTM predictor instance
            transformer_predictor: Transformer predictor instance
            cnn_predictor: CNN predictor instance
            lstm_weight: Weight for LSTM predictions
            transformer_weight: Weight for Transformer predictions
            cnn_weight: Weight for CNN predictions
        """
        self.lstm_predictor = lstm_predictor
        self.transformer_predictor = transformer_predictor
        self.cnn_predictor = cnn_predictor

        # Normalize weights
        total_weight = lstm_weight + transformer_weight + cnn_weight
        self.lstm_weight = lstm_weight / total_weight if lstm_predictor else 0
        self.transformer_weight = transformer_weight / total_weight if transformer_predictor else 0
        self.cnn_weight = cnn_weight / total_weight if cnn_predictor else 0

        logger.info(
            f"Initialized Ensemble Predictor "
            f"(LSTM: {self.lstm_weight:.2f}, "
            f"Transformer: {self.transformer_weight:.2f}, "
            f"CNN: {self.cnn_weight:.2f})"
        )

    def predict(
        self,
        sequence_data: np.ndarray,
        chart_image: Optional[np.ndarray] = None
    ) -> Tuple[float, float, Dict[str, any]]:
        """
        Make ensemble prediction

        Args:
            sequence_data: Sequential data for LSTM/Transformer
            chart_image: Chart image for CNN

        Returns:
            Tuple of (prediction, confidence, details)
        """
        predictions = []
        confidences = []
        weights = []
        details = {}

        # LSTM prediction
        if self.lstm_predictor is not None:
            lstm_pred, lstm_conf = self.lstm_predictor.predict(sequence_data)
            predictions.append(lstm_pred[0])
            confidences.append(lstm_conf)
            weights.append(self.lstm_weight)
            details['lstm'] = {'prediction': float(lstm_pred[0]), 'confidence': lstm_conf}

        # Transformer prediction
        if self.transformer_predictor is not None:
            trans_pred, trans_conf = self.transformer_predictor.predict(sequence_data)
            predictions.append(trans_pred[0])
            confidences.append(trans_conf)
            weights.append(self.transformer_weight)
            details['transformer'] = {'prediction': float(trans_pred[0]), 'confidence': trans_conf}

        # CNN prediction
        if self.cnn_predictor is not None and chart_image is not None:
            cnn_pred, cnn_conf = self.cnn_predictor.predict(chart_image)
            predictions.append(cnn_pred)
            confidences.append(cnn_conf)
            weights.append(self.cnn_weight)
            details['cnn'] = {'prediction': float(cnn_pred), 'confidence': cnn_conf}

        if not predictions:
            return 0.0, 0.0, {}

        # Weighted ensemble
        ensemble_pred = sum(p * w for p, w in zip(predictions, weights))
        ensemble_conf = sum(c * w for c, w in zip(confidences, weights))

        details['ensemble'] = {
            'prediction': ensemble_pred,
            'confidence': ensemble_conf
        }

        return ensemble_pred, ensemble_conf, details

    def get_trading_signal(
        self,
        sequence_data: np.ndarray,
        chart_image: Optional[np.ndarray] = None,
        threshold: float = 0.001
    ) -> Dict[str, any]:
        """
        Get trading signal from ensemble

        Args:
            sequence_data: Sequential data
            chart_image: Chart image
            threshold: Minimum price change threshold

        Returns:
            Trading signal dictionary
        """
        prediction, confidence, details = self.predict(sequence_data, chart_image)

        # Determine signal
        if prediction > threshold:
            signal = 'BUY'
        elif prediction < -threshold:
            signal = 'SELL'
        else:
            signal = 'HOLD'

        return {
            'signal': signal,
            'prediction': prediction,
            'confidence': confidence,
            'details': details
        }
