import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from collections import Counter


class PredictionCalibrator:
    def __init__(self):
        # Hardcoded coefficients from trained logistic regression
        self.coef = np.array([-0.8704, 0.1376, -1.4044])
        self.intercept = 0.7201

    def _compute_average_margin(self, chunk_probs: List[List[float]]) -> float:
        """
        Compute the average difference between the highest and second-highest probability
        in each chunk's probability vector.
        """
        margins = []
        for probs in chunk_probs:
            sorted_probs = sorted(probs, reverse=True)
            if len(sorted_probs) >= 2:
                margin = sorted_probs[0] - sorted_probs[1]
            else:
                margin = sorted_probs[0]
            margins.append(margin)
        return sum(margins) / len(margins) if margins else 0

    def _extract_features(self, inference_result: dict) -> np.ndarray:
        """Extract features for the confidence model from inference results."""
        # Compute consensus ratio
        types = inference_result.get('chunk_model_types', [])
        consensus_ratio = max(Counter(types).values()) / len(types) if types else 1

        # Compute average margin
        chunk_probs = inference_result.get('chunk_model_type_probabilities', [])
        avg_margin = self._compute_average_margin(chunk_probs) if chunk_probs else 1

        # Compute standard deviation of human probabilities
        chunk_human_probs = inference_result.get('chunk_human_probabilities', [])
        std_dev = np.std(chunk_human_probs) if chunk_human_probs else 0

        return np.array([std_dev, consensus_ratio, avg_margin]).reshape(1, -1)

    def _predict_ai_confidence(self, features: np.ndarray) -> str:
        """
        Predict confidence for AI samples using hardcoded logistic regression.
        
        Args:
            features: Array of shape (1, 3) containing [std_dev, consensus_ratio, avg_margin]
            
        Returns:
            String indicating confidence level
        """
        # Calculate logistic regression: 1 / (1 + exp(-z))
        # where z = X·β + b
        z = np.dot(features.ravel(), self.coef) + self.intercept
        prob = 1 / (1 + np.exp(-z))
        
        return "" if prob >= 0.5 else "Highly confident"

    def predict_from_inference_json(self, inference_result: dict) -> str:
        """
        Returns a string interpretation for the prediction confidence.
        
        For human samples:
          - If the human_probability is less than 87%, return "Moderately confident".
          - Otherwise, return a blank string.
          
        For AI samples:
          - Uses hardcoded logistic regression to predict confidence level
        """
        # For human samples: use the human_probability
        if inference_result['is_human']:
            if inference_result.get('human_probability', 0) < 0.94:
                return "Moderately confident"
            return ""
        
        # For low confidence AI samples, return "Moderately confident"
        if inference_result.get('human_probability', 0) > 0.2:
            return "Moderately confident"

        # For AI samples: use hardcoded logistic regression
        features = self._extract_features(inference_result)
        return self._predict_ai_confidence(features)