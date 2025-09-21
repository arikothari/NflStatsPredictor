import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any
import logging
import joblib
import os
from datetime import datetime
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


class BaseNFLModel(ABC):
    """Base class for NFL prediction models"""

    def __init__(self, position: str, target_stat: str):
        self.position = position
        self.target_stat = target_stat
        self.model = None
        self.feature_columns = []
        self.is_trained = False
        self.training_metrics = {}
        self.model_version = "1.0.0"

    @abstractmethod
    def create_model(self) -> Any:
        """Create the underlying ML model"""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Get the name of the model"""
        pass

    def prepare_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for training/prediction"""
        # Remove non-feature columns
        exclude_cols = ['player_id', 'week', 'season', 'position']
        exclude_cols.extend([col for col in features_df.columns if col.startswith('target_')])

        feature_cols = [col for col in features_df.columns if col not in exclude_cols]

        # Store feature columns for consistency
        if not self.feature_columns:
            self.feature_columns = feature_cols

        # Select and order features consistently
        prepared_features = features_df[self.feature_columns].copy()

        # Handle missing values
        prepared_features = prepared_features.fillna(0)

        # Handle infinite values
        prepared_features = prepared_features.replace([np.inf, -np.inf], 0)

        return prepared_features

    def train(self, features_df: pd.DataFrame, target_col: str = None) -> Dict[str, float]:
        """Train the model"""
        try:
            if target_col is None:
                target_col = f'target_{self.target_stat}'

            if target_col not in features_df.columns:
                raise ValueError(f"Target column {target_col} not found in features")

            # Prepare features
            X = self.prepare_features(features_df)
            y = features_df[target_col].fillna(0)

            logger.info(f"Training {self.get_model_name()} for {self.position} {self.target_stat}")
            logger.info(f"Training data shape: {X.shape}, Target shape: {y.shape}")

            # Create model if not exists
            if self.model is None:
                self.model = self.create_model()

            # Time series split for validation (respects temporal order)
            tscv = TimeSeriesSplit(n_splits=3)

            # Cross-validation scores
            cv_scores = cross_val_score(self.model, X, y, cv=tscv,
                                      scoring='neg_mean_absolute_error')

            # Train on full dataset
            self.model.fit(X, y)

            # Calculate training metrics
            y_pred = self.model.predict(X)

            metrics = {
                'mae': mean_absolute_error(y, y_pred),
                'rmse': np.sqrt(mean_squared_error(y, y_pred)),
                'r2': r2_score(y, y_pred),
                'cv_mae_mean': -cv_scores.mean(),
                'cv_mae_std': cv_scores.std(),
                'training_samples': len(X)
            }

            self.training_metrics = metrics
            self.is_trained = True

            logger.info(f"Training completed. MAE: {metrics['mae']:.3f}, R2: {metrics['r2']:.3f}")
            return metrics

        except Exception as e:
            logger.error(f"Error training {self.get_model_name()}: {e}")
            raise

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")

        try:
            X = self.prepare_features(features_df)
            predictions = self.model.predict(X)

            # Ensure non-negative predictions for stats
            predictions = np.maximum(predictions, 0)

            return predictions

        except Exception as e:
            logger.error(f"Error making predictions with {self.get_model_name()}: {e}")
            raise

    def predict_with_confidence(self, features_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence intervals"""
        predictions = self.predict(features_df)

        # Simple confidence based on training MAE
        mae = self.training_metrics.get('mae', 0)
        confidence = np.full_like(predictions, 1.0 - min(mae / predictions.mean(), 0.5))

        return predictions, confidence

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance if available"""
        if not self.is_trained:
            return {}

        try:
            if hasattr(self.model, 'feature_importances_'):
                # For tree-based models
                importance = self.model.feature_importances_
            elif hasattr(self.model, 'coef_'):
                # For linear models
                importance = np.abs(self.model.coef_)
            else:
                return {}

            return dict(zip(self.feature_columns, importance))

        except Exception as e:
            logger.warning(f"Could not get feature importance: {e}")
            return {}

    def save_model(self, filepath: str):
        """Save trained model to disk"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")

        try:
            model_data = {
                'model': self.model,
                'feature_columns': self.feature_columns,
                'training_metrics': self.training_metrics,
                'position': self.position,
                'target_stat': self.target_stat,
                'model_version': self.model_version,
                'trained_at': datetime.now().isoformat()
            }

            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            joblib.dump(model_data, filepath)
            logger.info(f"Model saved to {filepath}")

        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise

    def load_model(self, filepath: str):
        """Load trained model from disk"""
        try:
            model_data = joblib.load(filepath)

            self.model = model_data['model']
            self.feature_columns = model_data['feature_columns']
            self.training_metrics = model_data['training_metrics']
            self.position = model_data['position']
            self.target_stat = model_data['target_stat']
            self.model_version = model_data.get('model_version', '1.0.0')
            self.is_trained = True

            logger.info(f"Model loaded from {filepath}")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def evaluate(self, features_df: pd.DataFrame, target_col: str = None) -> Dict[str, float]:
        """Evaluate model on test data"""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")

        if target_col is None:
            target_col = f'target_{self.target_stat}'

        try:
            X = self.prepare_features(features_df)
            y_true = features_df[target_col].fillna(0)
            y_pred = self.predict(features_df)

            metrics = {
                'mae': mean_absolute_error(y_true, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                'r2': r2_score(y_true, y_pred),
                'mean_prediction': y_pred.mean(),
                'mean_actual': y_true.mean(),
                'test_samples': len(y_true)
            }

            return metrics

        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            raise

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            'model_name': self.get_model_name(),
            'position': self.position,
            'target_stat': self.target_stat,
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_columns),
            'training_metrics': self.training_metrics,
            'model_version': self.model_version
        }