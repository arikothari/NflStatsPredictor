import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from .base_model import BaseNFLModel
from .random_forest_model import RandomForestNFLModel
from .linear_model import LinearNFLModel
from .xgboost_model import XGBoostNFLModel

logger = logging.getLogger(__name__)


class EnsembleNFLModel:
    """Ensemble model combining Random Forest, Linear, and XGBoost models"""

    def __init__(self, position: str, target_stat: str, weights: Optional[Dict[str, float]] = None):
        self.position = position
        self.target_stat = target_stat

        # Default weights: XGBoost 40%, Random Forest 35%, Linear 25%
        self.weights = weights or {
            'xgboost': 0.4,
            'random_forest': 0.35,
            'linear': 0.25
        }

        # Initialize individual models
        self.models = {
            'xgboost': XGBoostNFLModel(position, target_stat),
            'random_forest': RandomForestNFLModel(position, target_stat),
            'linear': LinearNFLModel(position, target_stat)
        }

        self.is_trained = False
        self.training_metrics = {}

    def train(self, features_df: pd.DataFrame, target_col: str = None) -> Dict[str, Any]:
        """Train all ensemble models"""
        try:
            if target_col is None:
                target_col = f'target_{self.target_stat}'

            logger.info(f"Training ensemble for {self.position} {self.target_stat}")

            all_metrics = {}

            # Train each model
            for model_name, model in self.models.items():
                logger.info(f"Training {model_name} model...")
                metrics = model.train(features_df, target_col)
                all_metrics[model_name] = metrics

            # Calculate ensemble metrics
            predictions = self.predict(features_df)
            y_true = features_df[target_col].fillna(0)

            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

            ensemble_metrics = {
                'mae': mean_absolute_error(y_true, predictions),
                'rmse': np.sqrt(mean_squared_error(y_true, predictions)),
                'r2': r2_score(y_true, predictions),
                'training_samples': len(features_df)
            }

            self.training_metrics = {
                'ensemble': ensemble_metrics,
                'individual_models': all_metrics
            }

            self.is_trained = True

            logger.info(f"Ensemble training completed. MAE: {ensemble_metrics['mae']:.3f}, R2: {ensemble_metrics['r2']:.3f}")
            return self.training_metrics

        except Exception as e:
            logger.error(f"Error training ensemble: {e}")
            raise

    def predict(self, features_df: pd.DataFrame) -> np.ndarray:
        """Make ensemble predictions"""
        if not all(model.is_trained for model in self.models.values()):
            raise ValueError("All models must be trained before making predictions")

        try:
            # Get predictions from each model
            model_predictions = {}
            for model_name, model in self.models.items():
                model_predictions[model_name] = model.predict(features_df)

            # Weighted ensemble
            ensemble_pred = np.zeros_like(model_predictions['xgboost'])
            for model_name, weight in self.weights.items():
                ensemble_pred += weight * model_predictions[model_name]

            return ensemble_pred

        except Exception as e:
            logger.error(f"Error making ensemble predictions: {e}")
            raise

    def predict_with_confidence(self, features_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions with confidence based on model agreement"""
        if not all(model.is_trained for model in self.models.values()):
            raise ValueError("All models must be trained before making predictions")

        try:
            # Get predictions from each model
            model_predictions = {}
            for model_name, model in self.models.items():
                model_predictions[model_name] = model.predict(features_df)

            # Ensemble prediction
            ensemble_pred = np.zeros_like(model_predictions['xgboost'])
            for model_name, weight in self.weights.items():
                ensemble_pred += weight * model_predictions[model_name]

            # Calculate confidence based on agreement between models
            pred_array = np.array(list(model_predictions.values()))
            std_dev = np.std(pred_array, axis=0)
            mean_pred = np.mean(pred_array, axis=0)

            # Confidence: higher when models agree (low std), lower when they disagree
            confidence = np.maximum(0.1, 1.0 - (std_dev / (mean_pred + 1e-6)))
            confidence = np.minimum(confidence, 0.95)  # Cap at 95%

            return ensemble_pred, confidence

        except Exception as e:
            logger.error(f"Error making ensemble predictions with confidence: {e}")
            raise

    def get_model_predictions(self, features_df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Get individual model predictions for analysis"""
        predictions = {}
        for model_name, model in self.models.items():
            if model.is_trained:
                predictions[model_name] = model.predict(features_df)
        return predictions

    def get_feature_importance(self) -> Dict[str, Dict[str, float]]:
        """Get feature importance from all models"""
        importance = {}
        for model_name, model in self.models.items():
            if model.is_trained:
                importance[model_name] = model.get_feature_importance()
        return importance

    def get_ensemble_feature_importance(self) -> Dict[str, float]:
        """Get weighted ensemble feature importance"""
        individual_importance = self.get_feature_importance()

        if not individual_importance:
            return {}

        # Get all feature names
        all_features = set()
        for model_imp in individual_importance.values():
            all_features.update(model_imp.keys())

        # Calculate weighted importance
        ensemble_importance = {}
        for feature in all_features:
            weighted_imp = 0.0
            total_weight = 0.0

            for model_name, model_imp in individual_importance.items():
                if feature in model_imp and model_name in self.weights:
                    weighted_imp += self.weights[model_name] * model_imp[feature]
                    total_weight += self.weights[model_name]

            if total_weight > 0:
                ensemble_importance[feature] = weighted_imp / total_weight

        return ensemble_importance

    def evaluate(self, features_df: pd.DataFrame, target_col: str = None) -> Dict[str, Any]:
        """Evaluate ensemble and individual models"""
        if target_col is None:
            target_col = f'target_{self.target_stat}'

        try:
            y_true = features_df[target_col].fillna(0)

            # Evaluate ensemble
            ensemble_pred = self.predict(features_df)

            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

            ensemble_metrics = {
                'mae': mean_absolute_error(y_true, ensemble_pred),
                'rmse': np.sqrt(mean_squared_error(y_true, ensemble_pred)),
                'r2': r2_score(y_true, ensemble_pred),
                'mean_prediction': ensemble_pred.mean(),
                'mean_actual': y_true.mean()
            }

            # Evaluate individual models
            individual_metrics = {}
            for model_name, model in self.models.items():
                if model.is_trained:
                    individual_metrics[model_name] = model.evaluate(features_df, target_col)

            return {
                'ensemble': ensemble_metrics,
                'individual_models': individual_metrics
            }

        except Exception as e:
            logger.error(f"Error evaluating ensemble: {e}")
            raise

    def save_models(self, base_filepath: str):
        """Save all models in the ensemble"""
        try:
            for model_name, model in self.models.items():
                if model.is_trained:
                    filepath = f"{base_filepath}_{model_name}.joblib"
                    model.save_model(filepath)

            # Save ensemble metadata
            import joblib
            ensemble_data = {
                'position': self.position,
                'target_stat': self.target_stat,
                'weights': self.weights,
                'training_metrics': self.training_metrics,
                'is_trained': self.is_trained
            }

            ensemble_filepath = f"{base_filepath}_ensemble_meta.joblib"
            joblib.dump(ensemble_data, ensemble_filepath)

            logger.info(f"Ensemble models saved with base path: {base_filepath}")

        except Exception as e:
            logger.error(f"Error saving ensemble models: {e}")
            raise

    def load_models(self, base_filepath: str):
        """Load all models in the ensemble"""
        try:
            import joblib
            import os

            # Load individual models
            for model_name, model in self.models.items():
                filepath = f"{base_filepath}_{model_name}.joblib"
                if os.path.exists(filepath):
                    model.load_model(filepath)
            ensemble_filepath = f"{base_filepath}_ensemble_meta.joblib"
            if os.path.exists(ensemble_filepath):
                ensemble_data = joblib.load(ensemble_filepath)
                self.weights = ensemble_data['weights']
                self.training_metrics = ensemble_data['training_metrics']
                self.is_trained = ensemble_data['is_trained']

            logger.info(f"Ensemble models loaded from base path: {base_filepath}")

        except Exception as e:
            logger.error(f"Error loading ensemble models: {e}")
            raise

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the ensemble"""
        return {
            'model_type': 'Ensemble',
            'position': self.position,
            'target_stat': self.target_stat,
            'weights': self.weights,
            'is_trained': self.is_trained,
            'individual_models': {name: model.get_model_info() for name, model in self.models.items()},
            'training_metrics': self.training_metrics
        }