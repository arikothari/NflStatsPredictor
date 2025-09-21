from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from .base_model import BaseNFLModel
from typing import Any
import logging

logger = logging.getLogger(__name__)


class LinearNFLModel(BaseNFLModel):
    """Linear regression model for NFL predictions"""

    def __init__(self, position: str, target_stat: str, **kwargs):
        super().__init__(position, target_stat)
        self.model_params = {
            'alpha': kwargs.get('alpha', 1.0),
            'random_state': kwargs.get('random_state', 42)
        }

    def create_model(self) -> Any:
        """Create Linear model with scaling"""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('regressor', Ridge(**self.model_params))
        ])

    def get_model_name(self) -> str:
        return "Linear"

    def get_feature_importance(self):
        """Get feature importance for linear model"""
        if not self.is_trained:
            return {}

        try:
            # Get coefficients from the Ridge regression
            coef = self.model.named_steps['regressor'].coef_
            # Use absolute values for importance
            importance = abs(coef)
            return dict(zip(self.feature_columns, importance))

        except Exception as e:
            logger.warning(f"Could not get feature importance: {e}")
            return {}