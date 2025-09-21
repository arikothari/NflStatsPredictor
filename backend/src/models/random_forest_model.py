from sklearn.ensemble import RandomForestRegressor
from .base_model import BaseNFLModel
from typing import Any
import logging

logger = logging.getLogger(__name__)


class RandomForestNFLModel(BaseNFLModel):
    """Random Forest model for NFL predictions"""

    def __init__(self, position: str, target_stat: str, **kwargs):
        super().__init__(position, target_stat)
        self.model_params = {
            'n_estimators': kwargs.get('n_estimators', 100),
            'max_depth': kwargs.get('max_depth', 10),
            'min_samples_split': kwargs.get('min_samples_split', 5),
            'min_samples_leaf': kwargs.get('min_samples_leaf', 2),
            'random_state': kwargs.get('random_state', 42),
            'n_jobs': kwargs.get('n_jobs', -1)
        }

    def create_model(self) -> Any:
        """Create Random Forest model"""
        return RandomForestRegressor(**self.model_params)

    def get_model_name(self) -> str:
        return "RandomForest"