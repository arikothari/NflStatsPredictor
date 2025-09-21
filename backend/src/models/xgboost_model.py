import xgboost as xgb
from .base_model import BaseNFLModel
from typing import Any
import logging

logger = logging.getLogger(__name__)


class XGBoostNFLModel(BaseNFLModel):
    """XGBoost model for NFL predictions"""

    def __init__(self, position: str, target_stat: str, **kwargs):
        super().__init__(position, target_stat)
        self.model_params = {
            'n_estimators': kwargs.get('n_estimators', 100),
            'max_depth': kwargs.get('max_depth', 6),
            'learning_rate': kwargs.get('learning_rate', 0.1),
            'subsample': kwargs.get('subsample', 0.8),
            'colsample_bytree': kwargs.get('colsample_bytree', 0.8),
            'random_state': kwargs.get('random_state', 42),
            'n_jobs': kwargs.get('n_jobs', -1),
            'verbosity': 0  # Reduce XGBoost output
        }

    def create_model(self) -> Any:
        """Create XGBoost model"""
        return xgb.XGBRegressor(**self.model_params)

    def get_model_name(self) -> str:
        return "XGBoost"