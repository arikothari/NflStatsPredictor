"""
FastAPI dependencies for the NFL Stats Predictor API
"""

import logging
from functools import lru_cache
from typing import Optional

from ..models.model_manager import NFLModelManager
from ..data.data_pipeline import DataPipeline

logger = logging.getLogger(__name__)

# Global instances
_model_manager: Optional[NFLModelManager] = None
_data_pipeline: Optional[DataPipeline] = None

@lru_cache()
def get_model_manager() -> NFLModelManager:
    """
    Dependency to get model manager instance (cached)
    """
    global _model_manager
    if _model_manager is None:
        logger.info("Initializing NFL Model Manager...")
        _model_manager = NFLModelManager()
        try:
            # Try to load existing models
            success = _model_manager.load_all_models()
            if success:
                logger.info("Loaded existing trained models successfully")
            else:
                logger.warning("Some models could not be loaded")
        except Exception as e:
            logger.warning(f"Could not load existing models: {e}")
            logger.info("Models will need to be trained before making predictions")

    return _model_manager

@lru_cache()
def get_data_pipeline() -> DataPipeline:
    """
    Dependency to get data pipeline instance (cached)
    """
    global _data_pipeline
    if _data_pipeline is None:
        logger.info("Initializing Data Pipeline...")
        _data_pipeline = DataPipeline()

    return _data_pipeline

def reset_dependencies():
    """
    Reset cached dependencies (useful for testing)
    """
    global _model_manager, _data_pipeline
    _model_manager = None
    _data_pipeline = None

    # Clear the cache
    get_model_manager.cache_clear()
    get_data_pipeline.cache_clear()

# Validation functions

def validate_position(position: str) -> str:
    """Validate and normalize position"""
    valid_positions = ['QB', 'RB', 'WR']
    position = position.upper()

    if position not in valid_positions:
        raise ValueError(f"Invalid position '{position}'. Must be one of: {valid_positions}")

    return position

def validate_week(week: int, season: int = 2024) -> int:
    """Validate NFL week"""
    if not 1 <= week <= 18:
        raise ValueError(f"Invalid week '{week}'. Must be between 1 and 18")

    return week

def validate_season(season: int) -> int:
    """Validate NFL season"""
    if not 2020 <= season <= 2030:
        raise ValueError(f"Invalid season '{season}'. Must be between 2020 and 2030")

    return season

def validate_player_id(player_id: str) -> str:
    """Basic player ID validation"""
    if not player_id or not isinstance(player_id, str):
        raise ValueError("Player ID must be a non-empty string")

    return player_id.strip()

def validate_target_stat(position: str, target_stat: str) -> str:
    """Validate target stat for position"""
    position_targets = {
        'QB': ['attempts', 'passing_yards', 'passing_tds'],
        'RB': ['carries', 'rushing_yards', 'rushing_tds', 'receptions'],
        'WR': ['targets', 'receptions', 'receiving_yards', 'receiving_tds']
    }

    position = position.upper()
    valid_targets = position_targets.get(position, [])

    if target_stat not in valid_targets:
        raise ValueError(f"Invalid target stat '{target_stat}' for position '{position}'. Valid options: {valid_targets}")

    return target_stat