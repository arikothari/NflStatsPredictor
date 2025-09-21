import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
import os
from datetime import datetime
from .ensemble_model import EnsembleNFLModel
from ..features.feature_factory import FeatureEngineering
from ..features.simple_features import SimpleFeatureEngineer
from ..data.data_pipeline import DataPipeline

logger = logging.getLogger(__name__)


class NFLModelManager:
    """Manager for training and using NFL prediction models"""

    def __init__(self, models_dir: str = "backend/data/models"):
        self.models_dir = models_dir
        self.feature_engineering = FeatureEngineering()
        self.simple_feature_engineering = SimpleFeatureEngineer()  # Fallback for predictions
        self.data_pipeline = DataPipeline()

        # Position-specific models for each target stat
        self.models = {}
        self._initialize_models()

        os.makedirs(self.models_dir, exist_ok=True)

    def _initialize_models(self):
        """Initialize ensemble models for each position and target stat"""
        position_targets = {
            'QB': ['attempts', 'passing_yards', 'passing_tds'],
            'RB': ['carries', 'rushing_yards', 'rushing_tds', 'receptions'],
            'WR': ['targets', 'receptions', 'receiving_yards', 'receiving_tds']
        }

        for position, targets in position_targets.items():
            self.models[position] = {}
            for target in targets:
                self.models[position][target] = EnsembleNFLModel(position, target)

    def prepare_training_data(self, seasons: List[int] = None, min_games: int = 5) -> Dict[str, pd.DataFrame]:
        """Prepare training data for all positions"""
        if seasons is None:
            seasons = [2020, 2021, 2022, 2023, 2024]

        logger.info(f"Preparing training data for seasons: {seasons}")

        try:
            # Collect historical data
            data = self.data_pipeline.collect_historical_data(
                start_year=min(seasons),
                end_year=max(seasons)
            )

            training_data = {}

            for position in ['QB', 'RB', 'WR']:
                logger.info(f"Preparing {position} training data...")

                # Get position-specific training data
                position_data = self.feature_engineering.prepare_training_data(
                    data=data,
                    position=position,
                    seasons=seasons
                )

                if not position_data.empty:
                    # Filter players with minimum games
                    player_game_counts = position_data.groupby('player_id').size()
                    valid_players = player_game_counts[player_game_counts >= min_games].index
                    position_data = position_data[position_data['player_id'].isin(valid_players)]

                    training_data[position] = position_data
                    logger.info(f"Prepared {len(position_data)} {position} training samples")
                else:
                    logger.warning(f"No training data found for {position}")

            return training_data

        except Exception as e:
            logger.error(f"Error preparing training data: {e}")
            raise

    def train_all_models(self, training_data: Dict[str, pd.DataFrame] = None,
                        save_models: bool = True) -> Dict[str, Dict[str, Dict]]:
        """Train all position and target-specific models"""
        if training_data is None:
            training_data = self.prepare_training_data()

        logger.info("Starting training for all models...")

        all_results = {}

        for position, position_data in training_data.items():
            if position_data.empty:
                logger.warning(f"No training data for {position}")
                continue

            all_results[position] = {}

            for target_stat in self.models[position].keys():
                target_col = f'target_{target_stat}'

                if target_col not in position_data.columns:
                    logger.warning(f"Target column {target_col} not found for {position}")
                    continue

                logger.info(f"Training {position} {target_stat} model...")

                try:
                    # Train ensemble model
                    model = self.models[position][target_stat]
                    results = model.train(position_data, target_col)

                    all_results[position][target_stat] = results

                    # Save model if requested
                    if save_models:
                        model_filepath = os.path.join(
                            self.models_dir,
                            f"{position}_{target_stat}"
                        )
                        model.save_models(model_filepath)

                    logger.info(f"Completed training {position} {target_stat}")

                except Exception as e:
                    logger.error(f"Error training {position} {target_stat}: {e}")
                    continue

        logger.info("Training completed for all models")
        return all_results

    def load_all_models(self) -> bool:
        """Load all trained models from disk"""
        logger.info("Loading trained models...")

        success_count = 0
        total_count = 0

        for position in self.models.keys():
            for target_stat in self.models[position].keys():
                total_count += 1

                model_filepath = os.path.join(
                    self.models_dir,
                    f"{position}_{target_stat}"
                )

                try:
                    model = self.models[position][target_stat]
                    model.load_models(model_filepath)
                    success_count += 1

                except Exception as e:
                    logger.warning(f"Could not load {position} {target_stat} model: {e}")

        logger.info(f"Loaded {success_count}/{total_count} models successfully")
        return success_count == total_count

    def predict_player(self, player_id: str, position: str, week: int, season: int) -> Dict[str, Any]:
        """Make predictions for a specific player"""
        try:
            logger.info(f"Making predictions for {position} player {player_id}, week {week}")

            # Collect current data
            current_data = self.data_pipeline.collect_current_week_data()

            # Try to create features with the main feature engineering first
            features_df = self.feature_engineering.create_features(
                data=current_data,
                player_id=player_id,
                position=position,
                week=week,
                season=season
            )

            # If that fails, use simple feature engineering as fallback
            if features_df.empty:
                logger.info(f"Using simple feature engineering for player {player_id}")
                features_df = self.simple_feature_engineering.create_features(
                    data=current_data,
                    player_id=player_id,
                    position=position,
                    week=week,
                    season=season
                )

            if features_df.empty:
                raise ValueError(f"Could not create features for player {player_id}")

            predictions = {}

            # Make predictions for each target stat
            for target_stat, model in self.models[position].items():
                if model.is_trained:
                    pred, confidence = model.predict_with_confidence(features_df)

                    predictions[target_stat] = {
                        'prediction': float(pred[0]),
                        'confidence': float(confidence[0])
                    }

                    # Get individual model predictions for analysis
                    individual_preds = model.get_model_predictions(features_df)
                    predictions[target_stat]['individual_models'] = {
                        name: float(pred[0]) for name, pred in individual_preds.items()
                    }

            return {
                'player_id': player_id,
                'position': position,
                'week': week,
                'season': season,
                'predictions': predictions,
                'features_created': len(features_df.columns),
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            logger.error(f"Error predicting for player {player_id}: {e}")
            raise

    def predict_multiple_players(self, players: List[Dict[str, str]], week: int, season: int) -> List[Dict[str, Any]]:
        """Make predictions for multiple players"""
        logger.info(f"Making predictions for {len(players)} players")

        results = []

        for player_info in players:
            try:
                prediction = self.predict_player(
                    player_id=player_info['player_id'],
                    position=player_info['position'],
                    week=week,
                    season=season
                )
                results.append(prediction)

            except Exception as e:
                logger.warning(f"Failed to predict for player {player_info['player_id']}: {e}")
                # Add error result
                results.append({
                    'player_id': player_info['player_id'],
                    'position': player_info['position'],
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })

        return results

    def get_model_performance(self, position: str = None) -> Dict[str, Any]:
        """Get performance metrics for models"""
        performance = {}

        positions = [position] if position else self.models.keys()

        for pos in positions:
            performance[pos] = {}

            for target_stat, model in self.models[pos].items():
                if model.is_trained:
                    performance[pos][target_stat] = {
                        'training_metrics': model.training_metrics,
                        'model_info': model.get_model_info()
                    }

        return performance

    def get_feature_importance(self, position: str, target_stat: str) -> Dict[str, float]:
        """Get feature importance for a specific model"""
        if position not in self.models or target_stat not in self.models[position]:
            return {}

        model = self.models[position][target_stat]
        if model.is_trained:
            return model.get_ensemble_feature_importance()

        return {}

    def retrain_model(self, position: str, target_stat: str, training_data: pd.DataFrame = None) -> Dict[str, Any]:
        """Retrain a specific model"""
        if position not in self.models or target_stat not in self.models[position]:
            raise ValueError(f"Model not found: {position} {target_stat}")

        if training_data is None:
            all_training_data = self.prepare_training_data()
            training_data = all_training_data.get(position, pd.DataFrame())

        if training_data.empty:
            raise ValueError(f"No training data available for {position}")

        logger.info(f"Retraining {position} {target_stat} model...")

        model = self.models[position][target_stat]
        target_col = f'target_{target_stat}'

        results = model.train(training_data, target_col)

        # Save retrained model
        model_filepath = os.path.join(
            self.models_dir,
            f"{position}_{target_stat}"
        )
        model.save_models(model_filepath)

        return results

    def get_model_status(self) -> Dict[str, Any]:
        """Get status of all models"""
        status = {
            'total_models': 0,
            'trained_models': 0,
            'positions': {}
        }

        for position, position_models in self.models.items():
            status['positions'][position] = {
                'total': len(position_models),
                'trained': 0,
                'targets': {}
            }

            for target_stat, model in position_models.items():
                status['total_models'] += 1
                is_trained = model.is_trained

                if is_trained:
                    status['trained_models'] += 1
                    status['positions'][position]['trained'] += 1

                status['positions'][position]['targets'][target_stat] = {
                    'trained': is_trained,
                    'model_info': model.get_model_info() if is_trained else None
                }

        return status