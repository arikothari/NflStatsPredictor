import pandas as pd
from typing import Dict, List, Optional, Type
import logging
from .base_features import BaseFeatureEngineer
from .qb_features import QBFeatureEngineer
from .rb_features import RBFeatureEngineer
from .wr_features import WRFeatureEngineer

logger = logging.getLogger(__name__)


class FeatureEngineering:
    """Factory class for creating position-specific features"""

    def __init__(self):
        self.feature_engineers = {
            'QB': QBFeatureEngineer(),
            'RB': RBFeatureEngineer(),
            'WR': WRFeatureEngineer(),
            'TE': WRFeatureEngineer()  # Use WR engineer for TE for now
        }

    def create_features(self, data: Dict[str, pd.DataFrame], player_id: str,
                       position: str, week: int, season: int) -> pd.DataFrame:
        """Create features for a specific player"""
        try:
            if position not in self.feature_engineers:
                logger.error(f"No feature engineer available for position: {position}")
                return pd.DataFrame()

            engineer = self.feature_engineers[position]
            features_df = engineer.create_features(data, player_id, week, season)

            if not features_df.empty:
                features_df['position'] = position
                logger.info(f"Successfully created features for {position} {player_id}")
            else:
                logger.warning(f"No features created for {position} {player_id}")

            return features_df

        except Exception as e:
            logger.error(f"Error creating features for {position} {player_id}: {e}")
            return pd.DataFrame()

    def create_batch_features(self, data: Dict[str, pd.DataFrame],
                            players: List[Dict[str, str]], week: int, season: int) -> pd.DataFrame:
        """Create features for multiple players"""
        all_features = []

        for player_info in players:
            player_id = player_info['player_id']
            position = player_info['position']

            features_df = self.create_features(data, player_id, position, week, season)

            if not features_df.empty:
                all_features.append(features_df)

        if all_features:
            combined_features = pd.concat(all_features, ignore_index=True)
            logger.info(f"Created features for {len(all_features)} players")
            return combined_features
        else:
            logger.warning("No features created for any players")
            return pd.DataFrame()

    def get_target_columns(self, position: str) -> List[str]:
        """Get target columns for a specific position"""
        if position in self.feature_engineers:
            return self.feature_engineers[position].get_target_columns()
        return []

    def get_feature_importance(self, position: str, model_type: str = 'random_forest') -> Dict[str, float]:
        """Get feature importance rankings for a position (placeholder)"""
        # This would be populated after training models
        importance_rankings = {
            'QB': {
                'passing_yards_recent_avg': 0.15,
                'passing_attempts_recent_avg': 0.12,
                'completion_percentage': 0.10,
                'opponent_pass_defense_difficulty': 0.08,
                'weather_impact_score': 0.07,
                'qb_passing_attempts_avg': 0.06,
                'total_points': 0.05
            },
            'RB': {
                'carries_recent_avg': 0.18,
                'carry_share': 0.15,
                'yards_per_carry_recent': 0.12,
                'weather_favors_running': 0.10,
                'favored_by': 0.08,
                'goal_line_usage': 0.07,
                'backfield_competition': 0.06
            },
            'WR': {
                'targets_recent_avg': 0.20,
                'team_target_share': 0.15,
                'catch_rate_recent': 0.12,
                'qb_passing_attempts_avg': 0.10,
                'opponent_pass_defense_difficulty': 0.08,
                'weather_hurts_passing': 0.07,
                'is_wr1': 0.06
            }
        }

        return importance_rankings.get(position, {})

    def validate_features(self, features_df: pd.DataFrame, position: str) -> bool:
        """Validate that required features are present"""
        if features_df.empty:
            return False

        required_columns = ['player_id', 'week', 'season', 'position']
        missing_columns = [col for col in required_columns if col not in features_df.columns]

        if missing_columns:
            logger.error(f"Missing required columns for {position}: {missing_columns}")
            return False

        # Check for excessive missing values
        missing_percentage = features_df.isnull().sum() / len(features_df)
        high_missing_cols = missing_percentage[missing_percentage > 0.5].index.tolist()

        if high_missing_cols:
            logger.warning(f"High missing values in {position} features: {high_missing_cols}")

        return True

    def get_feature_stats(self, features_df: pd.DataFrame) -> Dict[str, any]:
        """Get statistics about the features"""
        if features_df.empty:
            return {}

        stats = {
            'num_features': len(features_df.columns),
            'num_numeric_features': len(features_df.select_dtypes(include=['number']).columns),
            'missing_values': features_df.isnull().sum().sum(),
            'feature_columns': list(features_df.columns)
        }

        return stats

    def prepare_training_data(self, data: Dict[str, pd.DataFrame],
                            position: str, seasons: List[int]) -> pd.DataFrame:
        """Prepare training data for a specific position"""
        try:
            weekly_stats = data.get('weekly_stats', pd.DataFrame())

            if weekly_stats.empty:
                logger.error("No weekly stats available for training data preparation")
                return pd.DataFrame()

            # Get all players for this position in the specified seasons
            position_players = weekly_stats[
                (weekly_stats['position'] == position) &
                (weekly_stats['season'].isin(seasons))
            ]

            if position_players.empty:
                logger.error(f"No {position} players found for seasons {seasons}")
                return pd.DataFrame()

            all_training_features = []

            # Get unique player-week combinations
            player_weeks = position_players[['player_id', 'season', 'week']].drop_duplicates()

            logger.info(f"Preparing training data for {len(player_weeks)} {position} player-weeks")

            for _, row in player_weeks.iterrows():
                player_id = row['player_id']
                season = row['season']
                week = row['week']

                # Create features for this player-week
                features_df = self.create_features(data, player_id, position, week, season)

                if not features_df.empty:
                    # Add target values from actual stats
                    player_stats = weekly_stats[
                        (weekly_stats['player_id'] == player_id) &
                        (weekly_stats['season'] == season) &
                        (weekly_stats['week'] == week)
                    ]

                    if not player_stats.empty:
                        target_cols = self.get_target_columns(position)
                        for target_col in target_cols:
                            if target_col in player_stats.columns:
                                features_df[f'target_{target_col}'] = player_stats[target_col].iloc[0]

                        all_training_features.append(features_df)

            if all_training_features:
                training_data = pd.concat(all_training_features, ignore_index=True)
                logger.info(f"Created training data with {len(training_data)} samples for {position}")
                return training_data
            else:
                logger.warning(f"No training features created for {position}")
                return pd.DataFrame()

        except Exception as e:
            logger.error(f"Error preparing training data for {position}: {e}")
            return pd.DataFrame()

    def save_features(self, features_df: pd.DataFrame, filepath: str):
        """Save features to file"""
        try:
            features_df.to_parquet(filepath, index=False)
            logger.info(f"Features saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving features to {filepath}: {e}")

    def load_features(self, filepath: str) -> pd.DataFrame:
        """Load features from file"""
        try:
            features_df = pd.read_parquet(filepath)
            logger.info(f"Features loaded from {filepath}")
            return features_df
        except Exception as e:
            logger.error(f"Error loading features from {filepath}: {e}")
            return pd.DataFrame()