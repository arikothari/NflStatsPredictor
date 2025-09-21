import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class BaseFeatureEngineer(ABC):
    """Base class for position-specific feature engineering"""

    def __init__(self):
        self.feature_columns = []
        self.target_columns = []

    @abstractmethod
    def create_features(self, data: Dict[str, pd.DataFrame], player_id: str,
                       week: int, season: int) -> pd.DataFrame:
        """Create features for a specific player, week, and season"""
        pass

    @abstractmethod
    def get_target_columns(self) -> List[str]:
        """Get target column names for this position"""
        pass

    def create_rolling_features(self, data: pd.DataFrame, columns: List[str],
                              windows: List[int] = [3, 5, 8]) -> pd.DataFrame:
        """Create rolling average features"""
        result = data.copy()

        for col in columns:
            if col in data.columns:
                for window in windows:
                    result[f"{col}_avg_{window}"] = data[col].rolling(
                        window=window, min_periods=1
                    ).mean()
                    result[f"{col}_std_{window}"] = data[col].rolling(
                        window=window, min_periods=1
                    ).std().fillna(0)

        return result

    def create_trend_features(self, data: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Create trend features (improving/declining performance)"""
        result = data.copy()

        for col in columns:
            if col in data.columns and len(data) >= 3:
                # Last 3 games trend
                recent_values = data[col].tail(3).values
                if len(recent_values) >= 2:
                    trend = np.polyfit(range(len(recent_values)), recent_values, 1)[0]
                    result[f"{col}_trend_3"] = trend
                else:
                    result[f"{col}_trend_3"] = 0

        return result

    def create_opponent_features(self, player_stats: pd.DataFrame,
                               schedules: pd.DataFrame, opponent_team: str) -> Dict[str, float]:
        """Create features based on opponent matchup"""
        opponent_features = {}

        # Get historical performance vs this opponent
        if not schedules.empty:
            # Find games against this opponent
            vs_opponent = schedules[
                (schedules['home_team'] == opponent_team) |
                (schedules['away_team'] == opponent_team)
            ]

            if not vs_opponent.empty and not player_stats.empty:
                # Get player stats in games vs this opponent
                vs_opponent_stats = player_stats[
                    player_stats['game_id'].isin(vs_opponent['game_id'])
                ]

                if not vs_opponent_stats.empty:
                    numeric_cols = vs_opponent_stats.select_dtypes(include=[np.number]).columns
                    for col in numeric_cols:
                        if col in ['passing_yards', 'rushing_yards', 'receiving_yards',
                                 'passing_tds', 'rushing_tds', 'receiving_tds', 'receptions']:
                            opponent_features[f"{col}_vs_{opponent_team}"] = vs_opponent_stats[col].mean()

        return opponent_features

    def create_situational_features(self, game_data: Dict[str, Any]) -> Dict[str, float]:
        """Create situational features (home/away, weather, etc.)"""
        features = {}

        # Home/away
        features['is_home'] = 1 if game_data.get('is_home', False) else 0

        # Weather features
        weather = game_data.get('weather', {})
        features['temperature'] = weather.get('temperature', 70)
        features['wind_speed'] = weather.get('wind_speed', 0)
        features['precipitation'] = weather.get('precipitation', 0)
        features['is_dome'] = 1 if weather.get('dome', False) else 0
        features['weather_impact_score'] = weather.get('weather_impact_score', 0)

        # Vegas odds features
        odds = game_data.get('odds', {})
        features['spread'] = odds.get('home_spread', 0)
        features['total_points'] = odds.get('total_points', 45)
        features['win_probability'] = odds.get('home_win_probability', 0.5)

        # Days rest
        features['days_rest'] = game_data.get('days_rest', 7)

        # Division game
        features['is_division_game'] = 1 if game_data.get('is_division_game', False) else 0

        # Prime time
        features['is_prime_time'] = 1 if game_data.get('is_prime_time', False) else 0

        return features

    def create_team_features(self, team_stats: pd.DataFrame, team: str) -> Dict[str, float]:
        """Create team-level features"""
        features = {}

        if not team_stats.empty:
            # Team pace and efficiency
            recent_team = team_stats.tail(5)  # Last 5 games

            if not recent_team.empty:
                features['team_pace'] = recent_team['plays'].mean() if 'plays' in recent_team.columns else 65
                features['team_offensive_efficiency'] = recent_team['yards_per_play'].mean() if 'yards_per_play' in recent_team.columns else 5.5
                features['team_red_zone_efficiency'] = recent_team['red_zone_td_pct'].mean() if 'red_zone_td_pct' in recent_team.columns else 0.55
                features['team_turnover_rate'] = recent_team['turnovers_per_game'].mean() if 'turnovers_per_game' in recent_team.columns else 1.5

        return features

    def create_injury_features(self, injuries: pd.DataFrame, player_id: str,
                             team: str, position: str) -> Dict[str, float]:
        """Create injury-related features"""
        features = {}

        if not injuries.empty:
            # Player injury status
            player_injuries = injuries[injuries['player_id'] == player_id]
            if not player_injuries.empty:
                latest_injury = player_injuries.iloc[-1]
                features['injury_status'] = self._encode_injury_status(latest_injury.get('report_status', 'Full'))
                features['days_since_injury'] = self._days_since_injury(latest_injury.get('date_modified'))
            else:
                features['injury_status'] = 0  # Full health
                features['days_since_injury'] = 999  # No recent injury

            # Key teammates injury impact
            if position in ['QB', 'RB', 'WR']:
                key_positions = self._get_key_teammate_positions(position)
                team_injuries = injuries[
                    (injuries['team'] == team) &
                    (injuries['position'].isin(key_positions))
                ]

                features['key_teammates_injured'] = len(team_injuries[
                    team_injuries['report_status'].isin(['Out', 'Doubtful'])
                ])
                features['key_teammates_questionable'] = len(team_injuries[
                    team_injuries['report_status'] == 'Questionable'
                ])

        return features

    def _encode_injury_status(self, status: str) -> float:
        """Encode injury status as numeric value"""
        status_map = {
            'Full': 0,
            'Probable': 0.2,
            'Questionable': 0.5,
            'Doubtful': 0.8,
            'Out': 1.0
        }
        return status_map.get(status, 0)

    def _days_since_injury(self, injury_date: Optional[str]) -> int:
        """Calculate days since injury report"""
        if not injury_date:
            return 999

        try:
            injury_dt = pd.to_datetime(injury_date)
            now = datetime.now()
            return (now - injury_dt).days
        except:
            return 999

    def _get_key_teammate_positions(self, position: str) -> List[str]:
        """Get key teammate positions that affect player performance"""
        if position == 'QB':
            return ['WR', 'RB', 'TE']  # Skill position players
        elif position == 'RB':
            return ['QB']  # QB affects game script
        elif position == 'WR':
            return ['QB', 'WR']  # QB and other WRs
        return []

    def create_depth_chart_features(self, depth_charts: pd.DataFrame,
                                  player_id: str, position: str) -> Dict[str, float]:
        """Create depth chart position features"""
        features = {}

        if not depth_charts.empty:
            player_depth = depth_charts[depth_charts['player_id'] == player_id]

            if not player_depth.empty:
                latest_depth = player_depth.iloc[-1]
                features['depth_chart_position'] = self._encode_depth_position(
                    latest_depth.get('depth_chart_position', position)
                )
                features['snap_count_percentage'] = latest_depth.get('snap_count_percentage', 0.5)
            else:
                features['depth_chart_position'] = 1.0  # Assume starter
                features['snap_count_percentage'] = 0.5  # Default

        return features

    def _encode_depth_position(self, depth_position: str) -> float:
        """Encode depth chart position as numeric value"""
        if not depth_position:
            return 1.0

        # Extract number from position (e.g., "WR1" -> 1)
        try:
            if depth_position[-1].isdigit():
                return float(depth_position[-1])
            else:
                return 1.0  # Default to starter
        except:
            return 1.0

    def normalize_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Normalize numerical features"""
        result = features_df.copy()

        # Columns to normalize (exclude binary/categorical features)
        exclude_cols = ['is_home', 'is_dome', 'is_division_game', 'is_prime_time',
                       'injury_status', 'depth_chart_position']

        numeric_cols = result.select_dtypes(include=[np.number]).columns
        cols_to_normalize = [col for col in numeric_cols if col not in exclude_cols]

        for col in cols_to_normalize:
            if result[col].std() > 0:  # Avoid division by zero
                result[f"{col}_normalized"] = (result[col] - result[col].mean()) / result[col].std()

        return result

    def fill_missing_values(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing values with appropriate defaults"""
        result = features_df.copy()

        # Fill numeric columns with median
        numeric_cols = result.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if result[col].isnull().any():
                result[col] = result[col].fillna(result[col].median())

        # Fill remaining NaN with 0
        result = result.fillna(0)

        return result