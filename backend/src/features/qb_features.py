import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging
from .base_features import BaseFeatureEngineer

logger = logging.getLogger(__name__)


class QBFeatureEngineer(BaseFeatureEngineer):
    """Feature engineering for quarterbacks"""

    def __init__(self):
        super().__init__()
        self.target_columns = ['attempts', 'passing_yards', 'passing_tds']
        self.stat_columns = [
            'attempts', 'passing_yards', 'passing_tds', 'interceptions',
            'completions', 'passing_air_yards', 'passing_yards_after_catch',
            'passing_first_downs', 'sacks', 'sack_yards'
        ]

    def get_target_columns(self) -> List[str]:
        return self.target_columns

    def create_features(self, data: Dict[str, pd.DataFrame], player_id: str,
                       week: int, season: int) -> pd.DataFrame:
        """Create QB-specific features"""
        try:
            # Get relevant data
            weekly_stats = data.get('weekly_stats', data.get('recent_stats', pd.DataFrame()))
            schedules = data.get('schedules', data.get('current_schedule', pd.DataFrame()))
            injuries = data.get('injuries', data.get('current_injuries', pd.DataFrame()))
            depth_charts = data.get('depth_charts', data.get('current_depth_charts', pd.DataFrame()))
            weather = data.get('weather', data.get('current_weather', pd.DataFrame()))
            odds = data.get('odds', data.get('current_odds', pd.DataFrame()))

            # Filter player's historical stats
            player_stats = weekly_stats[
                (weekly_stats['player_id'] == player_id) &
                (weekly_stats['position'] == 'QB')
            ].sort_values(['season', 'week'])

            if player_stats.empty:
                logger.warning(f"No QB stats found for player {player_id}")
                return pd.DataFrame()

            # Create base features
            features = {}

            # Historical performance features
            features.update(self._create_historical_features(player_stats))

            # Recent form features (last 4 games)
            features.update(self._create_recent_form_features(player_stats))

            # Opponent-specific features
            if not schedules.empty:
                # Find upcoming opponent
                upcoming_game = schedules[
                    (schedules['season'] == season) &
                    (schedules['week'] == week)
                ]
                if not upcoming_game.empty:
                    opponent_team = self._get_opponent_team(upcoming_game.iloc[0], player_stats.iloc[-1]['recent_team'])
                    features.update(self._create_opponent_features(player_stats, schedules, opponent_team))

            # Situational features
            game_data = self._gather_game_data(schedules, weather, odds, player_id, week, season)
            features.update(self.create_situational_features(game_data))

            # Injury features
            features.update(self.create_injury_features(injuries, player_id,
                                                      player_stats.iloc[-1]['recent_team'], 'QB'))

            # Depth chart features
            features.update(self.create_depth_chart_features(depth_charts, player_id, 'QB'))

            # QB-specific advanced features
            features.update(self._create_qb_specific_features(player_stats, data))

            # Convert to DataFrame
            result_df = pd.DataFrame([features])
            result_df['player_id'] = player_id
            result_df['week'] = week
            result_df['season'] = season

            # Fill missing values and normalize
            result_df = self.fill_missing_values(result_df)

            logger.info(f"Created {len(features)} QB features for player {player_id}")
            return result_df

        except Exception as e:
            logger.error(f"Error creating QB features for player {player_id}: {e}")
            return pd.DataFrame()

    def _create_historical_features(self, player_stats: pd.DataFrame) -> Dict[str, float]:
        """Create historical performance features"""
        features = {}

        if len(player_stats) >= 10:  # Need sufficient history
            # Season averages
            current_season_stats = player_stats[player_stats['season'] == player_stats['season'].max()]
            if not current_season_stats.empty:
                for col in self.stat_columns:
                    if col in current_season_stats.columns:
                        features[f"{col}_season_avg"] = current_season_stats[col].mean()

            # Career averages (last 2 seasons)
            career_stats = player_stats.tail(32)  # ~2 seasons
            for col in self.stat_columns:
                if col in career_stats.columns:
                    features[f"{col}_career_avg"] = career_stats[col].mean()

            # Home/Away splits
            if 'is_home' in player_stats.columns:
                home_stats = player_stats[player_stats['is_home'] == 1]
                away_stats = player_stats[player_stats['is_home'] == 0]

                if not home_stats.empty:
                    features['passing_yards_home_avg'] = home_stats['passing_yards'].mean()
                    features['passing_tds_home_avg'] = home_stats['passing_tds'].mean()

                if not away_stats.empty:
                    features['passing_yards_away_avg'] = away_stats['passing_yards'].mean()
                    features['passing_tds_away_avg'] = away_stats['passing_tds'].mean()

        return features

    def _create_recent_form_features(self, player_stats: pd.DataFrame) -> Dict[str, float]:
        """Create recent form features"""
        features = {}

        if len(player_stats) >= 3:
            recent_stats = player_stats.tail(4)  # Last 4 games

            # Recent averages
            for col in self.stat_columns:
                if col in recent_stats.columns:
                    features[f"{col}_recent_avg"] = recent_stats[col].mean()
                    features[f"{col}_recent_std"] = recent_stats[col].std()

            # Form trend
            if len(recent_stats) >= 3:
                recent_passing_yards = recent_stats['passing_yards'].values
                recent_passing_tds = recent_stats['passing_tds'].values

                # Calculate trend (slope)
                if len(recent_passing_yards) >= 2:
                    yards_trend = np.polyfit(range(len(recent_passing_yards)), recent_passing_yards, 1)[0]
                    features['passing_yards_trend'] = yards_trend

                if len(recent_passing_tds) >= 2:
                    tds_trend = np.polyfit(range(len(recent_passing_tds)), recent_passing_tds, 1)[0]
                    features['passing_tds_trend'] = tds_trend

            # Consistency metrics
            if 'passing_yards' in recent_stats.columns:
                features['passing_yards_consistency'] = 1 / (1 + recent_stats['passing_yards'].std())

        return features

    def _create_opponent_features(self, player_stats: pd.DataFrame,
                                schedules: pd.DataFrame, opponent_team: str) -> Dict[str, float]:
        """Create opponent-specific features"""
        features = {}

        # Historical performance vs opponent
        opponent_features = self.create_opponent_features(player_stats, schedules, opponent_team)
        features.update(opponent_features)

        # Add QB-specific opponent features
        features[f'games_vs_{opponent_team}'] = len(player_stats[
            player_stats['opponent_team'] == opponent_team
        ])

        return features

    def _create_qb_specific_features(self, player_stats: pd.DataFrame,
                                   data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """Create QB-specific advanced features"""
        features = {}

        if not player_stats.empty:
            recent_stats = player_stats.tail(8)  # Last 8 games

            # Passing efficiency
            if 'completions' in recent_stats.columns and 'attempts' in recent_stats.columns:
                completion_pct = recent_stats['completions'] / recent_stats['attempts']
                features['completion_percentage'] = completion_pct.mean()

            # Yards per attempt
            if 'passing_yards' in recent_stats.columns and 'attempts' in recent_stats.columns:
                ypa = recent_stats['passing_yards'] / recent_stats['attempts']
                features['yards_per_attempt'] = ypa.mean()

            # TD:INT ratio
            if 'passing_tds' in recent_stats.columns and 'interceptions' in recent_stats.columns:
                td_int_ratio = recent_stats['passing_tds'] / (recent_stats['interceptions'] + 1)
                features['td_int_ratio'] = td_int_ratio.mean()

            # Pressure rate impact
            if 'sacks' in recent_stats.columns and 'attempts' in recent_stats.columns:
                pressure_rate = recent_stats['sacks'] / (recent_stats['attempts'] + recent_stats['sacks'])
                features['pressure_rate'] = pressure_rate.mean()

            # Air yards efficiency
            if 'passing_air_yards' in recent_stats.columns and 'passing_yards_after_catch' in recent_stats.columns:
                air_yards_pct = recent_stats['passing_air_yards'] / (
                    recent_stats['passing_air_yards'] + recent_stats['passing_yards_after_catch']
                )
                features['air_yards_percentage'] = air_yards_pct.mean()

            # Red zone efficiency
            weekly_stats = data.get('weekly_stats', pd.DataFrame())
            if not weekly_stats.empty and 'red_zone_attempts' in weekly_stats.columns:
                qb_redzone = weekly_stats[
                    (weekly_stats['player_id'] == player_stats.iloc[0]['player_id']) &
                    (weekly_stats['position'] == 'QB')
                ].tail(8)

                if not qb_redzone.empty and 'red_zone_tds' in qb_redzone.columns:
                    rz_efficiency = qb_redzone['red_zone_tds'] / (qb_redzone['red_zone_attempts'] + 1)
                    features['red_zone_td_rate'] = rz_efficiency.mean()

        return features

    def _get_opponent_team(self, game_row: pd.Series, player_team: str) -> str:
        """Get opponent team from game data"""
        if game_row['home_team'] == player_team:
            return game_row['away_team']
        else:
            return game_row['home_team']

    def _gather_game_data(self, schedules: pd.DataFrame, weather: pd.DataFrame,
                         odds: pd.DataFrame, player_id: str, week: int, season: int) -> Dict[str, Any]:
        """Gather game situational data"""
        game_data = {
            'is_home': False,
            'weather': {},
            'odds': {},
            'days_rest': 7,
            'is_division_game': False,
            'is_prime_time': False
        }

        # Find the specific game
        if not schedules.empty:
            game = schedules[
                (schedules['season'] == season) &
                (schedules['week'] == week)
            ]

            if not game.empty:
                game_row = game.iloc[0]

                # Determine if home game
                # Note: Would need player team info to determine this properly
                game_data['is_home'] = True  # Placeholder

                # Check if division game
                game_data['is_division_game'] = game_row.get('division_game', False)

                # Check if prime time
                game_time = pd.to_datetime(game_row.get('gametime', '13:00'))
                game_data['is_prime_time'] = game_time.hour >= 20  # 8 PM or later

        # Add weather data if available
        if not weather.empty:
            weather_row = weather.iloc[0]
            game_data['weather'] = weather_row.to_dict()

        # Add odds data if available
        if not odds.empty:
            odds_row = odds.iloc[0]
            game_data['odds'] = odds_row.to_dict()

        return game_data