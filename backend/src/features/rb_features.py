import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging
from .base_features import BaseFeatureEngineer

logger = logging.getLogger(__name__)


class RBFeatureEngineer(BaseFeatureEngineer):
    """Feature engineering for running backs"""

    def __init__(self):
        super().__init__()
        self.target_columns = ['carries', 'rushing_yards', 'rushing_tds', 'receptions']
        self.stat_columns = [
            'carries', 'rushing_yards', 'rushing_tds', 'rushing_fumbles',
            'receptions', 'targets', 'receiving_yards', 'receiving_tds',
            'rushing_first_downs', 'receiving_first_downs'
        ]

    def get_target_columns(self) -> List[str]:
        return self.target_columns

    def create_features(self, data: Dict[str, pd.DataFrame], player_id: str,
                       week: int, season: int) -> pd.DataFrame:
        """Create RB-specific features"""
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
                (weekly_stats['position'] == 'RB')
            ].sort_values(['season', 'week'])

            if player_stats.empty:
                logger.warning(f"No RB stats found for player {player_id}")
                return pd.DataFrame()

            # Create base features
            features = {}

            # Historical performance features
            features.update(self._create_historical_features(player_stats))

            # Recent form features
            features.update(self._create_recent_form_features(player_stats))

            # Backfield competition features
            features.update(self._create_backfield_features(player_stats, weekly_stats))

            # Opponent-specific features
            if not schedules.empty:
                upcoming_game = schedules[
                    (schedules['season'] == season) &
                    (schedules['week'] == week)
                ]
                if not upcoming_game.empty:
                    opponent_team = self._get_opponent_team(upcoming_game.iloc[0], player_stats.iloc[-1]['recent_team'])
                    features.update(self._create_opponent_features(player_stats, schedules, opponent_team))

            # Game script features
            game_data = self._gather_game_data(schedules, weather, odds, player_id, week, season)
            features.update(self.create_situational_features(game_data))
            features.update(self._create_game_script_features(game_data))

            # Injury features
            features.update(self.create_injury_features(injuries, player_id,
                                                      player_stats.iloc[-1]['recent_team'], 'RB'))

            # Depth chart features
            features.update(self.create_depth_chart_features(depth_charts, player_id, 'RB'))

            # RB-specific advanced features
            features.update(self._create_rb_specific_features(player_stats, data))

            # Convert to DataFrame
            result_df = pd.DataFrame([features])
            result_df['player_id'] = player_id
            result_df['week'] = week
            result_df['season'] = season

            # Fill missing values
            result_df = self.fill_missing_values(result_df)

            logger.info(f"Created {len(features)} RB features for player {player_id}")
            return result_df

        except Exception as e:
            logger.error(f"Error creating RB features for player {player_id}: {e}")
            return pd.DataFrame()

    def _create_historical_features(self, player_stats: pd.DataFrame) -> Dict[str, float]:
        """Create historical performance features"""
        features = {}

        if len(player_stats) >= 8:
            # Season averages
            current_season_stats = player_stats[player_stats['season'] == player_stats['season'].max()]
            if not current_season_stats.empty:
                for col in self.stat_columns:
                    if col in current_season_stats.columns:
                        features[f"{col}_season_avg"] = current_season_stats[col].mean()

            # Career averages
            career_stats = player_stats.tail(24)  # ~1.5 seasons
            for col in self.stat_columns:
                if col in career_stats.columns:
                    features[f"{col}_career_avg"] = career_stats[col].mean()

            # Efficiency metrics
            if 'rushing_yards' in career_stats.columns and 'carries' in career_stats.columns:
                ypc = career_stats['rushing_yards'] / (career_stats['carries'] + 1)
                features['yards_per_carry_career'] = ypc.mean()

            if 'receiving_yards' in career_stats.columns and 'receptions' in career_stats.columns:
                ypr = career_stats['receiving_yards'] / (career_stats['receptions'] + 1)
                features['yards_per_reception_career'] = ypr.mean()

            # Goal line usage
            goal_line_carries = career_stats[career_stats['rushing_tds'] > 0]['carries'].sum()
            total_carries = career_stats['carries'].sum()
            if total_carries > 0:
                features['goal_line_carry_rate'] = goal_line_carries / total_carries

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

            # Recent efficiency
            if 'rushing_yards' in recent_stats.columns and 'carries' in recent_stats.columns:
                recent_ypc = recent_stats['rushing_yards'] / (recent_stats['carries'] + 1)
                features['yards_per_carry_recent'] = recent_ypc.mean()

            # Workload trend
            if 'carries' in recent_stats.columns and 'targets' in recent_stats.columns:
                total_touches = recent_stats['carries'] + recent_stats['targets']
                if len(total_touches) >= 3:
                    workload_trend = np.polyfit(range(len(total_touches)), total_touches, 1)[0]
                    features['workload_trend'] = workload_trend

            # Red zone usage
            red_zone_carries = recent_stats[recent_stats['rushing_tds'] > 0]['carries'].sum()
            total_recent_carries = recent_stats['carries'].sum()
            if total_recent_carries > 0:
                features['recent_goal_line_usage'] = red_zone_carries / total_recent_carries

        return features

    def _create_backfield_features(self, player_stats: pd.DataFrame,
                                 all_weekly_stats: pd.DataFrame) -> Dict[str, float]:
        """Create backfield competition features"""
        features = {}

        if not player_stats.empty and not all_weekly_stats.empty:
            player_team = player_stats.iloc[-1]['recent_team']
            current_season = player_stats.iloc[-1]['season']

            # Get all RBs on the same team this season
            team_rbs = all_weekly_stats[
                (all_weekly_stats['recent_team'] == player_team) &
                (all_weekly_stats['position'] == 'RB') &
                (all_weekly_stats['season'] == current_season)
            ]

            if not team_rbs.empty:
                # Calculate player's share of team carries/targets
                player_recent = player_stats.tail(4)
                team_recent = team_rbs.groupby('week').agg({
                    'carries': 'sum',
                    'targets': 'sum',
                    'rushing_yards': 'sum'
                }).tail(4)

                if not player_recent.empty and not team_recent.empty:
                    player_carries = player_recent['carries'].sum()
                    team_carries = team_recent['carries'].sum()

                    if team_carries > 0:
                        features['carry_share'] = player_carries / team_carries

                    player_targets = player_recent['targets'].sum()
                    team_targets = team_recent['targets'].sum()

                    if team_targets > 0:
                        features['target_share'] = player_targets / team_targets

                # Number of active RBs (those with carries in recent weeks)
                active_rbs = team_rbs[team_rbs['carries'] > 0]['player_id'].nunique()
                features['backfield_competition'] = active_rbs

                # Check for committee backfield
                if team_carries > 0:
                    features['is_committee_backfield'] = 1 if features.get('carry_share', 0) < 0.6 else 0

        return features

    def _create_game_script_features(self, game_data: Dict[str, Any]) -> Dict[str, float]:
        """Create game script related features"""
        features = {}

        odds = game_data.get('odds', {})

        # Spread impact on running game
        spread = odds.get('spread', 0)
        features['favored_by'] = max(spread, 0)  # How much team is favored
        features['underdog_by'] = max(-spread, 0)  # How much team is underdog

        # Total points impact
        total_points = odds.get('total_points', 45)
        features['high_scoring_game'] = 1 if total_points > 47 else 0
        features['low_scoring_game'] = 1 if total_points < 42 else 0

        # Weather impact on running game
        weather = game_data.get('weather', {})
        wind_speed = weather.get('wind_speed', 0)
        precipitation = weather.get('precipitation', 0)

        # Weather favors running game
        features['weather_favors_running'] = 1 if (wind_speed > 15 or precipitation > 0.1) else 0

        return features

    def _create_rb_specific_features(self, player_stats: pd.DataFrame,
                                   data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """Create RB-specific advanced features"""
        features = {}

        if not player_stats.empty:
            recent_stats = player_stats.tail(8)  # Last 8 games

            # Receiving role
            if 'targets' in recent_stats.columns and 'receptions' in recent_stats.columns:
                catch_rate = recent_stats['receptions'] / (recent_stats['targets'] + 1)
                features['catch_rate'] = catch_rate.mean()

                # Third down receiving
                third_down_targets = recent_stats['targets'] * 0.3  # Estimate 30% on 3rd down
                features['third_down_receiving_role'] = third_down_targets.mean()

            # Power situations (goal line, short yardage)
            if 'rushing_tds' in recent_stats.columns and 'carries' in recent_stats.columns:
                power_carries = recent_stats['rushing_tds'] * 2  # Estimate 2 carries per TD
                total_carries = recent_stats['carries'].sum()

                if total_carries > 0:
                    features['power_situation_usage'] = power_carries.sum() / total_carries

            # Consistency metrics
            if 'carries' in recent_stats.columns:
                # Games with significant workload (10+ carries)
                significant_workload_games = (recent_stats['carries'] >= 10).sum()
                features['workload_consistency'] = significant_workload_games / len(recent_stats)

            # Fumble rate
            if 'rushing_fumbles' in recent_stats.columns and 'carries' in recent_stats.columns:
                total_fumbles = recent_stats['rushing_fumbles'].sum()
                total_touches = recent_stats['carries'].sum() + recent_stats.get('receptions', 0).sum()

                if total_touches > 0:
                    features['fumble_rate'] = total_fumbles / total_touches

            # Break-away ability (games with 20+ yard runs)
            if 'rushing_yards' in recent_stats.columns and 'carries' in recent_stats.columns:
                # Estimate break-away runs (if yards significantly exceed carries * 4)
                estimated_breakaways = recent_stats.apply(
                    lambda row: 1 if row['rushing_yards'] > row['carries'] * 6 else 0, axis=1
                ).sum()
                features['breakaway_ability'] = estimated_breakaways / len(recent_stats)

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
                game_data['is_home'] = True  # Placeholder
                game_data['is_division_game'] = game_row.get('division_game', False)

                # Check if prime time
                game_time = pd.to_datetime(game_row.get('gametime', '13:00'))
                game_data['is_prime_time'] = game_time.hour >= 20

        # Add weather data if available
        if not weather.empty:
            weather_row = weather.iloc[0]
            game_data['weather'] = weather_row.to_dict()

        # Add odds data if available
        if not odds.empty:
            odds_row = odds.iloc[0]
            game_data['odds'] = odds_row.to_dict()

        return game_data