import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging
from .base_features import BaseFeatureEngineer

logger = logging.getLogger(__name__)


class WRFeatureEngineer(BaseFeatureEngineer):
    """Feature engineering for wide receivers"""

    def __init__(self):
        super().__init__()
        self.target_columns = ['targets', 'receptions', 'receiving_yards', 'receiving_tds']
        self.stat_columns = [
            'targets', 'receptions', 'receiving_yards', 'receiving_tds',
            'receiving_fumbles', 'receiving_air_yards', 'receiving_yards_after_catch',
            'receiving_first_downs', 'target_share', 'air_yards_share'
        ]

    def get_target_columns(self) -> List[str]:
        return self.target_columns

    def create_features(self, data: Dict[str, pd.DataFrame], player_id: str,
                       week: int, season: int) -> pd.DataFrame:
        """Create WR-specific features"""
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
                (weekly_stats['position'] == 'WR')
            ].sort_values(['season', 'week'])

            if player_stats.empty:
                logger.warning(f"No WR stats found for player {player_id}")
                return pd.DataFrame()

            # Create base features
            features = {}

            # Historical performance features
            features.update(self._create_historical_features(player_stats))

            # Recent form features
            features.update(self._create_recent_form_features(player_stats))

            # Target competition features
            features.update(self._create_target_competition_features(player_stats, weekly_stats))

            # QB connection features
            features.update(self._create_qb_connection_features(player_stats, weekly_stats))

            # Opponent-specific features
            if not schedules.empty:
                upcoming_game = schedules[
                    (schedules['season'] == season) &
                    (schedules['week'] == week)
                ]
                if not upcoming_game.empty:
                    opponent_team = self._get_opponent_team(upcoming_game.iloc[0], player_stats.iloc[-1]['recent_team'])
                    features.update(self._create_opponent_features(player_stats, schedules, opponent_team))
                    features.update(self._create_coverage_matchup_features(opponent_team))

            # Game script features
            game_data = self._gather_game_data(schedules, weather, odds, player_id, week, season)
            features.update(self.create_situational_features(game_data))
            features.update(self._create_game_script_features(game_data))

            # Injury features
            features.update(self.create_injury_features(injuries, player_id,
                                                      player_stats.iloc[-1]['recent_team'], 'WR'))

            # Depth chart features
            features.update(self.create_depth_chart_features(depth_charts, player_id, 'WR'))

            # WR-specific advanced features
            features.update(self._create_wr_specific_features(player_stats, data))

            # Convert to DataFrame
            result_df = pd.DataFrame([features])
            result_df['player_id'] = player_id
            result_df['week'] = week
            result_df['season'] = season

            # Fill missing values
            result_df = self.fill_missing_values(result_df)

            logger.info(f"Created {len(features)} WR features for player {player_id}")
            return result_df

        except Exception as e:
            logger.error(f"Error creating WR features for player {player_id}: {e}")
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
            if 'receiving_yards' in career_stats.columns and 'receptions' in career_stats.columns:
                ypr = career_stats['receiving_yards'] / (career_stats['receptions'] + 1)
                features['yards_per_reception_career'] = ypr.mean()

            if 'receptions' in career_stats.columns and 'targets' in career_stats.columns:
                catch_rate = career_stats['receptions'] / (career_stats['targets'] + 1)
                features['catch_rate_career'] = catch_rate.mean()

            # Target share consistency
            if 'target_share' in career_stats.columns:
                features['target_share_avg'] = career_stats['target_share'].mean()
                features['target_share_consistency'] = 1 / (1 + career_stats['target_share'].std())

            # Red zone usage
            red_zone_tds = career_stats['receiving_tds'].sum()
            total_targets = career_stats['targets'].sum()
            if total_targets > 0:
                features['red_zone_td_rate'] = red_zone_tds / total_targets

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
            if 'receiving_yards' in recent_stats.columns and 'receptions' in recent_stats.columns:
                recent_ypr = recent_stats['receiving_yards'] / (recent_stats['receptions'] + 1)
                features['yards_per_reception_recent'] = recent_ypr.mean()

            if 'receptions' in recent_stats.columns and 'targets' in recent_stats.columns:
                recent_catch_rate = recent_stats['receptions'] / (recent_stats['targets'] + 1)
                features['catch_rate_recent'] = recent_catch_rate.mean()

            # Target trend
            if 'targets' in recent_stats.columns and len(recent_stats) >= 3:
                targets_trend = np.polyfit(range(len(recent_stats)), recent_stats['targets'], 1)[0]
                features['targets_trend'] = targets_trend

            # Air yards vs YAC
            if 'receiving_air_yards' in recent_stats.columns and 'receiving_yards_after_catch' in recent_stats.columns:
                air_yards_pct = recent_stats['receiving_air_yards'] / (
                    recent_stats['receiving_air_yards'] + recent_stats['receiving_yards_after_catch'] + 1
                )
                features['air_yards_percentage_recent'] = air_yards_pct.mean()

        return features

    def _create_target_competition_features(self, player_stats: pd.DataFrame,
                                          all_weekly_stats: pd.DataFrame) -> Dict[str, float]:
        """Create target competition features"""
        features = {}

        if not player_stats.empty and not all_weekly_stats.empty:
            player_team = player_stats.iloc[-1]['recent_team']
            current_season = player_stats.iloc[-1]['season']

            # Get all WRs on the same team this season
            team_wrs = all_weekly_stats[
                (all_weekly_stats['recent_team'] == player_team) &
                (all_weekly_stats['position'].isin(['WR', 'TE'])) &
                (all_weekly_stats['season'] == current_season)
            ]

            if not team_wrs.empty:
                # Calculate player's share of team targets
                player_recent = player_stats.tail(4)
                team_recent = team_wrs.groupby('week').agg({
                    'targets': 'sum',
                    'receiving_yards': 'sum',
                    'receiving_tds': 'sum'
                }).tail(4)

                if not player_recent.empty and not team_recent.empty:
                    player_targets = player_recent['targets'].sum()
                    team_targets = team_recent['targets'].sum()

                    if team_targets > 0:
                        features['team_target_share'] = player_targets / team_targets

                    # Air yards share
                    if 'receiving_air_yards' in player_recent.columns:
                        player_air_yards = player_recent['receiving_air_yards'].sum()
                        team_air_yards = team_wrs.tail(len(team_wrs) // 4)['receiving_air_yards'].sum()

                        if team_air_yards > 0:
                            features['team_air_yards_share'] = player_air_yards / team_air_yards

                # Number of active pass catchers
                active_receivers = team_wrs[team_wrs['targets'] > 0]['player_id'].nunique()
                features['receiving_corps_competition'] = active_receivers

                # Check for WR1 status
                if team_targets > 0:
                    features['is_wr1'] = 1 if features.get('team_target_share', 0) > 0.25 else 0

        return features

    def _create_qb_connection_features(self, player_stats: pd.DataFrame,
                                     all_weekly_stats: pd.DataFrame) -> Dict[str, float]:
        """Create QB connection features"""
        features = {}

        if not player_stats.empty and not all_weekly_stats.empty:
            player_team = player_stats.iloc[-1]['recent_team']
            current_season = player_stats.iloc[-1]['season']

            # Get team's QB stats
            team_qb_stats = all_weekly_stats[
                (all_weekly_stats['recent_team'] == player_team) &
                (all_weekly_stats['position'] == 'QB') &
                (all_weekly_stats['season'] == current_season)
            ].tail(4)  # Last 4 games

            if not team_qb_stats.empty:
                # QB passing volume
                features['qb_passing_attempts_avg'] = team_qb_stats['passing_attempts'].mean()
                features['qb_passing_yards_avg'] = team_qb_stats['passing_yards'].mean()

                # QB accuracy
                if 'completions' in team_qb_stats.columns and 'passing_attempts' in team_qb_stats.columns:
                    qb_completion_pct = team_qb_stats['completions'] / team_qb_stats['passing_attempts']
                    features['qb_completion_percentage'] = qb_completion_pct.mean()

                # QB under pressure
                if 'sacks' in team_qb_stats.columns:
                    features['qb_sacks_per_game'] = team_qb_stats['sacks'].mean()

                # QB red zone efficiency
                if 'passing_tds' in team_qb_stats.columns:
                    features['qb_passing_tds_avg'] = team_qb_stats['passing_tds'].mean()

                # Player's share of QB's production
                player_recent = player_stats.tail(4)
                if not player_recent.empty:
                    player_targets = player_recent['targets'].sum()
                    qb_attempts = team_qb_stats['passing_attempts'].sum()

                    if qb_attempts > 0:
                        features['player_qb_target_share'] = player_targets / qb_attempts

        return features

    def _create_coverage_matchup_features(self, opponent_team: str) -> Dict[str, float]:
        """Create coverage matchup features (simplified)"""
        features = {}

        # This would ideally use defensive back rankings, coverage schemes, etc.
        # For now, we'll use simplified team defensive rankings
        defensive_rankings = {
            'BUF': 0.2, 'NE': 0.3, 'MIA': 0.5, 'NYJ': 0.4,  # AFC East
            'BAL': 0.1, 'CIN': 0.6, 'CLE': 0.4, 'PIT': 0.3,  # AFC North
            'HOU': 0.5, 'IND': 0.7, 'JAX': 0.8, 'TEN': 0.6,  # AFC South
            'DEN': 0.4, 'KC': 0.3, 'LV': 0.7, 'LAC': 0.5,   # AFC West
            # NFC teams
            'DAL': 0.4, 'NYG': 0.6, 'PHI': 0.2, 'WAS': 0.8,  # NFC East
            'CHI': 0.5, 'DET': 0.6, 'GB': 0.7, 'MIN': 0.4,   # NFC North
            'ATL': 0.8, 'CAR': 0.5, 'NO': 0.3, 'TB': 0.6,    # NFC South
            'ARI': 0.7, 'LAR': 0.4, 'SF': 0.2, 'SEA': 0.5    # NFC West
        }

        # Lower number = better defense (harder matchup for WR)
        opponent_pass_defense_rank = defensive_rankings.get(opponent_team, 0.5)
        features['opponent_pass_defense_difficulty'] = opponent_pass_defense_rank
        features['favorable_matchup'] = 1 if opponent_pass_defense_rank > 0.6 else 0

        return features

    def _create_game_script_features(self, game_data: Dict[str, Any]) -> Dict[str, float]:
        """Create game script related features"""
        features = {}

        odds = game_data.get('odds', {})

        # Game script impact on passing volume
        total_points = odds.get('total_points', 45)
        features['high_scoring_game'] = 1 if total_points > 47 else 0
        features['expected_passing_volume'] = min(total_points / 45.0, 1.5)  # Normalized

        # Spread impact
        spread = odds.get('spread', 0)
        features['team_favored'] = 1 if spread > 3 else 0
        features['team_underdog'] = 1 if spread < -3 else 0

        # Weather impact on passing game
        weather = game_data.get('weather', {})
        wind_speed = weather.get('wind_speed', 0)
        precipitation = weather.get('precipitation', 0)

        features['weather_hurts_passing'] = 1 if (wind_speed > 15 or precipitation > 0.1) else 0
        features['dome_game'] = weather.get('dome', 0)

        return features

    def _create_wr_specific_features(self, player_stats: pd.DataFrame,
                                   data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """Create WR-specific advanced features"""
        features = {}

        if not player_stats.empty:
            recent_stats = player_stats.tail(8)  # Last 8 games

            # Route efficiency
            if 'receiving_air_yards' in recent_stats.columns and 'receiving_yards' in recent_stats.columns:
                # Routes run efficiency (simplified)
                air_yards_per_target = recent_stats['receiving_air_yards'] / (recent_stats['targets'] + 1)
                features['air_yards_per_target'] = air_yards_per_target.mean()

            # Red zone role
            if 'receiving_tds' in recent_stats.columns and 'targets' in recent_stats.columns:
                red_zone_target_rate = recent_stats['receiving_tds'] / (recent_stats['targets'] + 1)
                features['red_zone_target_rate'] = red_zone_target_rate.mean()

            # Consistency metrics
            if 'targets' in recent_stats.columns:
                # Games with significant targets (5+)
                significant_target_games = (recent_stats['targets'] >= 5).sum()
                features['target_consistency'] = significant_target_games / len(recent_stats)

                # Target floor (minimum targets in any game)
                features['target_floor'] = recent_stats['targets'].min()

            # Big play ability
            if 'receiving_yards' in recent_stats.columns and 'receptions' in recent_stats.columns:
                # Estimate big plays (20+ yards)
                estimated_big_plays = recent_stats.apply(
                    lambda row: max(0, row['receiving_yards'] - row['receptions'] * 8) // 12, axis=1
                ).sum()
                features['big_play_rate'] = estimated_big_plays / len(recent_stats)

            # Slot vs Outside (simplified estimation)
            if 'receiving_yards_after_catch' in recent_stats.columns and 'receiving_air_yards' in recent_stats.columns:
                yac_percentage = recent_stats['receiving_yards_after_catch'] / (
                    recent_stats['receiving_air_yards'] + recent_stats['receiving_yards_after_catch'] + 1
                )
                # Higher YAC% often indicates slot role
                features['estimated_slot_rate'] = min(yac_percentage.mean() * 2, 1.0)

            # Fumble rate
            if 'receiving_fumbles' in recent_stats.columns and 'receptions' in recent_stats.columns:
                total_fumbles = recent_stats['receiving_fumbles'].sum()
                total_receptions = recent_stats['receptions'].sum()

                if total_receptions > 0:
                    features['fumble_rate'] = total_fumbles / total_receptions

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