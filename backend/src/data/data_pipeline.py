import pandas as pd
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime, timedelta
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import pickle

from .nfl_data_collector import NFLDataCollector
from .odds_collector import OddsCollector
from .weather_collector import WeatherCollector

logger = logging.getLogger(__name__)


class DataPipeline:
    """Main data pipeline orchestrator"""

    def __init__(self, odds_api_key: Optional[str] = None, weather_api_key: Optional[str] = None):
        self.nfl_collector = NFLDataCollector()
        self.odds_collector = OddsCollector(odds_api_key)
        self.weather_collector = WeatherCollector(weather_api_key)
        self.data_dir = "backend/data"
        self.raw_data_dir = f"{self.data_dir}/raw"
        self.processed_data_dir = f"{self.data_dir}/processed"

        # Ensure directories exist
        os.makedirs(self.raw_data_dir, exist_ok=True)
        os.makedirs(self.processed_data_dir, exist_ok=True)

    def collect_historical_data(self, start_year: int = 2020, end_year: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Collect all historical data for training"""
        if end_year is None:
            end_year = datetime.now().year

        years = list(range(start_year, end_year + 1))
        logger.info(f"Collecting historical data for years: {years}")

        # Collect NFL data
        data = {}

        try:
            # Weekly stats for all positions
            logger.info("Collecting weekly player stats...")
            data['weekly_stats'] = self.nfl_collector.get_weekly_stats(years)
            self._save_raw_data(data['weekly_stats'], 'weekly_stats')

            # Seasonal stats
            logger.info("Collecting seasonal player stats...")
            data['seasonal_stats'] = self.nfl_collector.get_seasonal_stats(years)
            self._save_raw_data(data['seasonal_stats'], 'seasonal_stats')

            # Rosters
            logger.info("Collecting rosters...")
            data['rosters'] = self.nfl_collector.get_rosters(years)
            self._save_raw_data(data['rosters'], 'rosters')

            # Schedules
            logger.info("Collecting schedules...")
            data['schedules'] = self.nfl_collector.get_schedules(years)
            self._save_raw_data(data['schedules'], 'schedules')

            # Injury reports
            logger.info("Collecting injury reports...")
            data['injuries'] = self.nfl_collector.get_injury_report(years)
            self._save_raw_data(data['injuries'], 'injuries')

            # Depth charts
            logger.info("Collecting depth charts...")
            data['depth_charts'] = self.nfl_collector.get_depth_charts(years)
            self._save_raw_data(data['depth_charts'], 'depth_charts')

            # Team descriptions
            logger.info("Collecting team descriptions...")
            data['teams'] = self.nfl_collector.get_team_desc()
            self._save_raw_data(data['teams'], 'teams')

            logger.info("Historical data collection completed successfully")
            return data

        except Exception as e:
            logger.error(f"Error collecting historical data: {e}")
            raise

    def collect_current_week_data(self) -> Dict[str, Any]:
        """Collect data for current week predictions"""
        logger.info("Collecting current week data...")

        data = {}
        current_year = datetime.now().year
        # Use 2024 for now since 2025 NFL season hasn't started
        if current_year >= 2025:
            current_year = 2024

        try:
            # Current week number
            current_week = self.nfl_collector.get_current_week()
            data['current_week'] = current_week

            # Current season rosters
            data['current_rosters'] = self.nfl_collector.get_rosters([current_year])

            # All weekly stats for the season (for season averages)
            weekly_stats = self.nfl_collector.get_weekly_stats([current_year])
            data['weekly_stats'] = weekly_stats
            
            # Recent stats (last 4 weeks for rolling averages)
            if not weekly_stats.empty:
                recent_stats = weekly_stats[weekly_stats['week'] >= max(1, current_week - 4)]
            else:
                recent_stats = pd.DataFrame()
            data['recent_stats'] = recent_stats

            # Current week schedule
            schedule = self.nfl_collector.get_schedules([current_year])
            if not schedule.empty:
                current_schedule = schedule[schedule['week'] == current_week]
                data['current_schedule'] = current_schedule

                # Get odds for current week games
                try:
                    odds = self.odds_collector.get_current_odds()
                    data['current_odds'] = odds
                except Exception as e:
                    logger.warning(f"Could not fetch current odds: {e}")
                    data['current_odds'] = pd.DataFrame()

                # Get weather for current week games
                weather_data = []
                for _, game in current_schedule.iterrows():
                    if pd.notna(game.get('home_team')):
                        game_date = pd.to_datetime(game.get('gameday'))
                        weather = self.weather_collector.get_forecast_weather(
                            game['home_team'], game_date
                        )
                        if weather:
                            weather['game_id'] = game.get('game_id')
                            weather_data.append(weather)

                data['current_weather'] = pd.DataFrame(weather_data)

            # Current injury reports
            data['current_injuries'] = self.nfl_collector.get_injury_report([current_year])

            # Current depth charts
            data['current_depth_charts'] = self.nfl_collector.get_depth_charts([current_year])

            logger.info("Current week data collection completed")
            return data

        except Exception as e:
            logger.error(f"Error collecting current week data: {e}")
            raise

    def _save_raw_data(self, data: pd.DataFrame, name: str):
        """Save raw data to disk"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.raw_data_dir}/{name}_{timestamp}.pkl"

        try:
            with open(filename, 'wb') as f:
                pickle.dump(data, f)
            logger.info(f"Saved raw data: {filename}")

        except Exception as e:
            logger.error(f"Error saving raw data {name}: {e}")

    def _load_raw_data(self, name: str, latest: bool = True) -> Optional[pd.DataFrame]:
        """Load raw data from disk"""
        try:
            files = [f for f in os.listdir(self.raw_data_dir) if f.startswith(name)]
            if not files:
                return None

            if latest:
                files.sort(reverse=True)
                filename = files[0]
            else:
                filename = files[0]

            filepath = f"{self.raw_data_dir}/{filename}"
            with open(filepath, 'rb') as f:
                data = pickle.load(f)

            logger.info(f"Loaded raw data: {filepath}")
            return data

        except Exception as e:
            logger.error(f"Error loading raw data {name}: {e}")
            return None

    def get_player_recent_stats(self, player_id: str, weeks: int = 4) -> pd.DataFrame:
        """Get recent stats for a specific player"""
        try:
            # Load recent weekly stats
            recent_stats = self._load_raw_data('weekly_stats')
            if recent_stats is None:
                # Fallback to fresh data collection
                current_year = datetime.now().year
                recent_stats = self.nfl_collector.get_weekly_stats([current_year])

            # Filter for player and recent weeks
            current_week = self.nfl_collector.get_current_week()
            player_stats = recent_stats[
                (recent_stats['player_id'] == player_id) &
                (recent_stats['week'] >= max(1, current_week - weeks))
            ]

            logger.info(f"Retrieved {len(player_stats)} recent stat records for player {player_id}")
            return player_stats

        except Exception as e:
            logger.error(f"Error getting recent stats for player {player_id}: {e}")
            return pd.DataFrame()

    def get_matchup_history(self, player_id: str, opponent_team: str, years: int = 3) -> pd.DataFrame:
        """Get player's historical performance against specific opponent"""
        try:
            # Load historical data
            weekly_stats = self._load_raw_data('weekly_stats')
            schedules = self._load_raw_data('schedules')

            if weekly_stats is None or schedules is None:
                logger.warning("Historical data not available for matchup analysis")
                return pd.DataFrame()

            # Find games against opponent
            end_year = datetime.now().year
            start_year = end_year - years

            # Get player stats
            player_stats = weekly_stats[
                (weekly_stats['player_id'] == player_id) &
                (weekly_stats['season'] >= start_year)
            ]

            # Get schedule to find opponent matchups
            relevant_schedules = schedules[
                (schedules['season'] >= start_year) &
                ((schedules['home_team'] == opponent_team) | (schedules['away_team'] == opponent_team))
            ]

            # Join player stats with schedule to filter by opponent
            matchup_stats = player_stats.merge(
                relevant_schedules[['game_id', 'home_team', 'away_team']],
                on='game_id',
                how='inner'
            )

            # Filter for games against the specific opponent
            matchup_stats = matchup_stats[
                ((matchup_stats['home_team'] == opponent_team) & (matchup_stats['recent_team'] != opponent_team)) |
                ((matchup_stats['away_team'] == opponent_team) & (matchup_stats['recent_team'] != opponent_team))
            ]

            logger.info(f"Found {len(matchup_stats)} matchup records for player {player_id} vs {opponent_team}")
            return matchup_stats

        except Exception as e:
            logger.error(f"Error getting matchup history for player {player_id} vs {opponent_team}: {e}")
            return pd.DataFrame()

    def refresh_data(self):
        """Refresh all data for the current season"""
        logger.info("Refreshing current season data...")

        try:
            current_year = datetime.now().year

            # Refresh current season data
            weekly_stats = self.nfl_collector.get_weekly_stats([current_year])
            self._save_raw_data(weekly_stats, 'weekly_stats_current')

            rosters = self.nfl_collector.get_rosters([current_year])
            self._save_raw_data(rosters, 'rosters_current')

            injuries = self.nfl_collector.get_injury_report([current_year])
            self._save_raw_data(injuries, 'injuries_current')

            logger.info("Data refresh completed successfully")

        except Exception as e:
            logger.error(f"Error refreshing data: {e}")
            raise

    def search_players(self, query: str, position: Optional[str] = None, limit: int = 10) -> pd.DataFrame:
        """Search for players by name"""
        try:
            logger.info(f"Searching for players with query: '{query}'")

            # Get recent roster data
            current_year = datetime.now().year
            rosters = self.nfl_collector.get_rosters([current_year])

            if rosters.empty:
                logger.warning("No roster data available for player search")
                return pd.DataFrame()

            # Search logic
            search_query = query.lower()

            # Create searchable name field using actual column names
            rosters['searchable_name'] = (
                rosters['player_name'].fillna('').str.lower() + ' ' +
                rosters['first_name'].fillna('').str.lower() + ' ' +
                rosters['last_name'].fillna('').str.lower()
            )

            # Filter by name match
            mask = rosters['searchable_name'].str.contains(search_query, case=False, na=False)

            # Filter by position if specified
            if position:
                position_mask = rosters['position'] == position.upper()
                mask = mask & position_mask

            # Apply filters
            results = rosters[mask]

            # Select relevant columns and rename for API compatibility
            results = results.copy()
            results['display_name'] = results['player_name']  # Create display_name from player_name
            
            columns = ['player_id', 'display_name', 'first_name', 'last_name', 'position', 'team', 'season']
            available_columns = [col for col in columns if col in results.columns]
            results = results[available_columns]

            # Remove duplicates and limit results
            results = results.drop_duplicates(subset=['player_id'])
            results = results.head(limit)

            logger.info(f"Found {len(results)} players matching query '{query}'")
            return results

        except Exception as e:
            logger.error(f"Error searching players: {e}")
            return pd.DataFrame()