import nfl_data_py as nfl
import pandas as pd
from typing import List, Optional, Dict, Any
import logging
from datetime import datetime, timedelta
import pytz

logger = logging.getLogger(__name__)


class NFLDataCollector:
    """Collector for NFL data using nfl-data-py library"""

    def __init__(self):
        self.current_season = datetime.now().year
        if datetime.now().month < 9:  # Before September
            self.current_season -= 1

    def get_weekly_stats(self, years: List[int], position: Optional[str] = None) -> pd.DataFrame:
        """Get weekly player statistics"""
        try:
            logger.info(f"Fetching weekly stats for years: {years}")
            data = nfl.import_weekly_data(years=years)

            if position:
                data = data[data['position'] == position]

            # Filter to skill positions
            skill_positions = ['QB', 'RB', 'WR', 'TE']
            data = data[data['position'].isin(skill_positions)]

            logger.info(f"Retrieved {len(data)} weekly stat records")
            return data

        except Exception as e:
            logger.error(f"Error fetching weekly stats: {e}")
            raise

    def get_seasonal_stats(self, years: List[int], position: Optional[str] = None) -> pd.DataFrame:
        """Get seasonal player statistics"""
        try:
            logger.info(f"Fetching seasonal stats for years: {years}")
            data = nfl.import_seasonal_data(years=years)

            # Seasonal data doesn't have position, so we need to merge with roster data
            logger.info("Merging seasonal stats with roster data to get positions...")
            rosters = nfl.import_weekly_rosters(years=years)
            
            # Get unique player-season-position combinations, handling duplicates
            player_positions = rosters[['player_id', 'season', 'position']].drop_duplicates()
            
            # Remove any remaining duplicates by keeping the first occurrence
            player_positions = player_positions.groupby(['player_id', 'season']).first().reset_index()
            
            # Merge seasonal stats with position info
            data = data.merge(player_positions, on=['player_id', 'season'], how='left')

            if position:
                data = data[data['position'] == position]

            # Filter to skill positions
            skill_positions = ['QB', 'RB', 'WR', 'TE']
            data = data[data['position'].isin(skill_positions)]

            logger.info(f"Retrieved {len(data)} seasonal stat records")
            return data

        except Exception as e:
            logger.error(f"Error fetching seasonal stats: {e}")
            raise

    def get_rosters(self, years: List[int]) -> pd.DataFrame:
        """Get team rosters"""
        try:
            logger.info(f"Fetching rosters for years: {years}")
            data = nfl.import_weekly_rosters(years=years)

            # Filter to skill positions
            skill_positions = ['QB', 'RB', 'WR', 'TE']
            data = data[data['position'].isin(skill_positions)]

            logger.info(f"Retrieved {len(data)} roster records")
            return data

        except Exception as e:
            logger.error(f"Error fetching rosters: {e}")
            raise

    def get_injury_report(self, years: List[int]) -> pd.DataFrame:
        """Get injury reports"""
        try:
            logger.info(f"Fetching injury reports for years: {years}")
            data = nfl.import_injuries(years=years)

            logger.info(f"Retrieved {len(data)} injury records")
            return data

        except Exception as e:
            logger.error(f"Error fetching injury reports: {e}")
            raise

    def get_schedules(self, years: List[int]) -> pd.DataFrame:
        """Get game schedules"""
        try:
            logger.info(f"Fetching schedules for years: {years}")
            data = nfl.import_schedules(years=years)

            logger.info(f"Retrieved {len(data)} schedule records")
            return data

        except Exception as e:
            logger.error(f"Error fetching schedules: {e}")
            raise

    def get_team_desc(self) -> pd.DataFrame:
        """Get team descriptions and info"""
        try:
            logger.info("Fetching team descriptions")
            data = nfl.import_team_desc()

            logger.info(f"Retrieved {len(data)} team records")
            return data

        except Exception as e:
            logger.error(f"Error fetching team descriptions: {e}")
            raise

    def get_depth_charts(self, years: List[int]) -> pd.DataFrame:
        """Get depth charts"""
        try:
            logger.info(f"Fetching depth charts for years: {years}")
            data = nfl.import_depth_charts(years=years)

            # Filter to skill positions
            skill_positions = ['QB', 'RB', 'WR', 'TE']
            data = data[data['position'].isin(skill_positions)]

            logger.info(f"Retrieved {len(data)} depth chart records")
            return data

        except Exception as e:
            logger.error(f"Error fetching depth charts: {e}")
            raise

    def get_current_week(self) -> int:
        """Get current NFL week"""
        try:
            # NFL season typically starts first week of September
            season_start = datetime(self.current_season, 9, 1, tzinfo=pytz.UTC)
            now = datetime.now(pytz.UTC)

            if now < season_start:
                return 1

            # Calculate weeks since season start
            weeks_passed = (now - season_start).days // 7

            # NFL regular season is 18 weeks
            current_week = min(weeks_passed + 1, 18)
            return current_week

        except Exception as e:
            logger.error(f"Error calculating current week: {e}")
            return 1

    def search_players(self, name: str, position: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search for players by name"""
        try:
            # Get current roster data - use players data instead for search
            rosters = nfl.import_players()

            # Filter by name (case insensitive partial match)
            matches = rosters[
                rosters['display_name'].str.contains(name, case=False, na=False)
            ]

            if position:
                matches = matches[matches['position'] == position]

            # Convert to list of dictionaries
            result = []
            for _, player in matches.iterrows():
                result.append({
                    'player_id': player.get('gsis_id'),
                    'name': player.get('display_name'),
                    'position': player.get('position'),
                    'team': player.get('team_abbr'),
                    'jersey_number': player.get('jersey_number'),
                    'height': player.get('height'),
                    'weight': player.get('weight'),
                    'years_exp': player.get('years_exp'),
                })

            logger.info(f"Found {len(result)} players matching '{name}'")
            return result

        except Exception as e:
            logger.error(f"Error searching players: {e}")
            return []