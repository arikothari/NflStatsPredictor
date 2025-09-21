import requests
import pandas as pd
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime, timedelta
from src.config import settings

logger = logging.getLogger(__name__)


class OddsCollector:
    """Collector for NFL odds data using The Odds API"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.odds_api_key
        self.base_url = "https://api.the-odds-api.com/v4"
        self.sport = "americanfootball_nfl"

    def _make_request(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Make API request to The Odds API"""
        if not self.api_key:
            raise ValueError("Odds API key not provided")

        params['apiKey'] = self.api_key
        url = f"{self.base_url}/{endpoint}"

        try:
            response = requests.get(url, params=params)
            response.raise_for_status()

            # Log remaining requests
            remaining_requests = response.headers.get('x-requests-remaining')
            logger.info(f"Odds API requests remaining: {remaining_requests}")

            return response.json()

        except requests.exceptions.RequestException as e:
            logger.error(f"Error making odds API request: {e}")
            raise

    def get_current_odds(self, markets: List[str] = None) -> pd.DataFrame:
        """Get current NFL odds"""
        if markets is None:
            markets = ['h2h', 'spreads', 'totals']

        try:
            params = {
                'regions': 'us',
                'markets': ','.join(markets),
                'oddsFormat': 'american',
                'dateFormat': 'iso'
            }

            data = self._make_request(f"sports/{self.sport}/odds", params)

            # Convert to DataFrame
            odds_data = []
            for game in data:
                game_info = {
                    'game_id': game['id'],
                    'sport_key': game['sport_key'],
                    'sport_title': game['sport_title'],
                    'commence_time': game['commence_time'],
                    'home_team': game['home_team'],
                    'away_team': game['away_team']
                }

                # Extract bookmaker odds
                for bookmaker in game.get('bookmakers', []):
                    bookmaker_name = bookmaker['key']

                    for market in bookmaker.get('markets', []):
                        market_key = market['key']

                        for outcome in market.get('outcomes', []):
                            odds_entry = game_info.copy()
                            odds_entry.update({
                                'bookmaker': bookmaker_name,
                                'market': market_key,
                                'name': outcome['name'],
                                'price': outcome['price'],
                                'point': outcome.get('point')  # For spreads/totals
                            })
                            odds_data.append(odds_entry)

            df = pd.DataFrame(odds_data)
            logger.info(f"Retrieved {len(df)} odds records")
            return df

        except Exception as e:
            logger.error(f"Error fetching current odds: {e}")
            raise

    def get_historical_odds(self, date: str, markets: List[str] = None) -> pd.DataFrame:
        """Get historical NFL odds for a specific date"""
        if markets is None:
            markets = ['h2h', 'spreads', 'totals']

        try:
            params = {
                'regions': 'us',
                'markets': ','.join(markets),
                'oddsFormat': 'american',
                'dateFormat': 'iso',
                'date': date
            }

            data = self._make_request(f"sports/{self.sport}/odds-history", params)

            # Convert to DataFrame (similar structure to current odds)
            odds_data = []
            for game in data:
                game_info = {
                    'game_id': game['id'],
                    'sport_key': game['sport_key'],
                    'sport_title': game['sport_title'],
                    'commence_time': game['commence_time'],
                    'home_team': game['home_team'],
                    'away_team': game['away_team']
                }

                for bookmaker in game.get('bookmakers', []):
                    bookmaker_name = bookmaker['key']

                    for market in bookmaker.get('markets', []):
                        market_key = market['key']

                        for outcome in market.get('outcomes', []):
                            odds_entry = game_info.copy()
                            odds_entry.update({
                                'bookmaker': bookmaker_name,
                                'market': market_key,
                                'name': outcome['name'],
                                'price': outcome['price'],
                                'point': outcome.get('point')
                            })
                            odds_data.append(odds_entry)

            df = pd.DataFrame(odds_data)
            logger.info(f"Retrieved {len(df)} historical odds records for {date}")
            return df

        except Exception as e:
            logger.error(f"Error fetching historical odds for {date}: {e}")
            raise

    def get_sports_list(self) -> List[Dict[str, Any]]:
        """Get list of available sports"""
        try:
            data = self._make_request("sports", {'all': 'true'})
            logger.info(f"Retrieved {len(data)} sports")
            return data

        except Exception as e:
            logger.error(f"Error fetching sports list: {e}")
            raise

    def process_odds_for_ml(self, odds_df: pd.DataFrame) -> pd.DataFrame:
        """Process odds data for machine learning features"""
        try:
            # Calculate implied probabilities
            def american_to_probability(odds):
                if odds > 0:
                    return 100 / (odds + 100)
                else:
                    return abs(odds) / (abs(odds) + 100)

            odds_df['implied_probability'] = odds_df['price'].apply(american_to_probability)

            # Pivot to get market-specific features
            processed_data = []

            for game_id in odds_df['game_id'].unique():
                game_odds = odds_df[odds_df['game_id'] == game_id]
                game_info = game_odds.iloc[0]

                game_features = {
                    'game_id': game_id,
                    'commence_time': game_info['commence_time'],
                    'home_team': game_info['home_team'],
                    'away_team': game_info['away_team']
                }

                # Extract spread
                spread_data = game_odds[game_odds['market'] == 'spreads']
                if not spread_data.empty:
                    home_spread = spread_data[spread_data['name'] == game_info['home_team']]
                    if not home_spread.empty:
                        game_features['home_spread'] = home_spread['point'].iloc[0]

                # Extract total
                total_data = game_odds[game_odds['market'] == 'totals']
                if not total_data.empty:
                    over_total = total_data[total_data['name'] == 'Over']
                    if not over_total.empty:
                        game_features['total_points'] = over_total['point'].iloc[0]

                # Extract moneyline implied probabilities
                ml_data = game_odds[game_odds['market'] == 'h2h']
                if not ml_data.empty:
                    home_ml = ml_data[ml_data['name'] == game_info['home_team']]
                    away_ml = ml_data[ml_data['name'] == game_info['away_team']]

                    if not home_ml.empty:
                        game_features['home_win_probability'] = home_ml['implied_probability'].iloc[0]
                    if not away_ml.empty:
                        game_features['away_win_probability'] = away_ml['implied_probability'].iloc[0]

                processed_data.append(game_features)

            result_df = pd.DataFrame(processed_data)
            logger.info(f"Processed odds for {len(result_df)} games")
            return result_df

        except Exception as e:
            logger.error(f"Error processing odds for ML: {e}")
            raise