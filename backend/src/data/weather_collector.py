import requests
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime, timedelta
import json

logger = logging.getLogger(__name__)


class WeatherCollector:
    """Collector for weather data using OpenWeatherMap API"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.base_url = "https://api.openweathermap.org/data/2.5"

        # NFL stadium locations (lat, lon)
        self.stadium_locations = {
            'ARI': (33.5276, -112.2626),  # State Farm Stadium
            'ATL': (33.7554, -84.4006),   # Mercedes-Benz Stadium
            'BAL': (39.2779, -76.6227),   # M&T Bank Stadium
            'BUF': (42.7738, -78.7870),   # Highmark Stadium
            'CAR': (35.2258, -80.8528),   # Bank of America Stadium
            'CHI': (41.8623, -87.6167),   # Soldier Field
            'CIN': (39.0955, -84.5161),   # Paycor Stadium
            'CLE': (41.5061, -81.6995),   # Cleveland Browns Stadium
            'DAL': (32.7480, -97.0934),   # AT&T Stadium
            'DEN': (39.7439, -105.0201),  # Empower Field at Mile High
            'DET': (42.3400, -83.0456),   # Ford Field (dome)
            'GB': (44.5013, -88.0622),    # Lambeau Field
            'HOU': (29.6847, -95.4107),   # NRG Stadium
            'IND': (39.7601, -86.1638),   # Lucas Oil Stadium (dome)
            'JAX': (30.3240, -81.6374),   # TIAA Bank Field
            'KC': (39.0489, -94.4839),    # Arrowhead Stadium
            'LV': (36.0909, -115.1834),   # Allegiant Stadium (dome)
            'LAC': (33.8644, -118.2611),  # SoFi Stadium (dome)
            'LAR': (33.8644, -118.2611),  # SoFi Stadium (dome)
            'MIA': (25.9580, -80.2389),   # Hard Rock Stadium
            'MIN': (44.9778, -93.2581),   # U.S. Bank Stadium (dome)
            'NE': (42.0909, -71.2643),    # Gillette Stadium
            'NO': (29.9511, -90.0812),    # Caesars Superdome (dome)
            'NYG': (40.8128, -74.0742),   # MetLife Stadium
            'NYJ': (40.8128, -74.0742),   # MetLife Stadium
            'PHI': (39.9008, -75.1675),   # Lincoln Financial Field
            'PIT': (40.4469, -80.0158),   # Heinz Field
            'SF': (37.4030, -121.9698),   # Levi's Stadium
            'SEA': (47.5952, -122.3316),  # Lumen Field
            'TB': (27.9759, -82.5033),    # Raymond James Stadium
            'TEN': (36.1665, -86.7713),   # Nissan Stadium
            'WAS': (38.9076, -76.8645),   # FedExField
        }

        # Dome stadiums (weather doesn't matter)
        self.dome_stadiums = {'DET', 'IND', 'LV', 'LAC', 'LAR', 'MIN', 'NO'}

    def _make_request(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Make API request to OpenWeatherMap"""
        if not self.api_key:
            logger.warning("Weather API key not provided")
            return {}

        params['appid'] = self.api_key
        params['units'] = 'imperial'  # Fahrenheit, mph
        url = f"{self.base_url}/{endpoint}"

        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            return response.json()

        except requests.exceptions.RequestException as e:
            logger.error(f"Error making weather API request: {e}")
            return {}

    def get_current_weather(self, team: str) -> Dict[str, Any]:
        """Get current weather for team's stadium"""
        if team in self.dome_stadiums:
            return {
                'team': team,
                'dome': True,
                'temperature': 72,
                'humidity': 50,
                'wind_speed': 0,
                'wind_direction': 0,
                'precipitation': 0,
                'weather_condition': 'Clear',
                'visibility': 10
            }

        if team not in self.stadium_locations:
            logger.warning(f"Stadium location not found for team: {team}")
            return {}

        lat, lon = self.stadium_locations[team]

        try:
            params = {'lat': lat, 'lon': lon}
            data = self._make_request("weather", params)

            if not data:
                return {}

            weather_info = {
                'team': team,
                'dome': False,
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'wind_speed': data['wind']['speed'],
                'wind_direction': data['wind'].get('deg', 0),
                'precipitation': data.get('rain', {}).get('1h', 0) + data.get('snow', {}).get('1h', 0),
                'weather_condition': data['weather'][0]['main'],
                'visibility': data.get('visibility', 10000) / 1609.34,  # Convert to miles
                'timestamp': datetime.utcnow().isoformat()
            }

            logger.info(f"Retrieved current weather for {team}")
            return weather_info

        except Exception as e:
            logger.error(f"Error fetching current weather for {team}: {e}")
            return {}

    def get_forecast_weather(self, team: str, game_date: datetime) -> Dict[str, Any]:
        """Get weather forecast for game date"""
        if team in self.dome_stadiums:
            return {
                'team': team,
                'dome': True,
                'temperature': 72,
                'humidity': 50,
                'wind_speed': 0,
                'wind_direction': 0,
                'precipitation': 0,
                'weather_condition': 'Clear',
                'visibility': 10
            }

        if team not in self.stadium_locations:
            logger.warning(f"Stadium location not found for team: {team}")
            return {}

        lat, lon = self.stadium_locations[team]

        try:
            params = {'lat': lat, 'lon': lon}
            data = self._make_request("forecast", params)

            if not data:
                return {}

            # Find forecast closest to game time
            target_timestamp = game_date.timestamp()
            closest_forecast = None
            min_time_diff = float('inf')

            for forecast in data['list']:
                forecast_timestamp = forecast['dt']
                time_diff = abs(forecast_timestamp - target_timestamp)

                if time_diff < min_time_diff:
                    min_time_diff = time_diff
                    closest_forecast = forecast

            if not closest_forecast:
                return {}

            weather_info = {
                'team': team,
                'dome': False,
                'temperature': closest_forecast['main']['temp'],
                'humidity': closest_forecast['main']['humidity'],
                'wind_speed': closest_forecast['wind']['speed'],
                'wind_direction': closest_forecast['wind'].get('deg', 0),
                'precipitation': closest_forecast.get('rain', {}).get('3h', 0) + closest_forecast.get('snow', {}).get('3h', 0),
                'weather_condition': closest_forecast['weather'][0]['main'],
                'visibility': 10,  # Forecast doesn't include visibility
                'forecast_timestamp': datetime.fromtimestamp(closest_forecast['dt']).isoformat(),
                'game_date': game_date.isoformat()
            }

            logger.info(f"Retrieved forecast weather for {team} on {game_date}")
            return weather_info

        except Exception as e:
            logger.error(f"Error fetching forecast weather for {team}: {e}")
            return {}

    def get_historical_weather(self, team: str, game_date: datetime) -> Dict[str, Any]:
        """Get historical weather data for a past game"""
        if team in self.dome_stadiums:
            return {
                'team': team,
                'dome': True,
                'temperature': 72,
                'humidity': 50,
                'wind_speed': 0,
                'wind_direction': 0,
                'precipitation': 0,
                'weather_condition': 'Clear',
                'visibility': 10
            }

        if team not in self.stadium_locations:
            logger.warning(f"Stadium location not found for team: {team}")
            return {}

        lat, lon = self.stadium_locations[team]
        timestamp = int(game_date.timestamp())

        try:
            params = {'lat': lat, 'lon': lon, 'dt': timestamp}
            data = self._make_request("onecall/timemachine", params)

            if not data:
                return {}

            current = data.get('current', {})
            weather_info = {
                'team': team,
                'dome': False,
                'temperature': current.get('temp', 70),
                'humidity': current.get('humidity', 50),
                'wind_speed': current.get('wind_speed', 0),
                'wind_direction': current.get('wind_deg', 0),
                'precipitation': current.get('rain', {}).get('1h', 0) + current.get('snow', {}).get('1h', 0),
                'weather_condition': current.get('weather', [{}])[0].get('main', 'Clear'),
                'visibility': current.get('visibility', 10000) / 1609.34,
                'game_date': game_date.isoformat()
            }

            logger.info(f"Retrieved historical weather for {team} on {game_date}")
            return weather_info

        except Exception as e:
            logger.error(f"Error fetching historical weather for {team}: {e}")
            return {}

    def process_weather_for_ml(self, weather_data: List[Dict[str, Any]]) -> pd.DataFrame:
        """Process weather data for machine learning features"""
        try:
            df = pd.DataFrame(weather_data)

            if df.empty:
                return df

            # Create derived features
            df['is_dome'] = df['dome']
            df['temp_category'] = pd.cut(df['temperature'],
                                       bins=[-20, 32, 50, 70, 85, 120],
                                       labels=['Freezing', 'Cold', 'Cool', 'Mild', 'Hot'])

            df['wind_category'] = pd.cut(df['wind_speed'],
                                       bins=[0, 5, 10, 15, 50],
                                       labels=['Calm', 'Light', 'Moderate', 'Strong'])

            df['precipitation_category'] = pd.cut(df['precipitation'],
                                                bins=[0, 0.01, 0.1, 0.5, 10],
                                                labels=['None', 'Light', 'Moderate', 'Heavy'])

            # Weather impact score (higher = worse for passing)
            df['weather_impact_score'] = 0
            df.loc[df['wind_speed'] > 15, 'weather_impact_score'] += 2
            df.loc[df['wind_speed'] > 10, 'weather_impact_score'] += 1
            df.loc[df['precipitation'] > 0.1, 'weather_impact_score'] += 2
            df.loc[df['temperature'] < 32, 'weather_impact_score'] += 1
            df.loc[df['is_dome'], 'weather_impact_score'] = 0

            logger.info(f"Processed weather data for {len(df)} records")
            return df

        except Exception as e:
            logger.error(f"Error processing weather for ML: {e}")
            return pd.DataFrame()