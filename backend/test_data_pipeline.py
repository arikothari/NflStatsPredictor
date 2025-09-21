#!/usr/bin/env python3
"""
Test script for the NFL data collection pipeline
"""

import sys
import os
import pandas as pd
sys.path.append('src')

from src.data.nfl_data_collector import NFLDataCollector
from src.data.odds_collector import OddsCollector
from src.data.weather_collector import WeatherCollector
from src.data.data_pipeline import DataPipeline

import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_nfl_data_collector():
    """Test NFL data collection"""
    print("\n" + "="*50)
    print("TESTING NFL DATA COLLECTOR")
    print("="*50)

    collector = NFLDataCollector()

    try:
        # Test player search
        print("\n1. Testing player search...")
        players = collector.search_players("Josh Allen", "QB")
        print(f"Found {len(players)} players named Josh Allen (QB)")
        if players:
            print(f"First result: {players[0]}")

        # Test getting current week
        print("\n2. Testing current week...")
        current_week = collector.get_current_week()
        print(f"Current NFL week: {current_week}")

        # Test weekly stats (small sample)
        print("\n3. Testing weekly stats (2024 only)...")
        weekly_stats = collector.get_weekly_stats([2024])
        print(f"Retrieved {len(weekly_stats)} weekly stat records")
        if not weekly_stats.empty:
            print(f"Columns: {list(weekly_stats.columns)}")
            print(f"Sample QB stats:")
            qb_stats = weekly_stats[weekly_stats['position'] == 'QB'].head(3)
            print(qb_stats[['player_display_name', 'position', 'week', 'passing_yards', 'passing_tds']].to_string())

        # Test rosters
        print("\n4. Testing rosters (2024 only)...")
        rosters = collector.get_rosters([2024])
        print(f"Retrieved {len(rosters)} roster records")
        if not rosters.empty:
            print(f"Sample roster data:")
            print(f"Columns: {list(rosters.columns)}")
            # Use available columns for display
            display_cols = []
            if 'full_name' in rosters.columns:
                display_cols.append('full_name')
            elif 'player' in rosters.columns:
                display_cols.append('player')
            if 'position' in rosters.columns:
                display_cols.append('position')
            if 'team' in rosters.columns:
                display_cols.append('team')

            if display_cols:
                print(rosters[display_cols].head().to_string())

        print("\n✅ NFL data collector tests passed!")
        return True

    except Exception as e:
        print(f"\n❌ NFL data collector test failed: {e}")
        return False


def test_weather_collector():
    """Test weather data collection"""
    print("\n" + "="*50)
    print("TESTING WEATHER COLLECTOR")
    print("="*50)

    collector = WeatherCollector()  # No API key for now

    try:
        # Test dome detection
        print("\n1. Testing dome stadium detection...")
        dome_weather = collector.get_current_weather("DET")  # Ford Field is a dome
        print(f"Detroit (dome): {dome_weather}")

        # Test outdoor stadium (without API key, should handle gracefully)
        print("\n2. Testing outdoor stadium (without API key)...")
        outdoor_weather = collector.get_current_weather("GB")  # Lambeau Field is outdoor
        print(f"Green Bay (outdoor, no API key): {outdoor_weather}")

        print("\n✅ Weather collector tests passed!")
        return True

    except Exception as e:
        print(f"\n❌ Weather collector test failed: {e}")
        return False


def test_odds_collector():
    """Test odds data collection"""
    print("\n" + "="*50)
    print("TESTING ODDS COLLECTOR")
    print("="*50)

    collector = OddsCollector()  # No API key for now

    try:
        # Test without API key (should handle gracefully)
        print("\n1. Testing odds collection (without API key)...")
        try:
            odds = collector.get_current_odds()
            print(f"Retrieved {len(odds)} odds records")
        except ValueError as e:
            print(f"Expected error (no API key): {e}")

        # Test sports list
        print("\n2. Testing sports list (without API key)...")
        try:
            sports = collector.get_sports_list()
            print(f"Retrieved {len(sports)} sports")
        except ValueError as e:
            print(f"Expected error (no API key): {e}")

        print("\n✅ Odds collector tests passed!")
        return True

    except Exception as e:
        print(f"\n❌ Odds collector test failed: {e}")
        return False


def test_data_pipeline():
    """Test the main data pipeline"""
    print("\n" + "="*50)
    print("TESTING DATA PIPELINE")
    print("="*50)

    pipeline = DataPipeline()

    try:
        # Test current week data collection
        print("\n1. Testing current week data collection...")
        current_data = pipeline.collect_current_week_data()

        print(f"Current week: {current_data.get('current_week')}")
        print(f"Current rosters: {len(current_data.get('current_rosters', []))} records")
        print(f"Recent stats: {len(current_data.get('recent_stats', []))} records")
        print(f"Current schedule: {len(current_data.get('current_schedule', []))} games")
        print(f"Current weather: {len(current_data.get('current_weather', []))} records")

        # Test player recent stats
        print("\n2. Testing player recent stats...")
        if not current_data.get('current_rosters', pd.DataFrame()).empty:
            # Get a sample player ID
            sample_player = current_data['current_rosters'].iloc[0]
            player_id = sample_player['player_id']
            player_name = sample_player.get('player_name', sample_player.get('football_name', 'Unknown'))

            print(f"Testing with player: {player_name} ({player_id})")
            recent_stats = pipeline.get_player_recent_stats(player_id, weeks=4)
            print(f"Found {len(recent_stats)} recent stat records")

        print("\n✅ Data pipeline tests passed!")
        return True

    except Exception as e:
        print(f"\n❌ Data pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("STARTING NFL STATS PREDICTOR DATA PIPELINE TESTS")
    print("="*60)

    results = []

    # Run individual component tests
    results.append(test_nfl_data_collector())
    results.append(test_weather_collector())
    results.append(test_odds_collector())
    results.append(test_data_pipeline())

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = sum(results)
    total = len(results)

    print(f"Tests passed: {passed}/{total}")

    if passed == total:
        print("🎉 All tests passed! Data pipeline is ready.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")

    return passed == total


if __name__ == "__main__":
    main()