#!/usr/bin/env python3
"""
Simple test for basic feature creation
"""

import sys
import os
import pandas as pd
sys.path.append('src')

from src.data.data_pipeline import DataPipeline

def test_basic_feature_creation():
    """Test basic feature creation without complex logic"""
    print("Testing basic feature creation...")

    try:
        # Get data
        pipeline = DataPipeline()
        data = pipeline.collect_current_week_data()
        weekly_stats = data['recent_stats']

        # Filter for QB Aaron Rodgers
        player_id = '00-0023459'
        player_stats = weekly_stats[
            (weekly_stats['player_id'] == player_id) &
            (weekly_stats['position'] == 'QB')
        ].sort_values(['season', 'week'])

        print(f"Player stats found: {not player_stats.empty}")
        print(f"Number of games: {len(player_stats)}")

        if not player_stats.empty:
            # Create simple features manually
            features = {}

            # Basic stats from most recent game
            latest_game = player_stats.iloc[-1]
            features['player_id'] = latest_game['player_id']
            features['latest_passing_yards'] = latest_game['passing_yards']
            features['latest_passing_tds'] = latest_game['passing_tds']
            features['latest_attempts'] = latest_game['attempts']

            # Simple averages from last 3 games
            recent_3 = player_stats.tail(3)
            features['avg_passing_yards_3'] = recent_3['passing_yards'].mean()
            features['avg_passing_tds_3'] = recent_3['passing_tds'].mean()
            features['avg_attempts_3'] = recent_3['attempts'].mean()

            # Simple season averages
            season_stats = player_stats[player_stats['season'] == 2024]
            if not season_stats.empty:
                features['season_avg_passing_yards'] = season_stats['passing_yards'].mean()
                features['season_avg_passing_tds'] = season_stats['passing_tds'].mean()
                features['season_avg_attempts'] = season_stats['attempts'].mean()

            # Convert to DataFrame
            features_df = pd.DataFrame([features])

            print(f"Successfully created {len(features)} features")
            print("Features:")
            for feature, value in features.items():
                print(f"  {feature}: {value}")

            return True

        else:
            print("No player stats found")
            return False

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_feature_creation()
    print(f"\nBasic feature creation test: {'PASSED' if success else 'FAILED'}")