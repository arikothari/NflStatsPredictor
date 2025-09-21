#!/usr/bin/env python3
"""
Debug CeeDee Lamb's predictions to see why they're low
"""

import sys
import os
sys.path.append('src')

import logging
import pandas as pd
import nfl_data_py as nfl
from src.features.simple_features import SimpleFeatureEngineer
from src.data.data_pipeline import DataPipeline

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def debug_ceedee_lamb():
    """Debug CeeDee Lamb's recent stats and feature creation"""
    
    # Search for CeeDee Lamb
    pipeline = DataPipeline()
    
    print("=== SEARCHING FOR CEEDEE LAMB ===")
    search_results = pipeline.search_players("CeeDee Lamb", limit=5)
    print(f"Search results:\n{search_results}")
    
    if search_results.empty:
        print("❌ CeeDee Lamb not found in search")
        return
    
    # Get his player ID
    ceedee = search_results.iloc[0]
    player_id = ceedee['player_id']
    print(f"\n✅ Found CeeDee Lamb: {player_id}")
    
    # Get his recent stats
    print("\n=== RECENT STATS ===")
    weekly_stats = nfl.import_weekly_data(years=[2024])
    ceedee_stats = weekly_stats[weekly_stats['player_id'] == player_id].copy()
    
    if ceedee_stats.empty:
        print("❌ No recent stats found")
        return
    
    # Sort by week and show recent games
    ceedee_stats = ceedee_stats.sort_values('week')
    print(f"CeeDee Lamb 2024 stats:")
    print(ceedee_stats[['week', 'targets', 'receptions', 'receiving_yards', 'receiving_tds']].to_string())
    
    # Calculate his recent averages
    recent_games = ceedee_stats.tail(5)  # Last 5 games
    print(f"\n=== LAST 5 GAMES AVERAGES ===")
    print(f"Targets: {recent_games['targets'].mean():.1f}")
    print(f"Receptions: {recent_games['receptions'].mean():.1f}")
    print(f"Receiving Yards: {recent_games['receiving_yards'].mean():.1f}")
    print(f"Receiving TDs: {recent_games['receiving_tds'].mean():.2f}")
    
    # Test feature creation
    print("\n=== FEATURE CREATION TEST ===")
    feature_engineer = SimpleFeatureEngineer()
    
    # Mock current week data like the API does
    current_data = pipeline.collect_current_week_data()
    
    # Create features for CeeDee
    features_df = feature_engineer.create_features(
        data=current_data,
        player_id=player_id,
        position='WR',
        week=4,
        season=2024
    )
    
    if features_df.empty:
        print("❌ No features created")
        return
    
    print("✅ Features created:")
    for col, val in features_df.iloc[0].items():
        print(f"  {col}: {val:.2f}")
    
    # Compare with what we'd expect
    print(f"\n=== COMPARISON ===")
    print(f"Expected receiving_yards_recent_avg: ~{recent_games['receiving_yards'].mean():.1f}")
    print(f"Actual receiving_yards_recent_avg: {features_df.iloc[0].get('receiving_yards_recent_avg', 'N/A')}")

if __name__ == "__main__":
    debug_ceedee_lamb()