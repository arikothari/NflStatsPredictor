#!/usr/bin/env python3
"""
Debug script to check weekly stats columns and sample data
"""

import nfl_data_py as nfl
import pandas as pd

print("Testing weekly stats data...")

try:
    weekly = nfl.import_weekly_data(years=[2024])
    print(f"Weekly data shape: {weekly.shape}")
    print("Columns:", list(weekly.columns))
    
    # Show sample QB data
    qb_data = weekly[weekly['position'] == 'QB'].head(3)
    print(f"\nSample QB data:")
    print(qb_data[['player_name', 'week', 'attempts', 'passing_yards', 'passing_tds']].to_string())
    
    # Show sample RB data
    rb_data = weekly[weekly['position'] == 'RB'].head(3)
    print(f"\nSample RB data:")
    print(rb_data[['player_name', 'week', 'carries', 'rushing_yards', 'rushing_tds', 'receptions']].to_string())
    
    # Show sample WR data
    wr_data = weekly[weekly['position'] == 'WR'].head(3)
    print(f"\nSample WR data:")
    print(wr_data[['player_name', 'week', 'targets', 'receptions', 'receiving_yards', 'receiving_tds']].to_string())
    
except Exception as e:
    print(f"Error: {e}")