#!/usr/bin/env python3
"""
Debug script to check roster data columns
"""

import nfl_data_py as nfl
import pandas as pd

print("Testing roster data columns...")

try:
    rosters = nfl.import_weekly_rosters(years=[2024])
    print(f"Roster data shape: {rosters.shape}")
    print("Columns:", list(rosters.columns))
    print("\nSample data:")
    print(rosters.head(2))
    
    # Check for name-related columns
    name_cols = [col for col in rosters.columns if 'name' in col.lower()]
    print(f"\nName-related columns: {name_cols}")
    
except Exception as e:
    print(f"Error with roster data: {e}")