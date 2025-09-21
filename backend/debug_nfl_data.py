#!/usr/bin/env python3
"""
Debug script to check what columns are available in NFL data
"""

import nfl_data_py as nfl
import pandas as pd

print("Testing NFL data columns...")

# Check weekly data
print("\n=== Weekly Data Columns ===")
try:
    weekly = nfl.import_weekly_data(years=[2023])
    print(f"Weekly data shape: {weekly.shape}")
    print("Columns:", list(weekly.columns))
    print("\nSample data:")
    print(weekly.head(2))
except Exception as e:
    print(f"Error with weekly data: {e}")

# Check seasonal data
print("\n=== Seasonal Data Columns ===")
try:
    seasonal = nfl.import_seasonal_data(years=[2023])
    print(f"Seasonal data shape: {seasonal.shape}")
    print("Columns:", list(seasonal.columns))
    print("\nSample data:")
    print(seasonal.head(2))
except Exception as e:
    print(f"Error with seasonal data: {e}")