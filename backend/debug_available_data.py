#!/usr/bin/env python3
"""
Check what NFL data is actually available
"""

import nfl_data_py as nfl
import pandas as pd

def check_available_data():
    """Check what years of data are available"""
    
    print("=== CHECKING AVAILABLE NFL DATA ===")
    
    # Try different years
    years_to_test = [2023, 2024, 2025]
    
    for year in years_to_test:
        try:
            print(f"\n--- Testing {year} ---")
            weekly_data = nfl.import_weekly_data(years=[year])
            
            if not weekly_data.empty:
                print(f"✅ {year}: {len(weekly_data)} records available")
                print(f"   Weeks available: {sorted(weekly_data['week'].unique())}")
                print(f"   Latest week: Week {weekly_data['week'].max()}")
                
                # Check for recent players
                wr_data = weekly_data[weekly_data['position'] == 'WR']
                if not wr_data.empty:
                    print(f"   WR records: {len(wr_data)}")
                    
                    # Look for CeeDee Lamb specifically
                    ceedee = wr_data[wr_data['player_name'].str.contains('Lamb', case=False, na=False)]
                    if not ceedee.empty:
                        print(f"   CeeDee Lamb games: {len(ceedee)}")
                        if len(ceedee) > 0:
                            latest_game = ceedee.loc[ceedee['week'].idxmax()]
                            print(f"   Latest CeeDee game: Week {latest_game['week']} - {latest_game['receiving_yards']} yards")
            else:
                print(f"❌ {year}: No data available")
                
        except Exception as e:
            print(f"❌ {year}: Error - {e}")

if __name__ == "__main__":
    check_available_data()