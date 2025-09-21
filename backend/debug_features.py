#!/usr/bin/env python3
"""
Debug script to see what features are being created for different players
"""

import sys
import os
sys.path.append('src')

import requests
import json

# Test different players and weeks
base_url = "http://localhost:8000"

def test_different_predictions():
    """Test predictions for different players and weeks"""
    
    # Get some players first
    response = requests.post(f"{base_url}/players/search", json={
        "query": "josh allen",
        "limit": 3
    })
    
    if response.status_code != 200:
        print("Failed to get players")
        return
        
    players = response.json()['players']
    
    # Test different scenarios
    test_cases = [
        {"player": players[0], "week": 1, "season": 2024},
        {"player": players[0], "week": 4, "season": 2024},
        {"player": players[0], "week": 8, "season": 2024},
        {"player": players[1] if len(players) > 1 else players[0], "week": 4, "season": 2024},
    ]
    
    print("Testing predictions for different players/weeks:")
    print("=" * 60)
    
    for i, test_case in enumerate(test_cases):
        player = test_case["player"]
        week = test_case["week"]
        season = test_case["season"]
        
        print(f"\nTest {i+1}: {player['display_name']} ({player['position']}) - Week {week}")
        
        response = requests.post(f"{base_url}/predict", json={
            "player_id": player['player_id'],
            "position": player['position'],
            "week": week,
            "season": season
        })
        
        if response.status_code == 200:
            data = response.json()
            predictions = data['predictions']
            
            # Show predictions
            for stat, pred_data in predictions.items():
                prediction = pred_data['prediction']
                confidence = pred_data['confidence']
                print(f"  {stat}: {prediction:.1f} (confidence: {confidence:.1f}%)")
        else:
            print(f"  Error: {response.status_code}")
            print(f"  {response.text}")

if __name__ == "__main__":
    test_different_predictions()