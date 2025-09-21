#!/usr/bin/env python3
"""
Test simple prediction with a known player
"""

import sys
import os
sys.path.append('src')

import requests
import json

# Test the API endpoints
base_url = "http://localhost:8000"

def test_player_search():
    """Test player search"""
    print("Testing player search...")
    
    response = requests.post(f"{base_url}/players/search", json={
        "query": "josh",
        "limit": 5
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"Found {data['count']} players")
        for player in data['players'][:3]:
            print(f"  - {player['display_name']} ({player['position']}) - ID: {player['player_id']}")
        return data['players'][0] if data['players'] else None
    else:
        print(f"Search failed: {response.status_code}")
        return None

def test_model_status():
    """Test model status"""
    print("\nTesting model status...")
    
    response = requests.get(f"{base_url}/models/status")
    
    if response.status_code == 200:
        data = response.json()
        print(f"Total models: {data['total_models']}")
        print(f"Trained models: {data['trained_models']}")
        return True
    else:
        print(f"Status check failed: {response.status_code}")
        return False

def test_prediction(player):
    """Test prediction for a player"""
    if not player:
        print("No player to test prediction")
        return
        
    print(f"\nTesting prediction for {player['display_name']}...")
    
    response = requests.post(f"{base_url}/predict", json={
        "player_id": player['player_id'],
        "position": player['position'],
        "week": 4,
        "season": 2024
    })
    
    if response.status_code == 200:
        data = response.json()
        print("Prediction successful!")
        print(f"Player: {data['player_id']}")
        print(f"Predictions: {list(data['predictions'].keys())}")
    else:
        print(f"Prediction failed: {response.status_code}")
        print(f"Error: {response.text}")

if __name__ == "__main__":
    # Test the API
    player = test_player_search()
    test_model_status()
    test_prediction(player)