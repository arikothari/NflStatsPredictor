#!/usr/bin/env python3
"""
Test script for the NFL Stats Predictor API
"""

import sys
import os
import requests
import json
import time

# Add src to path
sys.path.append('src')

def test_api_endpoints():
    """Test all API endpoints"""
    base_url = "http://localhost:8000"

    print("🚀 Testing NFL Stats Predictor API")
    print("=" * 50)

    # Test 1: Root endpoint
    print("\n1. Testing root endpoint...")
    try:
        response = requests.get(f"{base_url}/")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except requests.exceptions.ConnectionError:
        print("❌ API server not running. Start with: python main.py")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

    # Test 2: Health check
    print("\n2. Testing health check...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test 3: Model status
    print("\n3. Testing model status...")
    try:
        response = requests.get(f"{base_url}/models/status")
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Total models: {data['total_models']}")
            print(f"Trained models: {data['trained_models']}")
        else:
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test 4: Player search
    print("\n4. Testing player search...")
    try:
        search_data = {
            "query": "Josh",
            "position": "QB",
            "limit": 5
        }
        response = requests.post(f"{base_url}/players/search", json=search_data)
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Found {data['count']} players")
            for player in data['players'][:3]:
                print(f"  - {player['display_name']} ({player['position']}) - {player['team']}")
        else:
            print(f"Error: {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test 5: Prediction (will likely fail without trained models)
    print("\n5. Testing prediction...")
    try:
        prediction_data = {
            "player_id": "00-0023459",  # Example player ID
            "position": "QB",
            "week": 4,
            "season": 2024
        }
        response = requests.post(f"{base_url}/predict", json=prediction_data)
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Prediction for {data['player_id']}:")
            for stat, pred in data['predictions'].items():
                print(f"  {stat}: {pred['prediction']:.2f} (confidence: {pred['confidence']:.3f})")
        else:
            print(f"Expected error (no trained models): {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")

    # Test 6: Model performance
    print("\n6. Testing model performance...")
    try:
        response = requests.get(f"{base_url}/models/QB/performance")
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print("QB model performance available")
        else:
            print(f"Expected error (no trained models): {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")

    print("\n" + "=" * 50)
    print("✅ API test completed!")
    print("Note: Some endpoints may fail without trained models - this is expected.")

    return True

if __name__ == "__main__":
    test_api_endpoints()