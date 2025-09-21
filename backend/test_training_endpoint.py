#!/usr/bin/env python3
"""
Test the training endpoint
"""

import requests
import json

def test_training_endpoint():
    """Test the /models/train endpoint"""
    url = "http://localhost:8000/models/train"
    
    payload = {
        "seasons": [2023, 2024],
        "min_games": 3
    }
    
    print("Testing training endpoint...")
    print(f"URL: {url}")
    print(f"Payload: {json.dumps(payload, indent=2)}")
    
    try:
        response = requests.post(url, json=payload, timeout=300)  # 5 minute timeout
        
        print(f"\nResponse Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Training successful!")
            print(f"Message: {data.get('message', 'No message')}")
            if 'results' in data:
                print("Results:")
                for position, models in data['results'].items():
                    print(f"  {position}: {len(models)} models trained")
        else:
            print("❌ Training failed!")
            print(f"Error: {response.text}")
            
    except requests.exceptions.Timeout:
        print("⏰ Request timed out (training takes a while)")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_training_endpoint()