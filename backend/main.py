#!/usr/bin/env python3
"""
Main entry point for the NFL Stats Predictor API
"""

import sys
import os

# Add src to path
sys.path.append('src')

# Import and run the API
from src.api.main import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)