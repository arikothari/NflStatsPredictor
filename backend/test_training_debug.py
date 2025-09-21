#!/usr/bin/env python3
"""
Debug script to test model training step by step
"""

import sys
import os
sys.path.append('src')

import logging
from src.models.model_manager import NFLModelManager

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_model_training():
    """Test model training with detailed error reporting"""
    try:
        logger.info("Initializing Model Manager...")
        manager = NFLModelManager()
        
        logger.info("Testing data collection...")
        # Try to collect just a small amount of data first
        try:
            training_data = manager.prepare_training_data(
                seasons=[2023],  # Just one recent season
                min_games=1      # Lower threshold
            )
            logger.info(f"Successfully prepared training data: {list(training_data.keys())}")
            
            for position, data in training_data.items():
                logger.info(f"{position}: {len(data)} samples")
                
        except Exception as e:
            logger.error(f"Data preparation failed: {e}")
            import traceback
            traceback.print_exc()
            return
        
        logger.info("Testing model training...")
        try:
            results = manager.train_all_models(training_data, save_models=False)
            logger.info(f"Training completed successfully: {results}")
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            import traceback
            traceback.print_exc()
            return
            
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_training()