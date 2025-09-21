#!/usr/bin/env python3
"""
Simple test to verify the API works with synthetic data
"""

import sys
import os
sys.path.append('src')

import logging
import pandas as pd
import numpy as np
from src.models.model_manager import NFLModelManager

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_synthetic_training_data():
    """Create synthetic training data that matches expected format"""
    
    # Create synthetic data for each position
    training_data = {}
    
    # QB data
    qb_data = []
    for i in range(100):  # 100 QB samples
        qb_data.append({
            'player_id': f'QB_{i:03d}',
            'position': 'QB',
            'season': 2023,
            'week': np.random.randint(1, 18),
            # Features (simplified)
            'attempts_recent_avg': np.random.normal(35, 5),
            'passing_yards_recent_avg': np.random.normal(250, 50),
            'passing_tds_recent_avg': np.random.normal(2, 0.5),
            'is_home': np.random.choice([0, 1]),
            'total_points': np.random.normal(24, 6),
            'yards_per_attempt': np.random.normal(7.5, 1),
            # Targets
            'target_attempts': np.random.normal(35, 5),
            'target_passing_yards': np.random.normal(250, 50),
            'target_passing_tds': np.random.normal(2, 0.5),
        })
    
    training_data['QB'] = pd.DataFrame(qb_data)
    
    # RB data
    rb_data = []
    for i in range(100):  # 100 RB samples
        rb_data.append({
            'player_id': f'RB_{i:03d}',
            'position': 'RB',
            'season': 2023,
            'week': np.random.randint(1, 18),
            # Features
            'carries_recent_avg': np.random.normal(15, 3),
            'rushing_yards_recent_avg': np.random.normal(70, 20),
            'rushing_tds_recent_avg': np.random.normal(0.8, 0.3),
            'receptions_recent_avg': np.random.normal(3, 1),
            'is_home': np.random.choice([0, 1]),
            'total_points': np.random.normal(24, 6),
            # Targets
            'target_carries': np.random.normal(15, 3),
            'target_rushing_yards': np.random.normal(70, 20),
            'target_rushing_tds': np.random.normal(0.8, 0.3),
            'target_receptions': np.random.normal(3, 1),
        })
    
    training_data['RB'] = pd.DataFrame(rb_data)
    
    # WR data
    wr_data = []
    for i in range(100):  # 100 WR samples
        wr_data.append({
            'player_id': f'WR_{i:03d}',
            'position': 'WR',
            'season': 2023,
            'week': np.random.randint(1, 18),
            # Features
            'targets_recent_avg': np.random.normal(8, 2),
            'receptions_recent_avg': np.random.normal(5, 1.5),
            'receiving_yards_recent_avg': np.random.normal(65, 20),
            'receiving_tds_recent_avg': np.random.normal(0.5, 0.3),
            'is_home': np.random.choice([0, 1]),
            'total_points': np.random.normal(24, 6),
            # Targets
            'target_targets': np.random.normal(8, 2),
            'target_receptions': np.random.normal(5, 1.5),
            'target_receiving_yards': np.random.normal(65, 20),
            'target_receiving_tds': np.random.normal(0.5, 0.3),
        })
    
    training_data['WR'] = pd.DataFrame(wr_data)
    
    return training_data

def test_synthetic_training():
    """Test model training with synthetic data"""
    try:
        logger.info("Creating synthetic training data...")
        training_data = create_synthetic_training_data()
        
        logger.info("Initializing Model Manager...")
        manager = NFLModelManager()
        
        logger.info("Training models with synthetic data...")
        results = manager.train_all_models(training_data, save_models=True)
        
        logger.info(f"Training completed successfully!")
        for position, position_results in results.items():
            logger.info(f"{position}: {len(position_results)} models trained")
            for target, metrics in position_results.items():
                if 'ensemble_mae' in metrics:
                    logger.info(f"  {target}: MAE = {metrics['ensemble_mae']:.3f}")
        
        return True
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_synthetic_training()
    if success:
        print("\n✅ Synthetic training completed successfully!")
        print("The API should now work for model training and predictions.")
    else:
        print("\n❌ Training failed. Check the logs above.")