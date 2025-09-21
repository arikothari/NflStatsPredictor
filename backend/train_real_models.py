#!/usr/bin/env python3
"""
Train models with real NFL data for accurate predictions
"""

import sys
import os
sys.path.append('src')

import logging
import pandas as pd
import numpy as np
from src.models.model_manager import NFLModelManager
from src.data.data_pipeline import DataPipeline
from src.features.simple_features import SimpleFeatureEngineer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_real_training_data():
    """Create training data from real NFL stats"""
    logger.info("Creating training data from real NFL stats...")
    
    # Initialize data pipeline
    pipeline = DataPipeline()
    feature_engineer = SimpleFeatureEngineer()
    
    # Collect historical data (2022-2024 for faster training)
    historical_data = pipeline.collect_historical_data(start_year=2022, end_year=2024)
    
    training_data = {}
    
    for position in ['QB', 'RB', 'WR']:
        logger.info(f"Processing {position} data...")
        
        # Get weekly stats for this position
        weekly_stats = historical_data.get('weekly_stats', pd.DataFrame())
        if weekly_stats.empty:
            logger.warning(f"No weekly stats available")
            continue
            
        position_stats = weekly_stats[weekly_stats['position'] == position]
        if position_stats.empty:
            logger.warning(f"No {position} stats found")
            continue
            
        logger.info(f"Found {len(position_stats)} {position} stat records")
        
        # Create training samples
        training_samples = []
        
        # Group by player to create features and targets
        for player_id, player_data in position_stats.groupby('player_id'):
            if len(player_data) < 3:  # Need at least 3 games
                continue
                
            # Sort by week
            player_data = player_data.sort_values('week')
            
            # Create training samples using rolling windows
            for i in range(2, len(player_data)):  # Start from 3rd game
                # Use previous games as features
                feature_data = player_data.iloc[:i]
                target_game = player_data.iloc[i]
                
                try:
                    # Create features using the feature engineer
                    mock_data = {
                        'recent_stats': feature_data,
                        'weekly_stats': feature_data
                    }
                    
                    features_df = feature_engineer.create_features(
                        data=mock_data,
                        player_id=player_id,
                        position=position,
                        week=int(target_game['week']),
                        season=int(target_game['season'])
                    )
                    
                    if features_df.empty:
                        continue
                    
                    # Add target values
                    sample = features_df.iloc[0].to_dict()
                    sample['player_id'] = player_id
                    sample['position'] = position
                    sample['season'] = target_game['season']
                    sample['week'] = target_game['week']
                    
                    # Add position-specific targets
                    if position == 'QB':
                        sample['target_attempts'] = target_game.get('attempts', 0)
                        sample['target_passing_yards'] = target_game.get('passing_yards', 0)
                        sample['target_passing_tds'] = target_game.get('passing_tds', 0)
                    elif position == 'RB':
                        sample['target_carries'] = target_game.get('carries', 0)
                        sample['target_rushing_yards'] = target_game.get('rushing_yards', 0)
                        sample['target_rushing_tds'] = target_game.get('rushing_tds', 0)
                        sample['target_receptions'] = target_game.get('receptions', 0)
                    elif position == 'WR':
                        sample['target_targets'] = target_game.get('targets', 0)
                        sample['target_receptions'] = target_game.get('receptions', 0)
                        sample['target_receiving_yards'] = target_game.get('receiving_yards', 0)
                        sample['target_receiving_tds'] = target_game.get('receiving_tds', 0)
                    
                    training_samples.append(sample)
                    
                except Exception as e:
                    logger.debug(f"Error creating sample for {player_id}: {e}")
                    continue
        
        if training_samples:
            training_data[position] = pd.DataFrame(training_samples)
            logger.info(f"Created {len(training_samples)} {position} training samples")
        else:
            logger.warning(f"No training samples created for {position}")
    
    return training_data

def train_real_models():
    """Train models with real NFL data"""
    try:
        # Create training data
        training_data = create_real_training_data()
        
        if not training_data:
            logger.error("No training data created")
            return False
        
        # Initialize model manager
        logger.info("Initializing Model Manager...")
        manager = NFLModelManager()
        
        # Train models
        logger.info("Training models with real NFL data...")
        results = manager.train_all_models(training_data, save_models=True)
        
        logger.info("Training completed successfully!")
        for position, position_results in results.items():
            logger.info(f"{position}: {len(position_results)} models trained")
            for target, metrics in position_results.items():
                if 'ensemble_mae' in metrics:
                    logger.info(f"  {target}: MAE = {metrics['ensemble_mae']:.3f}, R² = {metrics.get('ensemble_r2', 0):.3f}")
        
        return True
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = train_real_models()
    if success:
        print("\n✅ Real NFL data training completed successfully!")
        print("The API will now provide predictions based on actual player performance!")
    else:
        print("\n❌ Training failed. Check the logs above.")