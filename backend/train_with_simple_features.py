#!/usr/bin/env python3
"""
Train models with our improved simple feature engineering for realistic predictions
"""

import sys
import os
sys.path.append('src')

import logging
import pandas as pd
import numpy as np
import nfl_data_py as nfl
from src.models.model_manager import NFLModelManager
from src.features.simple_features import SimpleFeatureEngineer

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_training_data_with_simple_features():
    """Create training data using our simple feature engineering"""
    logger.info("Loading real NFL weekly stats...")
    
    # Get weekly stats directly
    weekly_stats = nfl.import_weekly_data(years=[2022, 2023, 2024])
    logger.info(f"Loaded {len(weekly_stats)} weekly stat records")
    
    feature_engineer = SimpleFeatureEngineer()
    training_data = {}
    
    for position in ['QB', 'RB', 'WR']:
        logger.info(f"Processing {position} data...")
        
        # Filter for position
        position_stats = weekly_stats[weekly_stats['position'] == position].copy()
        if position_stats.empty:
            logger.warning(f"No {position} stats found")
            continue
            
        logger.info(f"Found {len(position_stats)} {position} stat records")
        
        # Create training samples
        training_samples = []
        
        # Group by player to create features and targets
        for player_id, player_data in position_stats.groupby('player_id'):
            if len(player_data) < 4:  # Need at least 4 games
                continue
                
            # Sort by season and week
            player_data = player_data.sort_values(['season', 'week'])
            
            # Create training samples using rolling windows
            for i in range(3, len(player_data)):  # Start from 4th game
                # Use previous 3 games as features
                feature_data = player_data.iloc[i-3:i]
                target_game = player_data.iloc[i]
                
                try:
                    # Create features using our simple feature engineer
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
                    
                    # Add target values and metadata
                    sample = features_df.iloc[0].to_dict()
                    sample['player_id'] = player_id
                    sample['position'] = position
                    sample['season'] = target_game['season']
                    sample['week'] = target_game['week']
                    
                    # Add position-specific targets
                    if position == 'QB':
                        sample['target_attempts'] = float(target_game.get('attempts', 0) or 0)
                        sample['target_passing_yards'] = float(target_game.get('passing_yards', 0) or 0)
                        sample['target_passing_tds'] = float(target_game.get('passing_tds', 0) or 0)
                    elif position == 'RB':
                        sample['target_carries'] = float(target_game.get('carries', 0) or 0)
                        sample['target_rushing_yards'] = float(target_game.get('rushing_yards', 0) or 0)
                        sample['target_rushing_tds'] = float(target_game.get('rushing_tds', 0) or 0)
                        sample['target_receptions'] = float(target_game.get('receptions', 0) or 0)
                    elif position == 'WR':
                        sample['target_targets'] = float(target_game.get('targets', 0) or 0)
                        sample['target_receptions'] = float(target_game.get('receptions', 0) or 0)
                        sample['target_receiving_yards'] = float(target_game.get('receiving_yards', 0) or 0)
                        sample['target_receiving_tds'] = float(target_game.get('receiving_tds', 0) or 0)
                    
                    training_samples.append(sample)
                    
                except Exception as e:
                    logger.debug(f"Error creating sample for {player_id}: {e}")
                    continue
        
        if training_samples:
            training_data[position] = pd.DataFrame(training_samples)
            logger.info(f"Created {len(training_samples)} {position} training samples")
            
            # Show some sample stats for verification
            if position == 'QB':
                avg_attempts = training_data[position]['target_attempts'].mean()
                avg_yards = training_data[position]['target_passing_yards'].mean()
                logger.info(f"  Average QB stats: {avg_attempts:.1f} attempts, {avg_yards:.1f} yards")
            elif position == 'RB':
                avg_carries = training_data[position]['target_carries'].mean()
                avg_yards = training_data[position]['target_rushing_yards'].mean()
                logger.info(f"  Average RB stats: {avg_carries:.1f} carries, {avg_yards:.1f} yards")
            elif position == 'WR':
                avg_targets = training_data[position]['target_targets'].mean()
                avg_yards = training_data[position]['target_receiving_yards'].mean()
                logger.info(f"  Average WR stats: {avg_targets:.1f} targets, {avg_yards:.1f} yards")
        else:
            logger.warning(f"No training samples created for {position}")
    
    return training_data

def train_models_with_simple_features():
    """Train models with our simple feature engineering"""
    try:
        # Create training data
        training_data = create_training_data_with_simple_features()
        
        if not training_data:
            logger.error("No training data created")
            return False
        
        # Initialize model manager
        logger.info("Initializing Model Manager...")
        manager = NFLModelManager()
        
        # Train models
        logger.info("Training models with simple feature engineering...")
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
    success = train_models_with_simple_features()
    if success:
        print("\n✅ Training with simple features completed successfully!")
        print("🎯 Models are now aligned with the prediction feature format!")
        print("🏈 Predictions should now have realistic values and high confidence!")
    else:
        print("\n❌ Training failed. Check the logs above.")