from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any
import logging
import sys
import os
import pandas as pd
import nfl_data_py as nfl

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from .models import *
from .dependencies import get_model_manager, get_data_pipeline, validate_position
from ..models.model_manager import NFLModelManager
from ..data.data_pipeline import DataPipeline

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="NFL Stats Predictor API",
    description="Machine learning API for predicting NFL player statistics",
    version="1.0.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://localhost:5173"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# All Pydantic models are now imported from .models

# API Routes

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "NFL Stats Predictor API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "active"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    from datetime import datetime
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/models/status", response_model=ModelStatus)
async def get_model_status(manager: NFLModelManager = Depends(get_model_manager)):
    """Get the status of all ML models"""
    try:
        status = manager.get_model_status()
        return ModelStatus(**status)
    except Exception as e:
        logger.error(f"Error getting model status: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/train", response_model=TrainingStatus)
async def train_models(
    request: TrainingRequest,
    manager: NFLModelManager = Depends(get_model_manager)
):
    """Train all ML models with historical data using simple feature engineering"""
    try:
        logger.info(f"Starting model training with simple features...")

        # Use our working simple feature training approach
        from ..features.simple_features import SimpleFeatureEngineer
        import nfl_data_py as nfl
        
        # Get NFL data directly (this works)
        logger.info("Loading NFL weekly stats...")
        weekly_stats = nfl.import_weekly_data(years=[2022, 2023, 2024])
        logger.info(f"Loaded {len(weekly_stats)} weekly stat records")
        
        feature_engineer = SimpleFeatureEngineer()
        training_data = {}
        
        for position in ['QB', 'RB', 'WR']:
            logger.info(f"Processing {position} data...")
            
            # Filter for position
            position_stats = weekly_stats[weekly_stats['position'] == position].copy()
            if position_stats.empty:
                continue
                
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
                        continue
            
            if training_samples:
                training_data[position] = pd.DataFrame(training_samples)
                logger.info(f"Created {len(training_samples)} {position} training samples")

        if not training_data:
            return TrainingStatus(
                success=False,
                message="No training data could be created"
            )

        # Train all models
        results = manager.train_all_models(training_data, save_models=True)

        return TrainingStatus(
            success=True,
            message=f"Successfully trained models for {len(results)} positions using real NFL data",
            results=results
        )

    except Exception as e:
        logger.error(f"Error training models: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/players/search")
async def search_players(
    request: PlayerSearchRequest,
    pipeline: DataPipeline = Depends(get_data_pipeline)
):
    """Search for players by name"""
    try:
        # Use data pipeline to search players
        players = pipeline.search_players(
            query=request.query,
            position=request.position,
            limit=request.limit
        )

        if players.empty:
            return {"players": [], "count": 0}

        # Convert to response format
        player_list = []
        for _, player in players.iterrows():
            player_list.append(PlayerInfo(
                player_id=player['player_id'],
                display_name=player['display_name'],
                position=player['position'],
                team=player.get('team', player.get('recent_team', 'Unknown')),
                season=player.get('season', 2024)
            ))

        return {
            "players": player_list,
            "count": len(player_list)
        }

    except Exception as e:
        logger.error(f"Error searching players: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict", response_model=PredictionResponse)
async def predict_player_stats(
    request: PlayerRequest,
    manager: NFLModelManager = Depends(get_model_manager)
):
    """Make predictions for a specific player"""
    try:
        # Validate position using dependency function
        validate_position(request.position)

        # Make prediction
        prediction = manager.predict_player(
            player_id=request.player_id,
            position=request.position,
            week=request.week,
            season=request.season
        )

        return PredictionResponse(**prediction)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch")
async def predict_multiple_players(
    players: List[PlayerRequest],
    manager: NFLModelManager = Depends(get_model_manager)
):
    """Make predictions for multiple players"""
    try:
        if len(players) > 50:  # Limit batch size
            raise HTTPException(
                status_code=400,
                detail="Batch size limited to 50 players"
            )

        # Convert to format expected by model manager
        player_data = []
        for player in players:
            player_data.append({
                'player_id': player.player_id,
                'position': player.position
            })

        # Use the same week/season for all (from first request)
        week = players[0].week
        season = players[0].season

        # Make predictions
        predictions = manager.predict_multiple_players(
            players=player_data,
            week=week,
            season=season
        )

        return {
            "predictions": predictions,
            "count": len(predictions),
            "week": week,
            "season": season
        }

    except Exception as e:
        logger.error(f"Error making batch predictions: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/{position}/performance")
async def get_model_performance(
    position: str,
    manager: NFLModelManager = Depends(get_model_manager)
):
    """Get performance metrics for models of a specific position"""
    try:
        # Validate position
        validate_position(position)

        performance = manager.get_model_performance(position)
        return performance

    except Exception as e:
        logger.error(f"Error getting model performance: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/{position}/{target_stat}/features")
async def get_feature_importance(
    position: str,
    target_stat: str,
    manager: NFLModelManager = Depends(get_model_manager)
):
    """Get feature importance for a specific model"""
    try:
        importance = manager.get_feature_importance(position, target_stat)

        if not importance:
            raise HTTPException(
                status_code=404,
                detail=f"Model not found or not trained: {position} {target_stat}"
            )

        # Sort by importance
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)

        return {
            "position": position,
            "target_stat": target_stat,
            "feature_importance": dict(sorted_features),
            "top_10": dict(sorted_features[:10])
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting feature importance: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)