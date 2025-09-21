"""
Pydantic models for API requests and responses
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

class PlayerRequest(BaseModel):
    """Request model for single player prediction"""
    player_id: str = Field(..., description="NFL player ID")
    position: str = Field(..., description="Player position (QB, RB, WR)")
    week: int = Field(..., ge=1, le=18, description="NFL week (1-18)")
    season: int = Field(default=2024, ge=2020, le=2030, description="NFL season year")

class PlayerSearchRequest(BaseModel):
    """Request model for player search"""
    query: str = Field(..., min_length=2, description="Player name search query")
    position: Optional[str] = Field(None, description="Filter by position")
    limit: int = Field(default=10, ge=1, le=50, description="Maximum results to return")

class TrainingRequest(BaseModel):
    """Request model for model training"""
    seasons: Optional[List[int]] = Field(None, description="List of seasons to include in training")
    min_games: int = Field(default=5, ge=1, description="Minimum games for player inclusion")

class StatPrediction(BaseModel):
    """Individual stat prediction"""
    prediction: float
    confidence: float
    individual_models: Dict[str, float]

class PredictionResponse(BaseModel):
    """Response model for player predictions"""
    player_id: str
    position: str
    week: int
    season: int
    predictions: Dict[str, StatPrediction]
    features_created: int
    timestamp: str

class PlayerInfo(BaseModel):
    """Player information model"""
    player_id: str
    display_name: str
    position: str
    team: str
    season: int

class PlayerSearchResponse(BaseModel):
    """Response model for player search"""
    players: List[PlayerInfo]
    count: int

class ModelStatus(BaseModel):
    """Model status information"""
    total_models: int
    trained_models: int
    positions: Dict[str, Dict[str, Any]]

class TrainingStatus(BaseModel):
    """Training operation status"""
    success: bool
    message: str
    results: Optional[Dict[str, Any]] = None

class BatchPredictionRequest(BaseModel):
    """Request model for batch predictions"""
    players: List[PlayerRequest] = Field(..., max_items=50)

class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions"""
    predictions: List[Dict[str, Any]]
    count: int
    week: int
    season: int

class FeatureImportanceResponse(BaseModel):
    """Response model for feature importance"""
    position: str
    target_stat: str
    feature_importance: Dict[str, float]
    top_10: Dict[str, float]

class ErrorResponse(BaseModel):
    """Standard error response"""
    error: str
    detail: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    version: str = "1.0.0"