// API types for NFL Stats Predictor

export interface PlayerInfo {
  player_id: string;
  display_name: string;
  first_name?: string;
  last_name?: string;
  position: string;
  team: string;
  season: number;
}

export interface PlayerSearchRequest {
  query: string;
  position?: string;
  limit?: number;
}

export interface PlayerSearchResponse {
  players: PlayerInfo[];
  count: number;
}

export interface PredictionRequest {
  player_id: string;
  position: string;
  week: number;
  season?: number;
}

export interface PredictionDetail {
  prediction: number;
  confidence: number;
  individual_models: Record<string, number>;
}

export interface PredictionResponse {
  player_id: string;
  position: string;
  week: number;
  season: number;
  predictions: Record<string, PredictionDetail>;
  features_created: number;
  timestamp: string;
}

export interface ModelStatus {
  total_models: number;
  trained_models: number;
  positions: Record<string, {
    total: number;
    trained: number;
    targets: Record<string, {
      trained: boolean;
      model_info?: any;
    }>;
  }>;
}

export interface TrainingRequest {
  seasons?: number[];
  min_games?: number;
}

export interface TrainingStatus {
  success: boolean;
  message: string;
  results?: any;
}

export interface FeatureImportanceResponse {
  position: string;
  target_stat: string;
  feature_importance: Record<string, number>;
  top_10: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  timestamp: string;
  version?: string;
}

export type Position = 'QB' | 'RB' | 'WR';

export interface StatPredictions {
  QB: {
    attempts: PredictionDetail;
    passing_yards: PredictionDetail;
    passing_tds: PredictionDetail;
  };
  RB: {
    carries: PredictionDetail;
    rushing_yards: PredictionDetail;
    rushing_tds: PredictionDetail;
    receptions: PredictionDetail;
  };
  WR: {
    targets: PredictionDetail;
    receptions: PredictionDetail;
    receiving_yards: PredictionDetail;
    receiving_tds: PredictionDetail;
  };
}