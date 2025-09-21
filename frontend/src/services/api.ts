// API service for NFL Stats Predictor

import axios from 'axios';
import {
  PlayerSearchRequest,
  PlayerSearchResponse,
  PredictionRequest,
  PredictionResponse,
  ModelStatus,
  TrainingRequest,
  TrainingStatus,
  FeatureImportanceResponse,
  HealthResponse,
  Position
} from '../types/api';

const API_BASE_URL = 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Add request interceptor for logging
api.interceptors.request.use((config) => {
  console.log(`API Request: ${config.method?.toUpperCase()} ${config.url}`);
  return config;
});

// Add response interceptor for error handling
api.interceptors.response.use(
  (response) => response,
  (error) => {
    console.error('API Error:', error.response?.data || error.message);
    throw error;
  }
);

export const apiService = {
  // Health check
  async getHealth(): Promise<HealthResponse> {
    const response = await api.get<HealthResponse>('/health');
    return response.data;
  },

  // Root info
  async getRootInfo(): Promise<any> {
    const response = await api.get('/');
    return response.data;
  },

  // Model management
  async getModelStatus(): Promise<ModelStatus> {
    const response = await api.get<ModelStatus>('/models/status');
    return response.data;
  },

  async trainModels(request: TrainingRequest): Promise<TrainingStatus> {
    const response = await api.post<TrainingStatus>('/models/train', request);
    return response.data;
  },

  async getModelPerformance(position: Position): Promise<any> {
    const response = await api.get(`/models/${position}/performance`);
    return response.data;
  },

  async getFeatureImportance(position: Position, targetStat: string): Promise<FeatureImportanceResponse> {
    const response = await api.get<FeatureImportanceResponse>(`/models/${position}/${targetStat}/features`);
    return response.data;
  },

  // Player search
  async searchPlayers(request: PlayerSearchRequest): Promise<PlayerSearchResponse> {
    const response = await api.post<PlayerSearchResponse>('/players/search', request);
    return response.data;
  },

  // Predictions
  async predictPlayer(request: PredictionRequest): Promise<PredictionResponse> {
    const response = await api.post<PredictionResponse>('/predict', request);
    return response.data;
  },

  async predictMultiplePlayers(players: PredictionRequest[]): Promise<{
    predictions: any[];
    count: number;
    week: number;
    season: number;
  }> {
    const response = await api.post('/predict/batch', players);
    return response.data;
  },
};

export default apiService;