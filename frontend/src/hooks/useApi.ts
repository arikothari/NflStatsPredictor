// React Query hooks for API calls

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import apiService from '../services/api';
import {
  PlayerSearchRequest,
  PredictionRequest,
  TrainingRequest,
  Position
} from '../types/api';

// Query keys
export const QUERY_KEYS = {
  health: ['health'],
  modelStatus: ['modelStatus'],
  playerSearch: (query: string, position?: string) => ['playerSearch', query, position],
  prediction: (playerId: string, week: number, season: number) => ['prediction', playerId, week, season],
  modelPerformance: (position: Position) => ['modelPerformance', position],
  featureImportance: (position: Position, targetStat: string) => ['featureImportance', position, targetStat],
};

// Health check
export const useHealth = () => {
  return useQuery({
    queryKey: QUERY_KEYS.health,
    queryFn: apiService.getHealth,
    staleTime: 30000, // 30 seconds
  });
};

// Model status
export const useModelStatus = () => {
  return useQuery({
    queryKey: QUERY_KEYS.modelStatus,
    queryFn: apiService.getModelStatus,
    staleTime: 60000, // 1 minute
  });
};

// Player search
export const usePlayerSearch = (request: PlayerSearchRequest, enabled = true) => {
  return useQuery({
    queryKey: QUERY_KEYS.playerSearch(request.query, request.position),
    queryFn: () => apiService.searchPlayers(request),
    enabled: enabled && request.query.length >= 2,
    staleTime: 300000, // 5 minutes
  });
};

// Model training
export const useTrainModels = () => {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: (request: TrainingRequest) => apiService.trainModels(request),
    onSuccess: () => {
      // Invalidate model status to refresh after training
      queryClient.invalidateQueries({ queryKey: QUERY_KEYS.modelStatus });
    },
  });
};

// Player prediction
export const usePredictPlayer = () => {
  return useMutation({
    mutationFn: (request: PredictionRequest) => apiService.predictPlayer(request),
  });
};

// Model performance
export const useModelPerformance = (position: Position, enabled = true) => {
  return useQuery({
    queryKey: QUERY_KEYS.modelPerformance(position),
    queryFn: () => apiService.getModelPerformance(position),
    enabled,
    staleTime: 600000, // 10 minutes
  });
};

// Feature importance
export const useFeatureImportance = (position: Position, targetStat: string, enabled = true) => {
  return useQuery({
    queryKey: QUERY_KEYS.featureImportance(position, targetStat),
    queryFn: () => apiService.getFeatureImportance(position, targetStat),
    enabled,
    staleTime: 600000, // 10 minutes
  });
};