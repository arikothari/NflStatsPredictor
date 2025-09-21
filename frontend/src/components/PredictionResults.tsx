import React from 'react';
import {
  Paper,
  Typography,
  Box,
  Grid,
  Card,
  CardContent,
  LinearProgress,
  Chip,
  Divider,
  Accordion,
  AccordionSummary,
  AccordionDetails
} from '@mui/material';
import {
  TrendingUp as TrendingUpIcon,
  ExpandMore as ExpandMoreIcon,
  Psychology as PsychologyIcon
} from '@mui/icons-material';
import { PredictionResponse, PredictionDetail } from '../types/api';

interface PredictionResultsProps {
  prediction: PredictionResponse;
}

const PredictionResults: React.FC<PredictionResultsProps> = ({ prediction }) => {
  const getStatDisplayName = (statKey: string): string => {
    const statNames: Record<string, string> = {
      attempts: 'Pass Attempts',
      passing_yards: 'Passing Yards',
      passing_tds: 'Passing TDs',
      carries: 'Carries',
      rushing_yards: 'Rushing Yards',
      rushing_tds: 'Rushing TDs',
      targets: 'Targets',
      receptions: 'Receptions',
      receiving_yards: 'Receiving Yards',
      receiving_tds: 'Receiving TDs'
    };
    return statNames[statKey] || statKey;
  };

  const getConfidenceColor = (confidence: number): 'success' | 'warning' | 'error' => {
    if (confidence >= 0.8) return 'success';
    if (confidence >= 0.6) return 'warning';
    return 'error';
  };

  const getConfidenceLabel = (confidence: number): string => {
    if (confidence >= 0.8) return 'High Confidence';
    if (confidence >= 0.6) return 'Medium Confidence';
    return 'Low Confidence';
  };

  const formatPrediction = (value: number, statKey: string): string => {
    // Round to 1 decimal for most stats, whole numbers for attempts/carries/targets
    const wholeNumberStats = ['attempts', 'carries', 'targets', 'receptions'];
    if (wholeNumberStats.includes(statKey)) {
      return Math.round(value).toString();
    }
    return value.toFixed(1);
  };

  const StatCard: React.FC<{ statKey: string; statData: PredictionDetail }> = ({ statKey, statData }) => (
    <Card elevation={1} sx={{ height: '100%' }}>
      <CardContent>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', mb: 2 }}>
          <Typography variant="h6" component="div" sx={{ fontWeight: 'bold' }}>
            {getStatDisplayName(statKey)}
          </Typography>
          <Chip
            size="small"
            label={getConfidenceLabel(statData.confidence)}
            color={getConfidenceColor(statData.confidence)}
            variant="outlined"
          />
        </Box>

        <Typography variant="h4" component="div" sx={{ mb: 2, color: 'primary.main', fontWeight: 'bold' }}>
          {formatPrediction(statData.prediction, statKey)}
        </Typography>

        <Box sx={{ mb: 2 }}>
          <Typography variant="body2" color="text.secondary" gutterBottom>
            Confidence: {(statData.confidence * 100).toFixed(1)}%
          </Typography>
          <LinearProgress
            variant="determinate"
            value={statData.confidence * 100}
            color={getConfidenceColor(statData.confidence)}
            sx={{ height: 6, borderRadius: 3 }}
          />
        </Box>

        <Accordion elevation={0} sx={{ backgroundColor: 'grey.50' }}>
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Typography variant="body2" sx={{ fontWeight: 'medium' }}>
              Model Breakdown
            </Typography>
          </AccordionSummary>
          <AccordionDetails>
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
              {Object.entries(statData.individual_models).map(([modelName, modelPrediction]) => (
                <Box key={modelName} sx={{ display: 'flex', justifyContent: 'space-between' }}>
                  <Typography variant="body2" color="text.secondary">
                    {modelName.replace('_', ' ').toUpperCase()}:
                  </Typography>
                  <Typography variant="body2" sx={{ fontWeight: 'medium' }}>
                    {formatPrediction(modelPrediction, statKey)}
                  </Typography>
                </Box>
              ))}
            </Box>
          </AccordionDetails>
        </Accordion>
      </CardContent>
    </Card>
  );

  return (
    <Paper elevation={2} sx={{ p: 3 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 3 }}>
        <TrendingUpIcon color="primary" />
        <Typography variant="h5" component="h2" sx={{ fontWeight: 'bold' }}>
          Prediction Results
        </Typography>
      </Box>

      <Box sx={{ mb: 3 }}>
        <Typography variant="h6" gutterBottom>
          Player: {prediction.player_id}
        </Typography>
        <Box sx={{ display: 'flex', gap: 1, mb: 1 }}>
          <Chip label={`${prediction.position}`} color="primary" size="small" />
          <Chip label={`Week ${prediction.week}`} variant="outlined" size="small" />
          <Chip label={`${prediction.season} Season`} variant="outlined" size="small" />
        </Box>
        <Typography variant="body2" color="text.secondary">
          Generated: {new Date(prediction.timestamp).toLocaleString()}
        </Typography>
      </Box>

      <Divider sx={{ mb: 3 }} />

      <Grid container spacing={3}>
        {Object.entries(prediction.predictions).map(([statKey, statData]) => (
          <Grid item xs={12} sm={6} md={4} key={statKey}>
            <StatCard statKey={statKey} statData={statData} />
          </Grid>
        ))}
      </Grid>

      <Box sx={{ mt: 3, p: 2, backgroundColor: 'grey.50', borderRadius: 1 }}>
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, mb: 1 }}>
          <PsychologyIcon fontSize="small" color="action" />
          <Typography variant="subtitle2" sx={{ fontWeight: 'medium' }}>
            Model Information
          </Typography>
        </Box>
        <Typography variant="body2" color="text.secondary">
          Features Used: {prediction.features_created} •
          Model: Ensemble (XGBoost + Random Forest + Linear) •
          Confidence based on model agreement
        </Typography>
      </Box>
    </Paper>
  );
};

export default PredictionResults;