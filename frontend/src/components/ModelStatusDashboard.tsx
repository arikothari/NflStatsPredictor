import React, { useState } from 'react';
import {
  Paper,
  Typography,
  Box,
  Grid,
  Card,
  CardContent,
  LinearProgress,
  Chip,
  Button,
  Dialog,
  DialogTitle,
  DialogContent,
  DialogActions,
  TextField,
  FormControlLabel,
  Checkbox,
  Alert,
  CircularProgress,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow
} from '@mui/material';
import {
  Dashboard as DashboardIcon,
  ModelTraining as ModelTrainingIcon,
  CheckCircle as CheckCircleIcon,
  Cancel as CancelIcon,
  Psychology as PsychologyIcon
} from '@mui/icons-material';
import { useModelStatus, useTrainModels } from '../hooks/useApi';
import { TrainingRequest } from '../types/api';

const ModelStatusDashboard: React.FC = () => {
  const [trainingDialogOpen, setTrainingDialogOpen] = useState(false);
  const [trainingConfig, setTrainingConfig] = useState<TrainingRequest>({
    seasons: [2020, 2021, 2022, 2023, 2024],
    min_games: 5
  });

  const { data: modelStatus, isLoading, error, refetch } = useModelStatus();
  const trainModels = useTrainModels();

  const handleTrainModels = async () => {
    try {
      await trainModels.mutateAsync(trainingConfig);
      setTrainingDialogOpen(false);
      refetch(); // Refresh the model status
    } catch (error) {
      console.error('Training failed:', error);
    }
  };

  const getStatusColor = (trained: boolean) => trained ? 'success' : 'error';
  const getStatusIcon = (trained: boolean) => trained ? <CheckCircleIcon /> : <CancelIcon />;

  const StatusCard: React.FC<{ title: string; value: number; total: number; color: 'primary' | 'success' | 'warning' }> = ({ title, value, total, color }) => (
    <Card elevation={1}>
      <CardContent>
        <Typography variant="h6" gutterBottom>
          {title}
        </Typography>
        <Typography variant="h3" component="div" sx={{ mb: 1, color: `${color}.main` }}>
          {value}
          <Typography variant="h5" component="span" color="text.secondary">
            /{total}
          </Typography>
        </Typography>
        <LinearProgress
          variant="determinate"
          value={(value / total) * 100}
          color={color}
          sx={{ height: 8, borderRadius: 4 }}
        />
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
          {((value / total) * 100).toFixed(1)}% Complete
        </Typography>
      </CardContent>
    </Card>
  );

  if (isLoading) {
    return (
      <Paper elevation={2} sx={{ p: 3, textAlign: 'center' }}>
        <CircularProgress />
        <Typography sx={{ mt: 2 }}>Loading model status...</Typography>
      </Paper>
    );
  }

  if (error) {
    return (
      <Paper elevation={2} sx={{ p: 3 }}>
        <Alert severity="error">
          Error loading model status: {error.message}
        </Alert>
      </Paper>
    );
  }

  if (!modelStatus) {
    return null;
  }

  return (
    <>
      <Paper elevation={2} sx={{ p: 3, mb: 3 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 3 }}>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            <DashboardIcon color="primary" />
            <Typography variant="h5" component="h2" sx={{ fontWeight: 'bold' }}>
              Model Status Dashboard
            </Typography>
          </Box>
          <Button
            variant="contained"
            startIcon={<ModelTrainingIcon />}
            onClick={() => setTrainingDialogOpen(true)}
            disabled={trainModels.isPending}
          >
            {trainModels.isPending ? 'Training...' : 'Train Models'}
          </Button>
        </Box>

        {trainModels.isError && (
          <Alert severity="error" sx={{ mb: 2 }}>
            Training failed: {trainModels.error?.message}
          </Alert>
        )}

        {trainModels.isSuccess && (
          <Alert severity="success" sx={{ mb: 2 }}>
            Model training completed successfully!
          </Alert>
        )}

        {/* Overview Cards */}
        <Grid container spacing={3} sx={{ mb: 4 }}>
          <Grid item xs={12} md={4}>
            <StatusCard
              title="Total Models"
              value={modelStatus.trained_models}
              total={modelStatus.total_models}
              color="primary"
            />
          </Grid>
          <Grid item xs={12} md={4}>
            <StatusCard
              title="QB Models"
              value={modelStatus.positions.QB?.trained || 0}
              total={modelStatus.positions.QB?.total || 0}
              color="success"
            />
          </Grid>
          <Grid item xs={12} md={4}>
            <StatusCard
              title="RB + WR Models"
              value={(modelStatus.positions.RB?.trained || 0) + (modelStatus.positions.WR?.trained || 0)}
              total={(modelStatus.positions.RB?.total || 0) + (modelStatus.positions.WR?.total || 0)}
              color="warning"
            />
          </Grid>
        </Grid>

        {/* Detailed Status Table */}
        <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
          <PsychologyIcon />
          Model Details
        </Typography>

        <TableContainer component={Paper} elevation={1}>
          <Table>
            <TableHead>
              <TableRow>
                <TableCell>Position</TableCell>
                <TableCell>Target Stat</TableCell>
                <TableCell>Status</TableCell>
                <TableCell>Model Type</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {Object.entries(modelStatus.positions).map(([position, positionData]) =>
                Object.entries(positionData.targets).map(([targetStat, targetData]) => (
                  <TableRow key={`${position}-${targetStat}`}>
                    <TableCell>
                      <Chip label={position} size="small" color="primary" />
                    </TableCell>
                    <TableCell>
                      {targetStat.replace('_', ' ').toUpperCase()}
                    </TableCell>
                    <TableCell>
                      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
                        {getStatusIcon(targetData.trained)}
                        <Chip
                          label={targetData.trained ? 'Trained' : 'Not Trained'}
                          color={getStatusColor(targetData.trained)}
                          size="small"
                          variant="outlined"
                        />
                      </Box>
                    </TableCell>
                    <TableCell>
                      <Typography variant="body2" color="text.secondary">
                        {targetData.trained ? 'Ensemble (XGB + RF + Linear)' : 'N/A'}
                      </Typography>
                    </TableCell>
                  </TableRow>
                ))
              )}
            </TableBody>
          </Table>
        </TableContainer>
      </Paper>

      {/* Training Dialog */}
      <Dialog open={trainingDialogOpen} onClose={() => setTrainingDialogOpen(false)} maxWidth="sm" fullWidth>
        <DialogTitle>Train ML Models</DialogTitle>
        <DialogContent>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
            Configure training parameters for all NFL prediction models.
          </Typography>

          <TextField
            fullWidth
            label="Minimum Games per Player"
            type="number"
            value={trainingConfig.min_games}
            onChange={(e) => setTrainingConfig(prev => ({ ...prev, min_games: Number(e.target.value) }))}
            sx={{ mb: 3 }}
            helperText="Players with fewer games will be excluded from training"
          />

          <Typography variant="subtitle2" gutterBottom>
            Training Seasons:
          </Typography>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 1 }}>
            {[2020, 2021, 2022, 2023, 2024].map((year) => (
              <FormControlLabel
                key={year}
                control={
                  <Checkbox
                    checked={trainingConfig.seasons?.includes(year) || false}
                    onChange={(e) => {
                      const seasons = trainingConfig.seasons || [];
                      if (e.target.checked) {
                        setTrainingConfig(prev => ({ ...prev, seasons: [...seasons, year] }));
                      } else {
                        setTrainingConfig(prev => ({ ...prev, seasons: seasons.filter(s => s !== year) }));
                      }
                    }}
                  />
                }
                label={`${year} Season`}
              />
            ))}
          </Box>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setTrainingDialogOpen(false)}>Cancel</Button>
          <Button
            onClick={handleTrainModels}
            variant="contained"
            disabled={trainModels.isPending || !trainingConfig.seasons?.length}
          >
            {trainModels.isPending ? 'Training...' : 'Start Training'}
          </Button>
        </DialogActions>
      </Dialog>
    </>
  );
};

export default ModelStatusDashboard;