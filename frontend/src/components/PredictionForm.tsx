import React, { useState } from 'react';
import {
  Paper,
  TextField,
  Button,
  Box,
  Typography,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  Alert
} from '@mui/material';
import { Psychology as PredictionsIcon } from '@mui/icons-material';
import { PlayerInfo, Position } from '../types/api';

interface PredictionFormProps {
  selectedPlayer: PlayerInfo | null;
  onPredict: (playerId: string, position: Position, week: number, season: number) => void;
  isLoading?: boolean;
  error?: string | null;
}

const PredictionForm: React.FC<PredictionFormProps> = ({
  selectedPlayer,
  onPredict,
  isLoading = false,
  error
}) => {
  // Smart defaults based on current date
  const getCurrentNFLWeekAndSeason = () => {
    const now = new Date();
    const currentYear = now.getFullYear();
    const currentMonth = now.getMonth() + 1; // JavaScript months are 0-indexed

    // NFL season typically runs September through February
    let defaultSeason: number;
    let defaultWeek: number;

    if (currentMonth >= 9 || currentMonth <= 2) {
      // During NFL season (Sep-Feb)
      defaultSeason = currentMonth >= 9 ? currentYear : currentYear - 1;

      // Rough week calculation (NFL season starts early September)
      if (currentMonth >= 9) {
        // September through December
        const weeksSinceStart = Math.floor((now.getTime() - new Date(currentYear, 8, 1).getTime()) / (7 * 24 * 60 * 60 * 1000));
        defaultWeek = Math.min(Math.max(weeksSinceStart + 1, 1), 18);
      } else {
        // January/February (playoffs/offseason)
        defaultWeek = 18; // Late season
      }
    } else {
      // Offseason (March-August) - default to upcoming season
      defaultSeason = currentYear;
      defaultWeek = 1; // Start of season
    }

    return { defaultSeason, defaultWeek };
  };

  const { defaultSeason, defaultWeek } = getCurrentNFLWeekAndSeason();
  const [week, setWeek] = useState<number>(defaultWeek);
  const [season, setSeason] = useState<number>(defaultSeason);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (selectedPlayer) {
      onPredict(
        selectedPlayer.player_id,
        selectedPlayer.position as Position,
        week,
        season
      );
    }
  };

  const currentYear = new Date().getFullYear();
  const availableSeasons = Array.from({ length: 5 }, (_, i) => currentYear - i);

  return (
    <Paper elevation={2} sx={{ p: 3, mb: 3 }}>
      <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <PredictionsIcon />
        Make Prediction
      </Typography>

      <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
        Predict stats for Week {week} of the {season} season
      </Typography>

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      <Box component="form" onSubmit={handleSubmit}>
        <Box sx={{ display: 'flex', gap: 2, mb: 3 }}>
          <FormControl fullWidth>
            <InputLabel>Week</InputLabel>
            <Select
              value={week}
              label="Week"
              onChange={(e) => setWeek(Number(e.target.value))}
            >
              {Array.from({ length: 18 }, (_, i) => i + 1).map((weekNum) => (
                <MenuItem key={weekNum} value={weekNum}>
                  Week {weekNum}
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <FormControl fullWidth>
            <InputLabel>Season</InputLabel>
            <Select
              value={season}
              label="Season"
              onChange={(e) => setSeason(Number(e.target.value))}
            >
              {availableSeasons.map((yearOption) => (
                <MenuItem key={yearOption} value={yearOption}>
                  {yearOption}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Box>

        <Button
          type="submit"
          variant="contained"
          color="primary"
          size="large"
          fullWidth
          disabled={!selectedPlayer || isLoading}
          sx={{ py: 1.5 }}
        >
          {isLoading ? 'Generating Prediction...' : 'Predict Stats'}
        </Button>

        {!selectedPlayer && (
          <Typography color="text.secondary" sx={{ textAlign: 'center', mt: 1, fontSize: '0.875rem' }}>
            Please select a player first
          </Typography>
        )}
      </Box>
    </Paper>
  );
};

export default PredictionForm;