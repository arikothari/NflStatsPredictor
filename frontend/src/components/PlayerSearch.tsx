import React, { useState, useEffect } from 'react';
import {
  Paper,
  TextField,
  Select,
  MenuItem,
  FormControl,
  InputLabel,
  List,
  ListItem,
  ListItemText,
  ListItemButton,
  Typography,
  Box,
  Chip,
  CircularProgress,
  Alert
} from '@mui/material';
import { Search as SearchIcon } from '@mui/icons-material';
import { usePlayerSearch } from '../hooks/useApi';
import { PlayerInfo, Position } from '../types/api';

interface PlayerSearchProps {
  onPlayerSelect: (player: PlayerInfo) => void;
  selectedPlayer?: PlayerInfo | null;
}

const PlayerSearch: React.FC<PlayerSearchProps> = ({
  onPlayerSelect,
  selectedPlayer
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedPosition, setSelectedPosition] = useState<Position | ''>('');
  const [debouncedQuery, setDebouncedQuery] = useState('');

  // Debounce search query
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedQuery(searchQuery);
    }, 300);

    return () => clearTimeout(timer);
  }, [searchQuery]);

  const {
    data: searchResults,
    isLoading,
    error
  } = usePlayerSearch(
    {
      query: debouncedQuery,
      position: selectedPosition || undefined,
      limit: 10
    },
    debouncedQuery.length >= 2
  );

  const handlePlayerClick = (player: PlayerInfo) => {
    onPlayerSelect(player);
    setSearchQuery(player.display_name);
  };

  const positions: Position[] = ['QB', 'RB', 'WR'];

  return (
    <Paper elevation={2} sx={{ p: 3, mb: 3 }}>
      <Typography variant="h6" gutterBottom sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <SearchIcon />
        Player Search
      </Typography>

      <Box sx={{ display: 'flex', gap: 2, mb: 2 }}>
        <TextField
          fullWidth
          label="Search for player"
          placeholder="Type player name (e.g., Josh Allen, Mahomes)"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          variant="outlined"
        />

        <FormControl sx={{ minWidth: 120 }}>
          <InputLabel>Position</InputLabel>
          <Select
            value={selectedPosition}
            label="Position"
            onChange={(e) => setSelectedPosition(e.target.value as Position | '')}
          >
            <MenuItem value="">All</MenuItem>
            {positions.map((position) => (
              <MenuItem key={position} value={position}>
                {position}
              </MenuItem>
            ))}
          </Select>
        </FormControl>
      </Box>

      {selectedPlayer && (
        <Box sx={{ mb: 2 }}>
          <Typography variant="subtitle2" color="text.secondary">
            Selected Player:
          </Typography>
          <Chip
            label={`${selectedPlayer.display_name} (${selectedPlayer.position}) - ${selectedPlayer.team}`}
            color="primary"
            variant="outlined"
            sx={{ mt: 0.5 }}
          />
        </Box>
      )}

      {error && (
        <Alert severity="error" sx={{ mb: 2 }}>
          Error searching players: {error.message}
        </Alert>
      )}

      {isLoading && debouncedQuery.length >= 2 && (
        <Box sx={{ display: 'flex', justifyContent: 'center', py: 2 }}>
          <CircularProgress size={24} />
        </Box>
      )}

      {searchResults && searchResults.players.length > 0 && (
        <Paper elevation={1} sx={{ maxHeight: 300, overflow: 'auto' }}>
          <List>
            {searchResults.players.map((player) => (
              <ListItem key={player.player_id} disablePadding>
                <ListItemButton
                  onClick={() => handlePlayerClick(player)}
                  selected={selectedPlayer?.player_id === player.player_id}
                >
                  <ListItemText
                    primary={player.display_name}
                    secondary={
                      <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
                        <Chip
                          size="small"
                          label={player.position}
                          color="secondary"
                          variant="outlined"
                        />
                        <Typography variant="body2" color="text.secondary">
                          {player.team} • {player.season}
                        </Typography>
                      </Box>
                    }
                  />
                </ListItemButton>
              </ListItem>
            ))}
          </List>
        </Paper>
      )}

      {searchResults && searchResults.players.length === 0 && debouncedQuery.length >= 2 && !isLoading && (
        <Typography color="text.secondary" sx={{ textAlign: 'center', py: 2 }}>
          No players found for "{debouncedQuery}"
        </Typography>
      )}

      {debouncedQuery.length > 0 && debouncedQuery.length < 2 && (
        <Typography color="text.secondary" sx={{ textAlign: 'center', py: 2 }}>
          Type at least 2 characters to search
        </Typography>
      )}
    </Paper>
  );
};

export default PlayerSearch;