import React, { useState } from 'react';
import {
  ThemeProvider,
  createTheme,
  CssBaseline,
  AppBar,
  Toolbar,
  Typography,
  Container,
  Box,
  Tab,
  Tabs,
  Chip,
  Alert,
  Paper,
  Grid
} from '@mui/material';
import {
  Sports as SportsIcon,
  TrendingUp as TrendingUpIcon,
  Dashboard as DashboardIcon,
  SportsFootball as FootballIcon
} from '@mui/icons-material';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import PlayerSearch from './components/PlayerSearch';
import PredictionForm from './components/PredictionForm';
import PredictionResults from './components/PredictionResults';
import ModelStatusDashboard from './components/ModelStatusDashboard';
import ErrorBoundary from './components/ErrorBoundary';
import { usePredictPlayer, useHealth } from './hooks/useApi';
import { PlayerInfo, Position, PredictionResponse } from './types/api';

// Create modern NFL-themed theme
const theme = createTheme({
  palette: {
    mode: 'light',
    primary: {
      main: '#013369', // NFL Blue
      light: '#4A90E2',
      dark: '#001B3D',
    },
    secondary: {
      main: '#D50A0A', // NFL Red
      light: '#FF4444',
      dark: '#B30000',
    },
    background: {
      default: '#F8FAFC',
      paper: '#FFFFFF',
    },
    success: {
      main: '#10B981',
    },
    warning: {
      main: '#F59E0B',
    },
  },
  typography: {
    fontFamily: '"Inter", "Roboto", "Helvetica", "Arial", sans-serif',
    h4: {
      fontWeight: 700,
      letterSpacing: '-0.02em',
    },
    h5: {
      fontWeight: 600,
      letterSpacing: '-0.01em',
    },
    h6: {
      fontWeight: 600,
    },
  },
  shape: {
    borderRadius: 12,
  },
  components: {
    MuiPaper: {
      styleOverrides: {
        root: {
          boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1)',
        },
      },
    },
    MuiButton: {
      styleOverrides: {
        root: {
          textTransform: 'none',
          fontWeight: 600,
          borderRadius: 8,
        },
      },
    },
  },
});

// Create QueryClient
const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

interface TabPanelProps {
  children?: React.ReactNode;
  index: number;
  value: number;
}

const TabPanel: React.FC<TabPanelProps> = ({ children, value, index, ...other }) => {
  return (
    <div
      role="tabpanel"
      hidden={value !== index}
      id={`tabpanel-${index}`}
      aria-labelledby={`tab-${index}`}
      {...other}
    >
      {value === index && <Box sx={{ py: 3 }}>{children}</Box>}
    </div>
  );
};

const AppContent: React.FC = () => {
  console.log('AppContent rendering...');

  const [selectedPlayer, setSelectedPlayer] = useState<PlayerInfo | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [tabValue, setTabValue] = useState(0);

  const predictPlayer = usePredictPlayer();
  const { data: healthData, isError: healthError } = useHealth();

  const handlePlayerSelect = (player: PlayerInfo) => {
    setSelectedPlayer(player);
    setPrediction(null); // Clear previous prediction
  };

  const handlePredict = async (playerId: string, position: Position, week: number, season: number) => {
    try {
      const result = await predictPlayer.mutateAsync({
        player_id: playerId,
        position,
        week,
        season,
      });
      setPrediction(result);
    } catch (error) {
      console.error('Prediction failed:', error);
    }
  };

  const handleTabChange = (event: React.SyntheticEvent, newValue: number) => {
    setTabValue(newValue);
  };

  return (
    <Box sx={{ height: '100vh', display: 'flex', flexDirection: 'column' }}>
      <AppBar position="static" elevation={2}>
        <Toolbar>
          <SportsIcon sx={{ mr: 2 }} />
          <Typography variant="h6" component="div" sx={{ flexGrow: 1, fontWeight: 'bold' }}>
            NFL Stats Predictor
          </Typography>
          <Box sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
            {healthData && (
              <Chip
                label="API Online"
                color="success"
                size="small"
                variant="outlined"
                sx={{ color: 'white', borderColor: 'rgba(255,255,255,0.3)' }}
              />
            )}
            {healthError && (
              <Chip
                label="API Offline"
                color="error"
                size="small"
                variant="outlined"
                sx={{ color: 'white', borderColor: 'rgba(255,255,255,0.3)' }}
              />
            )}
          </Box>
        </Toolbar>
      </AppBar>

      <Box sx={{ flex: 1, bgcolor: 'background.default', overflow: 'auto' }}>
        <Container maxWidth={false} sx={{ px: 3, py: 3, height: '100%', maxWidth: '1400px', mx: 'auto' }}>
          {healthError && (
            <Alert severity="error" sx={{ mb: 3 }}>
              Unable to connect to the NFL Stats Predictor API. Please ensure the backend server is running.
            </Alert>
          )}

          <Box sx={{ borderBottom: 1, borderColor: 'divider', mb: 3 }}>
            <Tabs value={tabValue} onChange={handleTabChange}>
              <Tab
                icon={<TrendingUpIcon />}
                label="Make Predictions"
                iconPosition="start"
              />
              <Tab
                icon={<DashboardIcon />}
                label="Model Status"
                iconPosition="start"
              />
            </Tabs>
          </Box>

          <TabPanel value={tabValue} index={0}>
            <Grid container spacing={3} sx={{ height: '100%' }}>
              {/* Left Panel - Search and Prediction Form */}
              <Grid item xs={12} lg={6}>
                <Box sx={{ height: '100%', display: 'flex', flexDirection: 'column', gap: 3 }}>
                  <PlayerSearch
                    onPlayerSelect={handlePlayerSelect}
                    selectedPlayer={selectedPlayer}
                  />

                  <PredictionForm
                    selectedPlayer={selectedPlayer}
                    onPredict={handlePredict}
                    isLoading={predictPlayer.isPending}
                    error={predictPlayer.error?.message || null}
                  />
                </Box>
              </Grid>

              {/* Right Panel - Results */}
              <Grid item xs={12} lg={6}>
                <Box sx={{ height: '100%' }}>
                  {prediction && <PredictionResults prediction={prediction} />}

                  {!prediction && (
                    <Paper
                      sx={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        height: { xs: 300, lg: '100%' },
                        minHeight: 400,
                        border: '2px dashed',
                        borderColor: 'grey.300',
                        bgcolor: 'grey.50',
                        flexDirection: 'column',
                        gap: 2,
                      }}
                    >
                      <SportsIcon sx={{ fontSize: 64, color: 'grey.400' }} />
                      <Typography variant="h6" align="center" color="text.secondary">
                        Select a player and make a prediction<br />
                        to see results here
                      </Typography>
                    </Paper>
                  )}
                </Box>
              </Grid>
            </Grid>
          </TabPanel>

          <TabPanel value={tabValue} index={1}>
            <ModelStatusDashboard />
          </TabPanel>
        </Container>
      </Box>
    </Box>
  );
};

const App: React.FC = () => {
  return (
    <ErrorBoundary>
      <QueryClientProvider client={queryClient}>
        <ThemeProvider theme={theme}>
          <CssBaseline />
          <AppContent />
        </ThemeProvider>
      </QueryClientProvider>
    </ErrorBoundary>
  );
};

export default App;