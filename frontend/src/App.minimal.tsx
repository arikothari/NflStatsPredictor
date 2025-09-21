import React from 'react';
import {
  ThemeProvider,
  createTheme,
  CssBaseline,
  AppBar,
  Toolbar,
  Typography,
  Container,
  Box,
} from '@mui/material';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';

// Simple theme
const theme = createTheme({
  palette: {
    primary: {
      main: '#013369',
    },
  },
});

// Create QueryClient
const queryClient = new QueryClient();

const App: React.FC = () => {
  console.log('App rendering...');
  
  return (
    <QueryClientProvider client={queryClient}>
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <Box sx={{ height: '100vh', display: 'flex', flexDirection: 'column' }}>
          <AppBar position="static">
            <Toolbar>
              <Typography variant="h6" component="div" sx={{ flexGrow: 1 }}>
                NFL Stats Predictor - Test
              </Typography>
            </Toolbar>
          </AppBar>
          
          <Box sx={{ flex: 1, bgcolor: 'background.default', p: 3 }}>
            <Container>
              <Typography variant="h4" gutterBottom>
                App is working!
              </Typography>
              <Typography variant="body1">
                If you can see this, the basic app structure is working.
              </Typography>
            </Container>
          </Box>
        </Box>
      </ThemeProvider>
    </QueryClientProvider>
  );
};

export default App;