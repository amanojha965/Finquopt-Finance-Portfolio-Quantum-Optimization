// Entry point for the Node.js/Express backend
const express = require('express');
const cors = require('cors');
const connectDB = require('./config/db');
const config = require('./config/config');

// Import routes
const authRoutes = require('./routes/authRoutes');
const portfolioRoutes = require('./routes/portfolioRoutes');
const optimizationRoutes = require('./routes/optimizationRoutes');
const stockRoutes = require('./routes/stockRoutes');

const app = express();

// Connect to MongoDB
connectDB();

// Middleware
app.use(cors({ origin: config.corsOrigin }));
app.use(express.json());

// Routes
app.use('/api/auth', authRoutes);
app.use('/api/portfolios', portfolioRoutes);
app.use('/api/optimization', optimizationRoutes);
app.use('/api/stocks', stockRoutes);

// Health check
app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', service: 'FinQuopt Backend' });
});

app.listen(config.port, () => {
  console.log(`FinQuopt Backend running on port ${config.port}`);
});
