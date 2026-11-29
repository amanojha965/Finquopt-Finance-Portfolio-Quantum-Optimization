// Application configuration
require('dotenv').config();

module.exports = {
  port: process.env.PORT || 5000,
  mongoUri: process.env.MONGO_URI || 'mongodb://localhost:27017/finquopt',
  jwtSecret: process.env.JWT_SECRET || 'finquopt-secret-key',
  pythonEngineUrl: process.env.PYTHON_ENGINE_URL || 'http://localhost:8000',
  corsOrigin: process.env.CORS_ORIGIN || 'http://localhost:5173',
};
