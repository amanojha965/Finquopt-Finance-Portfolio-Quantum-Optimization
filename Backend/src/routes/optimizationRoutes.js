// Optimization routes - proxy to Python QuantumEngine
const express = require('express');
const router = express.Router();
const {
  runOptimization,
  getOptimizationResults,
  compareResults,
} = require('../controllers/optimizationController');
const { protect } = require('../middleware/authMiddleware');

router.post('/run', protect, runOptimization);
router.get('/results/:portfolioId', protect, getOptimizationResults);
router.get('/compare/:portfolioId', protect, compareResults);

module.exports = router;
