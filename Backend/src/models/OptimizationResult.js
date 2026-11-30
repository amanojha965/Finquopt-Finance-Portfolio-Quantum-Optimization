// Optimization result model
const mongoose = require('mongoose');

const optimizationResultSchema = new mongoose.Schema({
  portfolioId: { type: mongoose.Schema.Types.ObjectId, ref: 'Portfolio', required: true },
  method: {
    type: String,
    enum: ['qaoa', 'exhaustive', 'greedy', 'or-tools'],
    required: true,
  },
  selectedStocks: [String],
  weights: [Number],
  expectedReturn: Number,
  portfolioRisk: Number,
  sharpeRatio: Number,
  executionTime: Number,       // in seconds
  optimalityGap: Number,       // percentage
  circuitDepth: Number,        // for QAOA
  successProbability: Number,  // for QAOA
  createdAt: { type: Date, default: Date.now },
});

module.exports = mongoose.model('OptimizationResult', optimizationResultSchema);
