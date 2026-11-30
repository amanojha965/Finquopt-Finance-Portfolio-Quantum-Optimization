// Portfolio model
const mongoose = require('mongoose');

const portfolioSchema = new mongoose.Schema({
  userId: { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
  name: { type: String, required: true },
  stocks: [
    {
      symbol: String,
      name: String,
      weight: Number,
    },
  ],
  expectedReturn: Number,
  risk: Number,
  sharpeRatio: Number,
  optimizationMethod: {
    type: String,
    enum: ['qaoa', 'exhaustive', 'greedy', 'or-tools'],
  },
  createdAt: { type: Date, default: Date.now },
  updatedAt: { type: Date, default: Date.now },
});

module.exports = mongoose.model('Portfolio', portfolioSchema);
