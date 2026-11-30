// Service to communicate with the Python QuantumEngine (FastAPI)
const axios = require('axios');
const config = require('../config/config');

const engineClient = axios.create({
  baseURL: config.pythonEngineUrl,
  timeout: 120000, // 2 minutes for heavy quantum computations
});

const runQuantumOptimization = async (stocks, params) => {
  const response = await engineClient.post('/api/optimize/qaoa', { stocks, ...params });
  return response.data;
};

const runClassicalOptimization = async (stocks, method, params) => {
  const response = await engineClient.post(`/api/optimize/${method}`, { stocks, ...params });
  return response.data;
};

const fetchStockData = async (symbols, period) => {
  const response = await engineClient.post('/api/stocks/data', { symbols, period });
  return response.data;
};

module.exports = { runQuantumOptimization, runClassicalOptimization, fetchStockData };
