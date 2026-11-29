// Stock data routes
const express = require('express');
const router = express.Router();
const { searchStocks, getStockData } = require('../controllers/stockController');
const { protect } = require('../middleware/authMiddleware');

router.get('/search', protect, searchStocks);
router.get('/data/:symbol', protect, getStockData);

module.exports = router;
