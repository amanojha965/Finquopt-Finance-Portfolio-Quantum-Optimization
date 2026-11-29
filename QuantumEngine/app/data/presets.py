"""Preset stock universes (NIFTY 50 & S&P 500 subsets) and ticker normalization."""

from typing import Dict, List, Tuple

# Top NSE Bluechip & NIFTY 50 symbols with Yahoo Finance (.NS) mapping
NSE_PRESET_METADATA: Dict[str, Dict[str, str]] = {
    "RELIANCE.NS": {"symbol": "RELIANCE.NS", "short": "RELIANCE", "name": "Reliance Industries Ltd.", "sector": "Energy & Conglomerate"},
    "TCS.NS": {"symbol": "TCS.NS", "short": "TCS", "name": "Tata Consultancy Services Ltd.", "sector": "Information Technology"},
    "HDFCBANK.NS": {"symbol": "HDFCBANK.NS", "short": "HDFCBANK", "name": "HDFC Bank Ltd.", "sector": "Financial Services"},
    "INFY.NS": {"symbol": "INFY.NS", "short": "INFY", "name": "Infosys Ltd.", "sector": "Information Technology"},
    "ICICIBANK.NS": {"symbol": "ICICIBANK.NS", "short": "ICICIBANK", "name": "ICICI Bank Ltd.", "sector": "Financial Services"},
    "BHARTIARTL.NS": {"symbol": "BHARTIARTL.NS", "short": "BHARTIARTL", "name": "Bharti Airtel Ltd.", "sector": "Telecommunication"},
    "ITC.NS": {"symbol": "ITC.NS", "short": "ITC", "name": "ITC Ltd.", "sector": "Consumer Goods & FMCG"},
    "LT.NS": {"symbol": "LT.NS", "short": "LT", "name": "Larsen & Toubro Ltd.", "sector": "Capital Goods & Infra"},
    "HINDUNILVR.NS": {"symbol": "HINDUNILVR.NS", "short": "HINDUNILVR", "name": "Hindustan Unilever Ltd.", "sector": "Consumer Goods & FMCG"},
    "TATAMOTORS.NS": {"symbol": "TATAMOTORS.NS", "short": "TATAMOTORS", "name": "Tata Motors Ltd.", "sector": "Automobile"},
    "SBIN.NS": {"symbol": "SBIN.NS", "short": "SBIN", "name": "State Bank of India", "sector": "Financial Services"},
    "BAJFINANCE.NS": {"symbol": "BAJFINANCE.NS", "short": "BAJFINANCE", "name": "Bajaj Finance Ltd.", "sector": "Financial Services"},
    "KOTAKBANK.NS": {"symbol": "KOTAKBANK.NS", "short": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd.", "sector": "Financial Services"},
    "SUNPHARMA.NS": {"symbol": "SUNPHARMA.NS", "short": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd.", "sector": "Healthcare & Pharma"},
    "TITAN.NS": {"symbol": "TITAN.NS", "short": "TITAN", "name": "Titan Company Ltd.", "sector": "Consumer Goods & FMCG"},
    "NTPC.NS": {"symbol": "NTPC.NS", "short": "NTPC", "name": "NTPC Ltd.", "sector": "Energy & Utilities"},
    "POWERGRID.NS": {"symbol": "POWERGRID.NS", "short": "POWERGRID", "name": "Power Grid Corporation of India Ltd.", "sector": "Energy & Utilities"},
    "MARUTI.NS": {"symbol": "MARUTI.NS", "short": "MARUTI", "name": "Maruti Suzuki India Ltd.", "sector": "Automobile"},
    "HCLTECH.NS": {"symbol": "HCLTECH.NS", "short": "HCLTECH", "name": "HCL Technologies Ltd.", "sector": "Information Technology"},
    "TATASTEEL.NS": {"symbol": "TATASTEEL.NS", "short": "TATASTEEL", "name": "Tata Steel Ltd.", "sector": "Metals & Mining"},
    "AXISBANK.NS": {"symbol": "AXISBANK.NS", "short": "AXISBANK", "name": "Axis Bank Ltd.", "sector": "Financial Services"},
    "WIPRO.NS": {"symbol": "WIPRO.NS", "short": "WIPRO", "name": "Wipro Ltd.", "sector": "Information Technology"},
    "ASIANPAINT.NS": {"symbol": "ASIANPAINT.NS", "short": "ASIANPAINT", "name": "Asian Paints Ltd.", "sector": "Consumer Durables"},
    "ULTRACEMCO.NS": {"symbol": "ULTRACEMCO.NS", "short": "ULTRACEMCO", "name": "UltraTech Cement Ltd.", "sector": "Construction Materials"},
    "ONGC.NS": {"symbol": "ONGC.NS", "short": "ONGC", "name": "Oil & Natural Gas Corporation Ltd.", "sector": "Energy & Utilities"},
    "JSWSTEEL.NS": {"symbol": "JSWSTEEL.NS", "short": "JSWSTEEL", "name": "JSW Steel Ltd.", "sector": "Metals & Mining"},
    "M&M.NS": {"symbol": "M&M.NS", "short": "M&M", "name": "Mahindra & Mahindra Ltd.", "sector": "Automobile"},
    "ADANIENT.NS": {"symbol": "ADANIENT.NS", "short": "ADANIENT", "name": "Adani Enterprises Ltd.", "sector": "Metals & Mining"},
    "TECHM.NS": {"symbol": "TECHM.NS", "short": "TECHM", "name": "Tech Mahindra Ltd.", "sector": "Information Technology"},
    "DRREDDY.NS": {"symbol": "DRREDDY.NS", "short": "DRREDDY", "name": "Dr. Reddy's Laboratories Ltd.", "sector": "Healthcare & Pharma"},
}

US_PRESET_METADATA: Dict[str, Dict[str, str]] = {
    "AAPL": {"symbol": "AAPL", "short": "AAPL", "name": "Apple Inc.", "sector": "Information Technology"},
    "MSFT": {"symbol": "MSFT", "short": "MSFT", "name": "Microsoft Corp.", "sector": "Information Technology"},
    "NVDA": {"symbol": "NVDA", "short": "NVDA", "name": "NVIDIA Corp.", "sector": "Semiconductors"},
    "GOOGL": {"symbol": "GOOGL", "short": "GOOGL", "name": "Alphabet Inc.", "sector": "Communication Services"},
    "AMZN": {"symbol": "AMZN", "short": "AMZN", "name": "Amazon.com Inc.", "sector": "Consumer Discretionary"},
    "META": {"symbol": "META", "short": "META", "name": "Meta Platforms Inc.", "sector": "Communication Services"},
    "JPM": {"symbol": "JPM", "short": "JPM", "name": "JPMorgan Chase & Co.", "sector": "Financials"},
    "V": {"symbol": "V", "short": "V", "name": "Visa Inc.", "sector": "Financials"},
    "JNJ": {"symbol": "JNJ", "short": "JNJ", "name": "Johnson & Johnson", "sector": "Healthcare"},
    "PG": {"symbol": "PG", "short": "PG", "name": "Procter & Gamble Co.", "sector": "Consumer Staples"},
    "XOM": {"symbol": "XOM", "short": "XOM", "name": "Exxon Mobil Corp.", "sector": "Energy"},
    "UNH": {"symbol": "UNH", "short": "UNH", "name": "UnitedHealth Group Inc.", "sector": "Healthcare"},
    "HD": {"symbol": "HD", "short": "HD", "name": "Home Depot Inc.", "sector": "Consumer Discretionary"},
    "MA": {"symbol": "MA", "short": "MA", "name": "Mastercard Inc.", "sector": "Financials"},
    "COST": {"symbol": "COST", "short": "COST", "name": "Costco Wholesale Corp.", "sector": "Consumer Staples"},
}

_NSE_SHORT_TO_FULL: Dict[str, str] = {
    meta["short"]: sym for sym, meta in NSE_PRESET_METADATA.items()
}


def normalize_ticker(ticker: str) -> str:
    """Resolve short Indian NSE tickers like 'RELIANCE' -> 'RELIANCE.NS'."""
    cleaned = ticker.strip().upper()
    if cleaned in _NSE_SHORT_TO_FULL:
        return _NSE_SHORT_TO_FULL[cleaned]
    return cleaned


def normalize_tickers(tickers: List[str]) -> Tuple[List[str], Dict[str, str]]:
    """Normalize tickers and return (normalized_list, normalized_to_input_map)."""
    norm_list: List[str] = []
    seen = set()
    mapping: Dict[str, str] = {}
    for raw in tickers:
        norm = normalize_ticker(raw)
        if norm not in seen:
            seen.add(norm)
            norm_list.append(norm)
            mapping[norm] = raw.strip().upper()
    return norm_list, mapping


def infer_benchmark(tickers: List[str], explicit_benchmark: str | None = None) -> str:
    """Pick ^NSEI for Indian .NS tickers, else ^GSPC unless explicitly specified."""
    if explicit_benchmark:
        return explicit_benchmark.strip().upper()
    if any(t.endswith(".NS") or t.endswith(".BO") for t in tickers):
        return "^NSEI"
    return "^GSPC"


def get_ticker_metadata(ticker: str) -> Dict[str, str]:
    """Return company name and sector for known presets, with sensible fallback."""
    norm = normalize_ticker(ticker)
    if norm in NSE_PRESET_METADATA:
        return NSE_PRESET_METADATA[norm]
    if norm in US_PRESET_METADATA:
        return US_PRESET_METADATA[norm]
    return {
        "symbol": norm,
        "short": norm.replace(".NS", "").replace(".BO", ""),
        "name": norm,
        "sector": "Equities",
    }
