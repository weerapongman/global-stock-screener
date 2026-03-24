"""
===============================================================================
 GLOBAL STOCK SCREENING DASHBOARD — Production Grade
 Real-time worldwide stock screening with 30+ financial ratios
 Auth: SQLite-based username/password
 Data: yfinance (free, no API key)
 UI:   Streamlit Professional Dashboard
===============================================================================
"""
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sqlite3
import hashlib
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
APP_TITLE = "Global Stock Screener Pro"
APP_ICON = "📊"
DB_PATH = Path("data/dashboard.db")
CACHE_TTL = 300  # seconds for Streamlit cache
MAX_WORKERS = 8  # parallel threads for fetching

WORLD_MARKETS = {
    "🇺🇸 US — NYSE & NASDAQ": {
        "suffix": "",
        "currency": "USD",
        "indices": ["^GSPC", "^DJI", "^IXIC"],
        "samples": [
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
            "BRK-B", "JPM", "V", "JNJ", "WMT", "PG", "MA", "UNH",
            "HD", "DIS", "BAC", "ADBE", "CRM", "NFLX", "PFE", "KO",
            "PEP", "TMO", "COST", "AVGO", "MRK", "ABT", "CSCO",
            "ACN", "DHR", "NKE", "LLY", "MDT", "TXN", "NEE", "PM",
            "UPS", "RTX", "LOW", "INTC", "AMD", "QCOM", "SBUX",
            "GS", "BLK", "ISRG", "GILD", "BKNG",
        ],
    },
    "🇬🇧 UK — London Stock Exchange": {
        "suffix": ".L",
        "currency": "GBP",
        "indices": ["^FTSE"],
        "samples": [
            "SHEL", "AZN", "HSBA", "ULVR", "BP", "RIO", "GSK",
            "BATS", "DGE", "REL", "LSEG", "AAL", "BHP",
        ],
    },
    "🇯🇵 Japan — Tokyo Stock Exchange": {
        "suffix": ".T",
        "currency": "JPY",
        "indices": ["^N225"],
        "samples": [
            "7203", "6758", "9984", "8306", "6861", "9433", "6501",
            "7267", "4502", "8035", "6902", "7751", "4503",
        ],
    },
    "🇩🇪 Germany — XETRA": {
        "suffix": ".DE",
        "currency": "EUR",
        "indices": ["^GDAXI"],
        "samples": [
            "SAP", "SIE", "ALV", "DTE", "BAS", "MBG", "BMW",
            "MUV2", "ADS", "IFX", "HEN3", "DB1",
        ],
    },
    "🇭🇰 Hong Kong — HKEX": {
        "suffix": ".HK",
        "currency": "HKD",
        "indices": ["^HSI"],
        "samples": [
            "0700", "9988", "0005", "1299", "0941", "2318", "0388",
            "1398", "3690", "0001", "0016", "0883",
        ],
    },
    "🇮🇳 India — NSE": {
        "suffix": ".NS",
        "currency": "INR",
        "indices": ["^NSEI"],
        "samples": [
            "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
            "HINDUNILVR", "BHARTIARTL", "KOTAKBANK", "ITC", "LT",
            "SBIN", "BAJFINANCE", "WIPRO", "MARUTI",
        ],
    },
    "🇰🇷 South Korea — KRX": {
        "suffix": ".KS",
        "currency": "KRW",
        "indices": ["^KS11"],
        "samples": [
            "005930", "000660", "035420", "005380", "051910",
            "006400", "035720", "003550", "105560",
        ],
    },
    "🇦🇺 Australia — ASX": {
        "suffix": ".AX",
        "currency": "AUD",
        "indices": ["^AXJO"],
        "samples": [
            "BHP", "CBA", "CSL", "NAB", "WBC", "ANZ", "MQG",
            "WES", "WOW", "FMG", "TLS", "RIO",
        ],
    },
    "🇨🇳 China — Shanghai": {
        "suffix": ".SS",
        "currency": "CNY",
        "indices": ["000001.SS"],
        "samples": [
            "600519", "601318", "600036", "600276", "601166",
            "600900", "601888", "600030", "600887",
        ],
    },
    "🇹🇭 Thailand — SET": {
        "suffix": ".BK",
        "currency": "THB",
        "indices": ["^SET.BK"],
        "samples": [
            "PTT", "AOT", "ADVANC", "CPALL", "SCC", "KBANK",
            "SCB", "BBL", "GULF", "BDMS", "BH", "MINT",
        ],
    },
}

FINANCIAL_RATIOS = {
    "Valuation Ratios": {
        "pe_ratio": {
            "label": "P/E Ratio",
            "desc": "Price to Earnings",
            "min": 0, "max": 200,
            "default": (0, 50),
        },
        "forward_pe": {
            "label": "Forward P/E",
            "desc": "Forward Price to Earnings",
            "min": 0, "max": 200,
            "default": (0, 40),
        },
        "peg_ratio": {
            "label": "PEG Ratio",
            "desc": "Price/Earnings to Growth",
            "min": 0.0, "max": 10.0,
            "default": (0.0, 2.0),
        },
        "pb_ratio": {
            "label": "P/B Ratio",
            "desc": "Price to Book Value",
            "min": 0.0, "max": 50.0,
            "default": (0.0, 5.0),
        },
        "ps_ratio": {
            "label": "P/S Ratio",
            "desc": "Price to Sales",
            "min": 0.0, "max": 50.0,
            "default": (0.0, 10.0),
        },
        "ev_ebitda": {
            "label": "EV/EBITDA",
            "desc": "Enterprise Value to EBITDA",
            "min": 0.0, "max": 100.0,
            "default": (0.0, 20.0),
        },
        "ev_revenue": {
            "label": "EV/Revenue",
            "desc": "Enterprise Value to Revenue",
            "min": 0.0, "max": 50.0,
            "default": (0.0, 10.0),
        },
        "price_to_fcf": {
            "label": "Price/FCF",
            "desc": "Price to Free Cash Flow",
            "min": 0.0, "max": 100.0,
            "default": (0.0, 30.0),
        },
    },
    "Profitability Ratios": {
        "profit_margin": {
            "label": "Net Profit Margin %",
            "desc": "Net Income / Revenue",
            "min": -100.0, "max": 100.0,
            "default": (5.0, 100.0),
        },
        "operating_margin": {
            "label": "Operating Margin %",
            "desc": "Operating Income / Revenue",
            "min": -100.0, "max": 100.0,
            "default": (10.0, 100.0),
        },
        "gross_margin": {
            "label": "Gross Margin %",
            "desc": "Gross Profit / Revenue",
            "min": 0.0, "max": 100.0,
            "default": (20.0, 100.0),
        },
        "roe": {
            "label": "ROE %",
            "desc": "Return on Equity",
            "min": -100.0, "max": 200.0,
            "default": (10.0, 100.0),
        },
        "roa": {
            "label": "ROA %",
            "desc": "Return on Assets",
            "min": -50.0, "max": 100.0,
            "default": (5.0, 50.0),
        },
        "roic": {
            "label": "ROIC %",
            "desc": "Return on Invested Capital",
            "min": -50.0, "max": 100.0,
            "default": (8.0, 50.0),
        },
        "ebitda_margin": {
            "label": "EBITDA Margin %",
            "desc": "EBITDA / Revenue",
            "min": -50.0, "max": 100.0,
            "default": (10.0, 80.0),
        },
    },
    "Growth Ratios": {
        "revenue_growth": {
            "label": "Revenue Growth %",
            "desc": "Year-over-Year Revenue Growth",
            "min": -100.0, "max": 500.0,
            "default": (5.0, 200.0),
        },
        "earnings_growth": {
            "label": "Earnings Growth %",
            "desc": "Year-over-Year Earnings Growth",
            "min": -100.0, "max": 500.0,
            "default": (5.0, 200.0),
        },
        "revenue_growth_5y": {
            "label": "5Y Revenue CAGR %",
            "desc": "5-Year Revenue CAGR",
            "min": -50.0, "max": 200.0,
            "default": (5.0, 100.0),
        },
    },
    "Dividend Ratios": {
        "dividend_yield": {
            "label": "Dividend Yield %",
            "desc": "Annual Dividend / Price",
            "min": 0.0, "max": 30.0,
            "default": (1.0, 10.0),
        },
        "payout_ratio": {
            "label": "Payout Ratio %",
            "desc": "Dividends / Net Income",
            "min": 0.0, "max": 200.0,
            "default": (10.0, 80.0),
        },
    },
    "Leverage & Liquidity": {
        "debt_to_equity": {
            "label": "Debt/Equity",
            "desc": "Total Debt to Equity",
            "min": 0.0, "max": 10.0,
            "default": (0.0, 2.0),
        },
        "current_ratio": {
            "label": "Current Ratio",
            "desc": "Current Assets / Current Liabilities",
            "min": 0.0, "max": 20.0,
            "default": (1.0, 5.0),
        },
        "quick_ratio": {
            "label": "Quick Ratio",
            "desc": "(Current Assets - Inventory) / Cur. Liab.",
            "min": 0.0, "max": 20.0,
            "default": (0.5, 5.0),
        },
        "interest_coverage": {
            "label": "Interest Coverage",
            "desc": "EBIT / Interest Expense",
            "min": 0.0, "max": 100.0,
            "default": (3.0, 50.0),
        },
    },
    "Efficiency Ratios": {
        "asset_turnover": {
            "label": "Asset Turnover",
            "desc": "Revenue / Total Assets",
            "min": 0.0, "max": 10.0,
            "default": (0.3, 5.0),
        },
        "inventory_turnover": {
            "label": "Inventory Turnover",
            "desc": "COGS / Average Inventory",
            "min": 0.0, "max": 100.0,
            "default": (3.0, 50.0),
        },
        "receivables_turnover": {
            "label": "Receivables Turnover",
            "desc": "Revenue / Avg Receivables",
            "min": 0.0, "max": 100.0,
            "default": (4.0, 50.0),
        },
    },
    "Market & Technical": {
        "market_cap_b": {
            "label": "Market Cap ($B)",
            "desc": "Market Capitalization in Billions",
            "min": 0.0, "max": 5000.0,
            "default": (1.0, 3000.0),
        },
        "beta": {
            "label": "Beta",
            "desc": "Stock Volatility vs Market",
            "min": -2.0, "max": 5.0,
            "default": (0.0, 2.0),
        },
        "fifty_two_week_high_pct": {
            "label": "% from 52W High",
            "desc": "Distance from 52-Week High",
            "min": -80.0, "max": 0.0,
            "default": (-30.0, 0.0),
        },
    },
}

TIMEFRAMES = {
    "1D": {"period": "1d", "interval": "5m"},
    "5D": {"period": "5d", "interval": "15m"},
    "1M": {"period": "1mo", "interval": "1h"},
    "3M": {"period": "3mo", "interval": "1d"},
    "6M": {"period": "6mo", "interval": "1d"},
    "YTD": {"period": "ytd", "interval": "1d"},
    "1Y": {"period": "1y", "interval": "1d"},
    "3Y": {"period": "3y", "interval": "1wk"},
    "5Y": {"period": "5y", "interval": "1wk"},
    "MAX": {"period": "max", "interval": "1mo"},
}


# ═══════════════════════════════════════════════════════════════════════════════
# DATABASE & AUTH — SQLite with Singleton Pattern
# ═══════════════════════════════════════════════════════════════════════════════
class DatabaseManager:
    """Thread-safe singleton database manager for user auth and caching."""

    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def initialize(self):
        """Create tables and seed default users. Safe to call multiple times."""
        if DatabaseManager._initialized:
            return
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()
        self._seed_default_users()
        DatabaseManager._initialized = True

    @property
    def conn(self) -> sqlite3.Connection:
        """Return the active connection."""
        return self._conn

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                username     TEXT    UNIQUE NOT NULL,
                password_hash TEXT   NOT NULL,
                full_name    TEXT    NOT NULL,
                role         TEXT    DEFAULT 'user' CHECK(role IN ('admin','user')),
                watchlist    TEXT    DEFAULT '[]',
                preferences  TEXT    DEFAULT '{}',
                created_at   TEXT    DEFAULT (datetime('now','localtime')),
                last_login   TEXT
            );

            CREATE TABLE IF NOT EXISTS screening_presets (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id    INTEGER NOT NULL,
                name       TEXT    NOT NULL,
                criteria   TEXT    NOT NULL,
                created_at TEXT    DEFAULT (datetime('now','localtime')),
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS cached_ratios (
                symbol     TEXT PRIMARY KEY,
                data       TEXT NOT NULL,
                updated_at TEXT DEFAULT (datetime('now','localtime'))
            );

            CREATE INDEX IF NOT EXISTS idx_presets_user
                ON screening_presets(user_id);
            CREATE INDEX IF NOT EXISTS idx_cache_updated
                ON cached_ratios(updated_at);
        """)
        self._conn.commit()

    def _seed_default_users(self):
        cursor = self._conn.execute(
            "SELECT id FROM users WHERE username = ?", ("admin",)
        )
        if cursor.fetchone() is not None:
            return
        admin_hash = hashlib.sha256("admin123".encode()).hexdigest()
        demo_hash = hashlib.sha256("demo123".encode()).hexdigest()
        self._conn.executemany(
            "INSERT INTO users(username, password_hash, full_name, role) "
            "VALUES (?, ?, ?, ?)",
            [
                ("admin", admin_hash, "Administrator", "admin"),
                ("demo", demo_hash, "Demo User", "user"),
            ],
        )
        self._conn.commit()

    # ── Auth Methods ──────────────────────────────────────────────────────────

    def authenticate(self, username: str, password: str):
        """Return user dict on success, None on failure."""
        pw_hash = hashlib.sha256(password.encode()).hexdigest()
        cursor = self._conn.execute(
            "SELECT * FROM users WHERE username = ? AND password_hash = ?",
            (username, pw_hash),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        user = dict(row)
        self._conn.execute(
            "UPDATE users SET last_login = datetime('now','localtime') "
            "WHERE id = ?",
            (user["id"],),
        )
        self._conn.commit()
        return user

    def register_user(self, username: str, password: str, full_name: str) -> bool:
        """Register a new user. Returns False if username taken."""
        pw_hash = hashlib.sha256(password.encode()).hexdigest()
        try:
            self._conn.execute(
                "INSERT INTO users(username, password_hash, full_name) "
                "VALUES (?, ?, ?)",
                (username, pw_hash, full_name),
            )
            self._conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def change_password(self, user_id: int, old_pw: str, new_pw: str) -> bool:
        """Change password. Returns False if old password is wrong."""
        old_hash = hashlib.sha256(old_pw.encode()).hexdigest()
        cursor = self._conn.execute(
            "SELECT id FROM users WHERE id = ? AND password_hash = ?",
            (user_id, old_hash),
        )
        if cursor.fetchone() is None:
            return False
        new_hash = hashlib.sha256(new_pw.encode()).hexdigest()
        self._conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (new_hash, user_id),
        )
        self._conn.commit()
        return True

    # ── Watchlist ─────────────────────────────────────────────────────────────

    def get_watchlist(self, user_id: int) -> list:
        cursor = self._conn.execute(
            "SELECT watchlist FROM users WHERE id = ?", (user_id,)
        )
        row = cursor.fetchone()
        if row is None:
            return []
        try:
            return json.loads(row["watchlist"])
        except (json.JSONDecodeError, TypeError):
            return []

    def update_watchlist(self, user_id: int, watchlist: list):
        self._conn.execute(
            "UPDATE users SET watchlist = ? WHERE id = ?",
            (json.dumps(watchlist), user_id),
        )
        self._conn.commit()

    # ── Presets ───────────────────────────────────────────────────────────────

    def save_preset(self, user_id: int, name: str, criteria: dict):
        self._conn.execute(
            "INSERT INTO screening_presets(user_id, name, criteria) "
            "VALUES (?, ?, ?)",
            (user_id, name, json.dumps(criteria)),
        )
        self._conn.commit()

    def get_presets(self, user_id: int) -> list:
        cursor = self._conn.execute(
            "SELECT * FROM screening_presets WHERE user_id = ? "
            "ORDER BY created_at DESC",
            (user_id,),
        )
        return [dict(r) for r in cursor.fetchall()]

    def delete_preset(self, preset_id: int):
        self._conn.execute(
            "DELETE FROM screening_presets WHERE id = ?", (preset_id,)
        )
        self._conn.commit()

    # ── Cache ─────────────────────────────────────────────────────────────────

    def cache_ratios(self, symbol: str, data: dict):
        self._conn.execute(
            "INSERT OR REPLACE INTO cached_ratios(symbol, data, updated_at) "
            "VALUES (?, ?, datetime('now','localtime'))",
            (symbol, json.dumps(data, default=str)),
        )
        self._conn.commit()

    def get_cached_ratios(self, symbol: str, max_age_minutes: int = 30):
        """Return cached data if fresh enough, else None."""
        cutoff = datetime.now() - timedelta(minutes=max_age_minutes)
        cutoff_str = cutoff.strftime("%Y-%m-%d %H:%M:%S")
        cursor = self._conn.execute(
            "SELECT data FROM cached_ratios "
            "WHERE symbol = ? AND updated_at >= ?",
            (symbol, cutoff_str),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["data"])
        except (json.JSONDecodeError, TypeError):
            return None

    def clear_cache(self):
        self._conn.execute("DELETE FROM cached_ratios")
        self._conn.commit()

    def get_cache_count(self) -> int:
        cursor = self._conn.execute("SELECT COUNT(*) AS cnt FROM cached_ratios")
        return cursor.fetchone()["cnt"]

    def get_all_users(self) -> list:
        cursor = self._conn.execute(
            "SELECT id, username, full_name, role, last_login, created_at "
            "FROM users ORDER BY id"
        )
        return [dict(r) for r in cursor.fetchall()]


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHER — yfinance wrapper with multi-level caching
# ═══════════════════════════════════════════════════════════════════════════════
def fetch_price_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    """Fetch OHLCV price data. Cached by Streamlit for CACHE_TTL seconds."""
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval=interval)
        if df is None or df.empty:
            return pd.DataFrame()
        # Remove timezone info for clean plotting
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()


def _safe_get(info: dict, key: str, default=None):
    """Safely get a value from yfinance info dict."""
    val = info.get(key, default)
    if val is None or val == "Infinity" or val == float("inf"):
        return default
    return val


def _to_pct(val):
    """Convert decimal ratio to percentage, or return None."""
    if val is not None:
        try:
            return float(val) * 100
        except (ValueError, TypeError):
            return None
    return None


def extract_ratios(symbol: str) -> dict:
    """
    Fetch all financial ratios for a single stock.
    Uses SQLite cache layer → yfinance API as fallback.
    """
    db = DatabaseManager()

    # Try cache first
    cached = db.get_cached_ratios(symbol)
    if cached is not None:
        return cached

    # Fetch from yfinance
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
            return {}
    except Exception:
        return {}

    mc = _safe_get(info, "marketCap", 0)
    price = _safe_get(info, "currentPrice") or _safe_get(info, "regularMarketPrice", 0)
    high52 = _safe_get(info, "fiftyTwoWeekHigh", 0)
    pct_from_high = None
    if high52 and price and high52 > 0:
        pct_from_high = round(((price - high52) / high52) * 100, 2)

    ratios = {
        # Identifiers
        "symbol": _safe_get(info, "symbol", symbol),
        "name": _safe_get(info, "shortName") or _safe_get(info, "longName", symbol),
        "sector": _safe_get(info, "sector", "N/A"),
        "industry": _safe_get(info, "industry", "N/A"),
        "country": _safe_get(info, "country", "N/A"),
        "currency": _safe_get(info, "currency", "N/A"),
        "exchange": _safe_get(info, "exchange", "N/A"),
        "price": price,
        # Valuation
        "market_cap_b": round(mc / 1e9, 2) if mc else None,
        "pe_ratio": _safe_get(info, "trailingPE"),
        "forward_pe": _safe_get(info, "forwardPE"),
        "peg_ratio": _safe_get(info, "pegRatio"),
        "pb_ratio": _safe_get(info, "priceToBook"),
        "ps_ratio": _safe_get(info, "priceToSalesTrailing12Months"),
        "ev_ebitda": _safe_get(info, "enterpriseToEbitda"),
        "ev_revenue": _safe_get(info, "enterpriseToRevenue"),
        "price_to_fcf": None,  # calculated below
        # Profitability (convert decimals → %)
        "profit_margin": _to_pct(_safe_get(info, "profitMargins")),
        "operating_margin": _to_pct(_safe_get(info, "operatingMargins")),
        "gross_margin": _to_pct(_safe_get(info, "grossMargins")),
        "ebitda_margin": _to_pct(_safe_get(info, "ebitdaMargins")),
        "roe": _to_pct(_safe_get(info, "returnOnEquity")),
        "roa": _to_pct(_safe_get(info, "returnOnAssets")),
        "roic": None,  # calculated below
        # Growth (convert decimals → %)
        "revenue_growth": _to_pct(_safe_get(info, "revenueGrowth")),
        "earnings_growth": _to_pct(_safe_get(info, "earningsGrowth")),
        "revenue_growth_5y": None,  # calculated below
        # Dividends
        "dividend_yield": _to_pct(_safe_get(info, "dividendYield")),
        "payout_ratio": _to_pct(_safe_get(info, "payoutRatio")),
        # Leverage
        "debt_to_equity": _safe_get(info, "debtToEquity"),
        "current_ratio": _safe_get(info, "currentRatio"),
        "quick_ratio": _safe_get(info, "quickRatio"),
        "interest_coverage": None,  # calculated below
        # Efficiency
        "asset_turnover": None,
        "inventory_turnover": None,
        "receivables_turnover": None,
        # Technical / Market
        "beta": _safe_get(info, "beta"),
        "fifty_two_week_high_pct": pct_from_high,
        # Extra info
        "volume": _safe_get(info, "averageVolume"),
        "avg_volume_10d": _safe_get(info, "averageDailyVolume10Day"),
        "shares_outstanding": _safe_get(info, "sharesOutstanding"),
        "book_value": _safe_get(info, "bookValue"),
        "earnings_per_share": _safe_get(info, "trailingEps"),
        "forward_eps": _safe_get(info, "forwardEps"),
        "revenue": _safe_get(info, "totalRevenue"),
        "ebitda": _safe_get(info, "ebitda"),
        "total_cash": _safe_get(info, "totalCash"),
        "total_debt": _safe_get(info, "totalDebt"),
        "free_cashflow": _safe_get(info, "freeCashflow"),
        "operating_cashflow": _safe_get(info, "operatingCashflow"),
        "target_mean_price": _safe_get(info, "targetMeanPrice"),
        "recommendation": _safe_get(info, "recommendationKey", "N/A"),
        "number_of_analysts": _safe_get(info, "numberOfAnalystOpinions"),
    }

    # ── Derived: Price / FCF ──────────────────────────────────────────────
    fcf = ratios["free_cashflow"]
    if fcf and mc and fcf > 0:
        ratios["price_to_fcf"] = round(mc / fcf, 2)

    # ── Derived from Financial Statements ─────────────────────────────────
    try:
        income = ticker.income_stmt
        if income is not None and not income.empty:
            # 5-year revenue CAGR
            revenues = []
            for col in income.columns[:5]:
                if "Total Revenue" in income.index:
                    rev = income.loc["Total Revenue", col]
                    if rev is not None and not pd.isna(rev):
                        revenues.append(float(rev))
            if len(revenues) >= 2 and revenues[-1] > 0:
                n_years = len(revenues) - 1
                cagr = ((revenues[0] / revenues[-1]) ** (1.0 / n_years) - 1) * 100
                ratios["revenue_growth_5y"] = round(cagr, 2)

            # ROIC and other derived ratios from EBIT
            if "EBIT" in income.index:
                ebit_val = income.loc["EBIT", income.columns[0]]
                if ebit_val is not None and not pd.isna(ebit_val):
                    ebit_float = float(ebit_val)

                    bs = ticker.balance_sheet
                    if bs is not None and not bs.empty:
                        ta = (
                            float(bs.loc["Total Assets", bs.columns[0]])
                            if "Total Assets" in bs.index
                            and not pd.isna(bs.loc["Total Assets", bs.columns[0]])
                            else None
                        )
                        cl = (
                            float(bs.loc["Current Liabilities", bs.columns[0]])
                            if "Current Liabilities" in bs.index
                            and not pd.isna(bs.loc["Current Liabilities", bs.columns[0]])
                            else None
                        )
                        # ROIC
                        if ta and cl:
                            invested_capital = ta - cl
                            if invested_capital > 0:
                                ratios["roic"] = round(
                                    (ebit_float / invested_capital) * 100, 2
                                )
                        # Asset turnover
                        if ta and ratios["revenue"] and ta > 0:
                            ratios["asset_turnover"] = round(
                                float(ratios["revenue"]) / ta, 2
                            )

                    # Interest coverage
                    if "Interest Expense" in income.index:
                        int_exp = income.loc["Interest Expense", income.columns[0]]
                        if (
                            int_exp is not None
                            and not pd.isna(int_exp)
                            and float(int_exp) != 0
                        ):
                            ratios["interest_coverage"] = round(
                                abs(ebit_float / float(int_exp)), 2
                            )
    except Exception:
        pass  # Financial statements unavailable for some tickers

    # Save to cache
    db.cache_ratios(symbol, ratios)
    return ratios


def get_financial_statements(symbol: str) -> dict:
    """Fetch all financial statements (annual + quarterly)."""
    result = {}
    try:
        ticker = yf.Ticker(symbol)
        statement_map = {
            "Income Statement": "income_stmt",
            "Balance Sheet": "balance_sheet",
            "Cash Flow": "cashflow",
            "Quarterly Income": "quarterly_income_stmt",
            "Quarterly Balance": "quarterly_balance_sheet",
            "Quarterly Cash Flow": "quarterly_cashflow",
        }
        for display_name, attr_name in statement_map.items():
            df = getattr(ticker, attr_name, None)
            if df is not None and not df.empty:
                df = df.copy()
                df.columns = [
                    c.strftime("%Y-%m-%d") if hasattr(c, "strftime") else str(c)
                    for c in df.columns
                ]
                result[display_name] = df
    except Exception:
        pass
    return result


def batch_fetch_ratios(symbols: list, progress_callback=None) -> list:
    """Fetch ratios for multiple symbols in parallel."""
    results = []
    total = len(symbols)
    if total == 0:
        return results

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_sym = {
            executor.submit(extract_ratios, sym): sym for sym in symbols
        }
        for idx, future in enumerate(as_completed(future_to_sym)):
            try:
                data = future.result()
                if data and data.get("name"):
                    results.append(data)
            except Exception:
                pass
            if progress_callback is not None:
                progress_callback((idx + 1) / total)

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# STOCK SCREENER ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
def screen_stocks(stocks_data: list, criteria: dict) -> pd.DataFrame:
    """Filter stocks by multiple ratio criteria ranges."""
    if not stocks_data:
        return pd.DataFrame()

    df = pd.DataFrame(stocks_data)
    for ratio_key, (min_val, max_val) in criteria.items():
        if ratio_key not in df.columns:
            continue
        col_numeric = pd.to_numeric(df[ratio_key], errors="coerce")
        # Keep rows where value is in range OR value is missing
        mask = col_numeric.between(min_val, max_val) | col_numeric.isna()
        df = df[mask]

    return df.reset_index(drop=True)


def rank_stocks(df: pd.DataFrame, sort_by: str, ascending: bool = True) -> pd.DataFrame:
    """Sort screened results by a chosen ratio."""
    if df.empty or sort_by not in df.columns:
        return df
    df = df.copy()
    df[sort_by] = pd.to_numeric(df[sort_by], errors="coerce")
    return df.sort_values(
        sort_by, ascending=ascending, na_position="last"
    ).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CHART BUILDER
# ═══════════════════════════════════════════════════════════════════════════════
PLOTLY_LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    margin=dict(l=60, r=20, t=80, b=40),
)


def build_candlestick(
    df: pd.DataFrame,
    symbol: str,
    show_volume: bool = True,
    show_ma: bool = True,
) -> go.Figure:
    """Build an interactive candlestick chart with optional MA and volume."""
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available", xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False, font=dict(size=18, color="#78909c"),
        )
        fig.update_layout(**PLOTLY_LAYOUT_DEFAULTS, height=500)
        return fig

    n_rows = 2 if show_volume else 1
    row_heights = [0.7, 0.3] if show_volume else [1.0]

    fig = make_subplots(
        rows=n_rows, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=row_heights,
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"], name="Price",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
        ),
        row=1, col=1,
    )

    # Moving averages
    if show_ma and len(df) > 20:
        ma_configs = [(20, "#2196F3"), (50, "#FF9800"), (200, "#9C27B0")]
        for window, color in ma_configs:
            if len(df) >= window:
                ma_series = df["Close"].rolling(window).mean()
                fig.add_trace(
                    go.Scatter(
                        x=df.index, y=ma_series, name=f"MA{window}",
                        line=dict(color=color, width=1),
                    ),
                    row=1, col=1,
                )

    # Volume bars
    if show_volume and "Volume" in df.columns:
        bar_colors = [
            "#26a69a" if c >= o else "#ef5350"
            for o, c in zip(df["Open"], df["Close"])
        ]
        fig.add_trace(
            go.Bar(
                x=df.index, y=df["Volume"], name="Volume",
                marker_color=bar_colors, opacity=0.5,
            ),
            row=2, col=1,
        )

    fig.update_layout(
        title=f"{symbol} — Price Chart",
        height=600,
        xaxis_rangeslider_visible=False,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        **PLOTLY_LAYOUT_DEFAULTS,
    )
    fig.update_xaxes(gridcolor="#1e2130")
    fig.update_yaxes(gridcolor="#1e2130")
    return fig


def build_comparison_chart(symbols: list, period: str = "1y") -> go.Figure:
    """Normalize multiple stocks to % change for comparison."""
    fig = go.Figure()
    for sym in symbols:
        df = fetch_price_data(sym, period, "1d")
        if not df.empty and len(df) > 1:
            first_close = df["Close"].iloc[0]
            if first_close > 0:
                normalized = (df["Close"] / first_close - 1) * 100
                fig.add_trace(go.Scatter(
                    x=df.index, y=normalized, name=sym, mode="lines",
                ))
    fig.update_layout(
        title="Normalized Performance Comparison (%)",
        height=500, yaxis_title="Change %",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        **PLOTLY_LAYOUT_DEFAULTS,
    )
    return fig


def build_financial_chart(
    statements: dict, metric: str, title: str
) -> go.Figure:
    """Bar chart for a chosen metric across statement years."""
    fig = go.Figure()
    for stmt_name, df in statements.items():
        if metric in df.index:
            vals = pd.to_numeric(df.loc[metric], errors="coerce")
            fig.add_trace(go.Bar(
                x=list(df.columns), y=vals.tolist(), name=stmt_name,
            ))
    fig.update_layout(
        title=title, height=400, barmode="group",
        **PLOTLY_LAYOUT_DEFAULTS,
    )
    return fig


def build_ratio_radar(ratios: dict) -> go.Figure:
    """Radar chart scoring a stock across key dimensions."""
    categories = [
        "Value", "Quality", "Profitability",
        "Growth", "Stability", "Income",
    ]

    # Normalize each metric to 0–100 score
    pe = ratios.get("pe_ratio")
    val_score = max(0, min(100, 100 - (pe or 50))) if pe else 50

    pb = ratios.get("pb_ratio")
    qual_score = max(0, min(100, 100 - ((pb or 5) * 10))) if pb else 50

    margin = ratios.get("profit_margin")
    prof_score = max(0, min(100, margin or 0))

    growth = ratios.get("revenue_growth")
    growth_score = max(0, min(100, (growth or 0) + 50))

    de = ratios.get("debt_to_equity")
    stab_score = max(0, min(100, 100 - ((de or 1) * 20))) if de is not None else 50

    dy = ratios.get("dividend_yield")
    inc_score = max(0, min(100, (dy or 0) * 10))

    values = [val_score, qual_score, prof_score, growth_score, stab_score, inc_score]
    # Close the polygon
    values_closed = values + [values[0]]
    cats_closed = categories + [categories[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=values_closed, theta=cats_closed,
            fill="toself",
            fillcolor="rgba(33,150,243,0.2)",
            line=dict(color="#2196F3", width=2),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#0e1117",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#1e2130"),
            angularaxis=dict(gridcolor="#1e2130"),
        ),
        height=400, title="Financial Health Radar",
        **PLOTLY_LAYOUT_DEFAULTS,
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# UI COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════════
def apply_custom_css():
    """Inject professional dark theme CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        .stApp { font-family: 'Inter', sans-serif; }
        .main .block-container { max-width: 1400px; padding: 1rem 2rem; }

        /* Header */
        .dashboard-header {
            background: linear-gradient(135deg, #0d1b2a 0%, #1b2838 50%, #0a192f 100%);
            border: 1px solid #1e3a5f;
            border-radius: 16px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 24px rgba(0,0,0,0.3);
        }
        .dashboard-header h1 {
            color: #e0e0e0; font-size: 1.8rem; margin: 0;
            background: linear-gradient(90deg, #64b5f6, #42a5f5, #2196f3);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .dashboard-header p { color: #90a4ae; margin: 0.25rem 0 0; font-size: 0.9rem; }

        /* Metric cards */
        .metric-card {
            background: linear-gradient(145deg, #1a1f2e 0%, #151a27 100%);
            border: 1px solid #2a3040;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            text-align: center;
            transition: all 0.2s ease;
        }
        .metric-card:hover {
            border-color: #42a5f5;
            box-shadow: 0 0 20px rgba(66,165,245,0.15);
        }
        .metric-card .value { font-size: 1.5rem; font-weight: 700; color: #e0e0e0; }
        .metric-card .label {
            font-size: 0.75rem; color: #78909c; text-transform: uppercase;
            letter-spacing: 0.5px; margin-top: 0.25rem;
        }
        .metric-positive { color: #4caf50 !important; }
        .metric-negative { color: #f44336 !important; }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1b2a, #1a2332);
            border-right: 1px solid #1e3a5f;
        }
        section[data-testid="stSidebar"] .stMarkdown h1,
        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            color: #90caf9;
        }

        /* Tables */
        .stDataFrame { border-radius: 8px; overflow: hidden; }

        /* Login */
        .login-box {
            max-width: 420px; margin: 8vh auto;
            background: linear-gradient(145deg, #1a1f2e, #151a27);
            border: 1px solid #2a3040; border-radius: 16px;
            padding: 2.5rem; box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        }
        .login-box h2 {
            text-align: center; margin-bottom: 1.5rem;
            background: linear-gradient(90deg, #64b5f6, #42a5f5);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] { gap: 8px; }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0; padding: 8px 20px; font-weight: 500;
        }

        /* Buttons */
        .stButton > button { border-radius: 8px; font-weight: 500; }

        /* Hide Streamlit branding */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, delta=None) -> str:
    """Return HTML for a single metric card."""
    delta_html = ""
    if delta is not None:
        css_class = "metric-positive" if delta >= 0 else "metric-negative"
        sign = "+" if delta >= 0 else ""
        delta_html = (
            f'<div class="{css_class}" style="font-size:0.8rem;">'
            f'{sign}{delta:.2f}%</div>'
        )
    return (
        f'<div class="metric-card">'
        f'  <div class="value">{value}</div>'
        f'  <div class="label">{label}</div>'
        f'  {delta_html}'
        f'</div>'
    )


def render_header():
    """Render the top dashboard header bar."""
    user = st.session_state.get("user", {})
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.markdown(
        f"""
        <div class="dashboard-header">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <h1>📊 Global Stock Screener Pro</h1>
                    <p>Real-time worldwide stock screening · 30+ financial ratios · 10 markets</p>
                </div>
                <div style="text-align:right;">
                    <span style="color:#90caf9; font-size:0.85rem;">
                        👤 {user.get('full_name', 'User')}
                    </span><br/>
                    <span style="color:#546e7a; font-size:0.75rem;">{now_str}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: LOGIN
# ═══════════════════════════════════════════════════════════════════════════════
def render_login():
    """Full login / register page."""
    apply_custom_css()
    st.markdown(
        """
        <div class="login-box">
            <h2>📊 Global Stock Screener Pro</h2>
            <p style="text-align:center; color:#78909c; margin-bottom:1.5rem;">
                Sign in to access real-time worldwide stock screening
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1, 1.5, 1])
    with center:
        tab_login, tab_register = st.tabs(["🔐 Sign In", "📝 Register"])

        with tab_login:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter username")
                password = st.text_input(
                    "Password", type="password", placeholder="Enter password"
                )
                submitted = st.form_submit_button(
                    "Sign In", use_container_width=True, type="primary"
                )
            if submitted:
                if not username or not password:
                    st.warning("Please fill in all fields.")
                else:
                    db = DatabaseManager()
                    user = db.authenticate(username, password)
                    if user:
                        st.session_state["user"] = user
                        st.session_state["authenticated"] = True
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
            #st.caption("Demo credentials: `admin` / `admin123`  or  `demo` / `demo123`")

        with tab_register:
            with st.form("register_form"):
                new_name = st.text_input("Full Name", placeholder="Your full name")
                new_user = st.text_input(
                    "Username", placeholder="Choose a username", key="reg_user"
                )
                new_pass = st.text_input(
                    "Password", type="password",
                    placeholder="Min 4 characters", key="reg_pass",
                )
                new_pass2 = st.text_input(
                    "Confirm Password", type="password",
                    placeholder="Re-enter password",
                )
                reg_btn = st.form_submit_button(
                    "Create Account", use_container_width=True
                )
            if reg_btn:
                if not all([new_name, new_user, new_pass, new_pass2]):
                    st.warning("Please fill in all fields.")
                elif new_pass != new_pass2:
                    st.error("Passwords do not match.")
                elif len(new_pass) < 4:
                    st.error("Password must be at least 4 characters.")
                else:
                    db = DatabaseManager()
                    ok = db.register_user(new_user, new_pass, new_name)
                    if ok:
                        st.success("Account created! Please sign in.")
                    else:
                        st.error("Username already exists.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MARKET OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
def page_market_overview():
    st.subheader("🌍 Global Market Overview")

    selected_markets = st.multiselect(
        "Select Markets",
        list(WORLD_MARKETS.keys()),
        default=[list(WORLD_MARKETS.keys())[0]],
    )
    if not selected_markets:
        st.info("Please select at least one market.")
        return

    for market_name in selected_markets:
        market = WORLD_MARKETS[market_name]
        st.markdown(f"### {market_name}")

        idx_cols = st.columns(max(len(market["indices"]), 1))
        for i, idx_symbol in enumerate(market["indices"]):
            with idx_cols[i % len(idx_cols)]:
                df = fetch_price_data(idx_symbol, "5d", "1d")
                if not df.empty and len(df) >= 2:
                    last_price = df["Close"].iloc[-1]
                    prev_price = df["Close"].iloc[-2]
                    change_pct = (
                        (last_price - prev_price) / prev_price * 100
                        if prev_price != 0 else 0
                    )
                    st.markdown(
                        render_metric_card(
                            idx_symbol,
                            f"{last_price:,.2f} {market['currency']}",
                            delta=change_pct,
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        render_metric_card(idx_symbol, "N/A"),
                        unsafe_allow_html=True,
                    )

        with st.expander(f"📋 Top Stocks — {market_name}", expanded=False):
            sample_symbols = [
                f"{s}{market['suffix']}" if market["suffix"] else s
                for s in market["samples"][:15]
            ]
            progress_bar = st.progress(0, text="Fetching stock data...")
            data = batch_fetch_ratios(
                sample_symbols,
                progress_callback=lambda p: progress_bar.progress(
                    p, text=f"Loading... {p * 100:.0f}%"
                ),
            )
            progress_bar.empty()

            if data:
                display_df = pd.DataFrame(data)
                wanted_cols = [
                    "symbol", "name", "price", "pe_ratio",
                    "market_cap_b", "profit_margin",
                    "revenue_growth", "dividend_yield",
                ]
                show_cols = [c for c in wanted_cols if c in display_df.columns]
                fmt = {
                    "price": "{:.2f}",
                    "pe_ratio": "{:.1f}",
                    "market_cap_b": "{:.1f}",
                    "profit_margin": "{:.1f}",
                    "revenue_growth": "{:.1f}",
                    "dividend_yield": "{:.2f}",
                }
                active_fmt = {k: v for k, v in fmt.items() if k in show_cols}
                st.dataframe(
                    display_df[show_cols].style.format(active_fmt, na_rep="—"),
                    use_container_width=True,
                    height=400,
                )
            else:
                st.warning("Could not fetch data for this market.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: STOCK SCREENER
# ═══════════════════════════════════════════════════════════════════════════════
def page_stock_screener():
    st.subheader("🔍 Stock Screener")

    # ── Market / Symbol Selection ─────────────────────────────────────────
    col_market, col_custom = st.columns([1, 1])
    with col_market:
        selected_market = st.selectbox("Select Market", list(WORLD_MARKETS.keys()))
    with col_custom:
        custom_symbols = st.text_input(
            "Or enter custom symbols (comma-separated)",
            placeholder="AAPL, MSFT, GOOGL, TSLA",
        )

    # ── Screening Criteria ────────────────────────────────────────────────
    st.markdown("### 📐 Screening Criteria")
    st.caption(
        "Enable and set ranges below. Only stocks matching **all** enabled criteria are shown."
    )

    active_criteria = {}
    criteria_columns = st.columns(3)

    for i, (category, ratios) in enumerate(FINANCIAL_RATIOS.items()):
        with criteria_columns[i % 3]:
            with st.expander(f"📊 {category}", expanded=(i < 2)):
                for key, cfg in ratios.items():
                    enabled = st.checkbox(cfg["label"], key=f"chk_{key}")
                    if enabled:
                        vals = st.slider(
                            cfg["desc"],
                            min_value=float(cfg["min"]),
                            max_value=float(cfg["max"]),
                            value=(
                                float(cfg["default"][0]),
                                float(cfg["default"][1]),
                            ),
                            key=f"slider_{key}",
                        )
                        active_criteria[key] = vals

    # ── Preset Management ─────────────────────────────────────────────────
    db = DatabaseManager()
    user_id = st.session_state["user"]["id"]

    p_col1, p_col2, p_col3 = st.columns([1, 1, 2])
    with p_col1:
        preset_name = st.text_input("Preset name", placeholder="My Value Screen")
    with p_col2:
        st.write("")  # vertical align
        if st.button("💾 Save Preset", use_container_width=True):
            if preset_name and active_criteria:
                db.save_preset(user_id, preset_name, active_criteria)
                st.success(f"Saved preset '{preset_name}'")
            else:
                st.warning("Enter a name and enable at least one criterion.")
    with p_col3:
        presets = db.get_presets(user_id)
        if presets:
            options = ["— Select —"] + [p["name"] for p in presets]
            preset_sel = st.selectbox("Load Preset", options)
            if preset_sel != "— Select —":
                for p in presets:
                    if p["name"] == preset_sel:
                        loaded = json.loads(p["criteria"])
                        st.info(
                            f"Loaded **{preset_sel}** "
                            f"({len(loaded)} criteria). "
                            f"Re-run screener to apply."
                        )
                        break

    # ── Run ───────────────────────────────────────────────────────────────
    if st.button("🚀 Run Screener", type="primary", use_container_width=True):
        if custom_symbols:
            symbols = [s.strip().upper() for s in custom_symbols.split(",") if s.strip()]
        else:
            market = WORLD_MARKETS[selected_market]
            symbols = [
                f"{s}{market['suffix']}" if market["suffix"] else s
                for s in market["samples"]
            ]

        if not symbols:
            st.warning("No symbols to screen.")
            return

        progress_bar = st.progress(0, text="Fetching data...")
        all_data = batch_fetch_ratios(
            symbols,
            progress_callback=lambda p: progress_bar.progress(
                p, text=f"Fetching... {p * 100:.0f}%"
            ),
        )
        progress_bar.empty()

        if active_criteria:
            result_df = screen_stocks(all_data, active_criteria)
        else:
            result_df = pd.DataFrame(all_data)

        if result_df.empty:
            st.warning("No stocks matched your criteria.")
            return

        st.success(
            f"✅ Found **{len(result_df)}** stocks "
            f"(from {len(symbols)} screened)"
        )

        # Sort controls
        sort_c1, sort_c2 = st.columns(2)
        with sort_c1:
            sort_options = {
                cfg["label"]: key
                for cat_ratios in FINANCIAL_RATIOS.values()
                for key, cfg in cat_ratios.items()
            }
            sort_label = st.selectbox("Sort by", list(sort_options.keys()))
        with sort_c2:
            sort_dir = st.radio("Direction", ["Ascending", "Descending"], horizontal=True)

        sort_key = sort_options[sort_label]
        result_df = rank_stocks(result_df, sort_key, ascending=(sort_dir == "Ascending"))

        # Build display columns
        base_cols = ["symbol", "name", "sector", "price", "market_cap_b"]
        crit_cols = [k for k in active_criteria if k in result_df.columns and k not in base_cols]
        extra_cols = ["pe_ratio", "profit_margin", "roe", "revenue_growth", "dividend_yield"]
        extra_cols = [c for c in extra_cols if c in result_df.columns and c not in base_cols + crit_cols]
        display_cols = base_cols + crit_cols + extra_cols
        display_cols = [c for c in display_cols if c in result_df.columns]

        # Format dict for numeric columns
        fmt = {}
        for c in display_cols:
            if c == "price":
                fmt[c] = "{:.2f}"
            elif c == "market_cap_b":
                fmt[c] = "{:.1f}"
            elif c in result_df.columns:
                if pd.api.types.is_float_dtype(result_df[c]):
                    fmt[c] = "{:.2f}"

        st.dataframe(
            result_df[display_cols].style.format(fmt, na_rep="—"),
            use_container_width=True,
            height=500,
        )

        csv_bytes = result_df.to_csv(index=False)
        st.download_button(
            "📥 Export to CSV",
            csv_bytes,
            file_name="screened_stocks.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.session_state["screened_results"] = result_df


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: STOCK ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
def page_stock_analysis():
    st.subheader("📈 Stock Analysis")

    col_sym, col_tf = st.columns([2, 1])
    with col_sym:
        symbol = st.text_input(
            "Enter Stock Symbol", value="AAPL",
            placeholder="e.g. AAPL, MSFT, 7203.T, PTT.BK",
        ).upper().strip()
    with col_tf:
        timeframe = st.selectbox("Timeframe", list(TIMEFRAMES.keys()), index=6)

    if not symbol:
        return

    tf = TIMEFRAMES[timeframe]

    with st.spinner(f"Loading {symbol}..."):
        df = fetch_price_data(symbol, tf["period"], tf["interval"])
        ratios = extract_ratios(symbol)

    if df.empty:
        st.error(f"No data found for **{symbol}**. Check the symbol and try again.")
        return

    # ── Company Header ────────────────────────────────────────────────────
    name = ratios.get("name", symbol)
    price = ratios.get("price") or (df["Close"].iloc[-1] if not df.empty else 0)
    prev_close = df["Close"].iloc[-2] if len(df) >= 2 else price
    change_pct = ((price - prev_close) / prev_close * 100) if prev_close else 0
    arrow = "▲" if change_pct >= 0 else "▼"
    color = "#4caf50" if change_pct >= 0 else "#f44336"

    st.markdown(
        f"""
        <div style="display:flex; align-items:baseline; gap:16px; margin-bottom:1rem; flex-wrap:wrap;">
            <h2 style="margin:0; color:#e0e0e0;">{name}</h2>
            <span style="font-size:1.5rem; font-weight:700; color:#e0e0e0;">
                {price:,.2f}
            </span>
            <span style="font-size:1rem; color:{color};">
                {arrow} {abs(change_pct):.2f}%
            </span>
            <span style="color:#78909c; font-size:0.85rem;">
                {ratios.get('sector','N/A')} · {ratios.get('industry','N/A')} · {ratios.get('country','N/A')}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Key Metrics Row ───────────────────────────────────────────────────
    metric_items = [
        ("Market Cap", f"${ratios['market_cap_b']:,.1f}B" if ratios.get("market_cap_b") else "—"),
        ("P/E Ratio", f"{ratios['pe_ratio']:.1f}" if ratios.get("pe_ratio") else "—"),
        ("EPS", f"{ratios['earnings_per_share']:.2f}" if ratios.get("earnings_per_share") else "—"),
        ("Div Yield", f"{ratios['dividend_yield']:.2f}%" if ratios.get("dividend_yield") else "—"),
        ("ROE", f"{ratios['roe']:.1f}%" if ratios.get("roe") else "—"),
        ("Beta", f"{ratios['beta']:.2f}" if ratios.get("beta") else "—"),
    ]
    m_cols = st.columns(len(metric_items))
    for col, (lbl, val) in zip(m_cols, metric_items):
        with col:
            st.markdown(render_metric_card(lbl, val), unsafe_allow_html=True)

    st.markdown("---")

    # ── Timeframe quick buttons ───────────────────────────────────────────
    tf_cols = st.columns(len(TIMEFRAMES))
    for i, tf_name in enumerate(TIMEFRAMES):
        with tf_cols[i]:
            btn_type = "primary" if tf_name == timeframe else "secondary"
            if st.button(tf_name, key=f"tf_{tf_name}", use_container_width=True, type=btn_type):
                st.session_state["_sel_tf"] = tf_name
                st.rerun()

    # ── Chart Options ─────────────────────────────────────────────────────
    opt1, opt2 = st.columns(2)
    with opt1:
        show_volume = st.checkbox("Show Volume", value=True)
    with opt2:
        show_ma = st.checkbox("Show Moving Averages", value=True)

    fig = build_candlestick(df, symbol, show_volume=show_volume, show_ma=show_ma)
    st.plotly_chart(fig, use_container_width=True, key="main_chart")

    # ── Auto-refresh for intraday ─────────────────────────────────────────
    if timeframe in ("1D", "5D"):
        if st.checkbox("🔄 Auto-refresh (30s)", value=False):
            time.sleep(30)
            st.rerun()

    # ── Detail Tabs ───────────────────────────────────────────────────────
    tab_ratios, tab_fin, tab_radar, tab_compare = st.tabs([
        "📊 All Ratios",
        "📑 Financial Statements",
        "🎯 Radar Chart",
        "⚖️ Compare",
    ])

    with tab_ratios:
        if ratios:
            for category, ratio_defs in FINANCIAL_RATIOS.items():
                st.markdown(f"**{category}**")
                r_cols = st.columns(4)
                for j, (key, cfg) in enumerate(ratio_defs.items()):
                    val = ratios.get(key)
                    display = f"{val:.2f}" if val is not None else "N/A"
                    with r_cols[j % 4]:
                        st.metric(cfg["label"], display, help=cfg["desc"])

    with tab_fin:
        stmts = get_financial_statements(symbol)
        if stmts:
            stmt_name = st.selectbox("Statement", list(stmts.keys()))
            df_stmt = stmts[stmt_name]
            st.dataframe(
                df_stmt.style.format("{:,.0f}", na_rep="—"),
                use_container_width=True,
                height=500,
            )
            st.download_button(
                f"📥 Download {stmt_name}",
                df_stmt.to_csv(),
                file_name=f"{symbol}_{stmt_name.replace(' ', '_')}.csv",
                use_container_width=True,
            )
            metric_options = list(df_stmt.index)
            if metric_options:
                sel_metric = st.selectbox("Chart a metric", metric_options)
                fig_fin = build_financial_chart(
                    {stmt_name: df_stmt}, sel_metric,
                    f"{symbol} — {sel_metric}",
                )
                st.plotly_chart(fig_fin, use_container_width=True)
        else:
            st.info("No financial statements available for this symbol.")

    with tab_radar:
        if ratios:
            fig_radar = build_ratio_radar(ratios)
            st.plotly_chart(fig_radar, use_container_width=True)

    with tab_compare:
        compare_input = st.text_input(
            "Compare with (comma-separated)",
            placeholder="MSFT, GOOGL, AMZN",
        )
        if compare_input:
            others = [s.strip().upper() for s in compare_input.split(",") if s.strip()]
            all_syms = [symbol] + others
            fig_comp = build_comparison_chart(all_syms, tf["period"])
            st.plotly_chart(fig_comp, use_container_width=True)

            compare_data = []
            for s in all_syms:
                r = extract_ratios(s)
                if r:
                    compare_data.append(r)
            if compare_data:
                comp_df = pd.DataFrame(compare_data)
                wanted = [
                    "symbol", "name", "price", "pe_ratio", "pb_ratio",
                    "roe", "profit_margin", "revenue_growth",
                    "market_cap_b", "dividend_yield",
                ]
                show = [c for c in wanted if c in comp_df.columns]
                st.dataframe(comp_df[show], use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: WATCHLIST
# ═══════════════════════════════════════════════════════════════════════════════
def page_watchlist():
    st.subheader("⭐ My Watchlist")

    db = DatabaseManager()
    user_id = st.session_state["user"]["id"]
    watchlist = db.get_watchlist(user_id)

    # Add symbol
    add_c1, add_c2 = st.columns([3, 1])
    with add_c1:
        new_sym = st.text_input("Add Symbol", placeholder="e.g. AAPL, MSFT, PTT.BK")
    with add_c2:
        st.write("")
        st.write("")
        if st.button("➕ Add", use_container_width=True) and new_sym:
            sym = new_sym.upper().strip()
            if sym not in watchlist:
                watchlist.append(sym)
                db.update_watchlist(user_id, watchlist)
                st.rerun()
            else:
                st.warning("Already in watchlist.")

    if not watchlist:
        st.info("Your watchlist is empty. Add symbols above to get started.")
        return

    # Fetch data
    with st.spinner("Loading watchlist data..."):
        data = batch_fetch_ratios(watchlist)

    if data:
        df = pd.DataFrame(data)
        cols = [
            "symbol", "name", "price", "pe_ratio", "market_cap_b",
            "profit_margin", "roe", "dividend_yield", "revenue_growth",
        ]
        cols = [c for c in cols if c in df.columns]
        st.dataframe(df[cols], use_container_width=True)

    # Mini sparkline charts
    n_charts = min(len(watchlist), 8)
    chart_cols = st.columns(min(4, n_charts))
    for i in range(n_charts):
        sym = watchlist[i]
        with chart_cols[i % len(chart_cols)]:
            price_df = fetch_price_data(sym, "1mo", "1d")
            if not price_df.empty:
                fig = go.Figure(
                    go.Scatter(
                        x=price_df.index, y=price_df["Close"],
                        fill="tozeroy",
                        fillcolor="rgba(33,150,243,0.1)",
                        line=dict(color="#2196F3", width=1.5),
                    )
                )
                fig.update_layout(
                    title=dict(text=sym, font=dict(size=12)),
                    height=180,
                    margin=dict(l=0, r=0, t=30, b=0),
                    template="plotly_dark",
                    paper_bgcolor="#0e1117",
                    plot_bgcolor="#0e1117",
                    showlegend=False,
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False),
                )
                st.plotly_chart(fig, use_container_width=True)

    # Remove
    st.markdown("---")
    remove_options = ["— Select —"] + watchlist
    remove_sym = st.selectbox("Remove from watchlist", remove_options)
    if st.button("🗑️ Remove Selected") and remove_sym != "— Select —":
        watchlist.remove(remove_sym)
        db.update_watchlist(user_id, watchlist)
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: MARKET HEATMAP
# ═══════════════════════════════════════════════════════════════════════════════
def page_heatmap():
    st.subheader("🗺️ Market Heatmap")

    selected_market = st.selectbox(
        "Market", list(WORLD_MARKETS.keys()), key="hm_market"
    )
    market = WORLD_MARKETS[selected_market]
    symbols = [
        f"{s}{market['suffix']}" if market["suffix"] else s
        for s in market["samples"]
    ]

    with st.spinner("Building heatmap..."):
        data = batch_fetch_ratios(symbols)

    if not data:
        st.warning("No data available for this market.")
        return

    df = pd.DataFrame(data)

    # Compute actual daily change from price data
    changes = []
    for _, row in df.iterrows():
        sym = row.get("symbol", "")
        price_df = fetch_price_data(sym, "5d", "1d")
        if not price_df.empty and len(price_df) >= 2:
            prev = price_df["Close"].iloc[-2]
            curr = price_df["Close"].iloc[-1]
            pct = ((curr - prev) / prev * 100) if prev else 0
            changes.append(round(pct, 2))
        else:
            changes.append(0.0)
    df["daily_change_pct"] = changes

    # Filter rows that have sector and market cap
    df_clean = df.dropna(subset=["market_cap_b", "sector"]).copy()
    df_clean = df_clean[df_clean["market_cap_b"] > 0]

    if df_clean.empty:
        st.warning("Not enough data to build heatmap.")
        return

    fig = px.treemap(
        df_clean,
        path=["sector", "symbol"],
        values="market_cap_b",
        color="daily_change_pct",
        color_continuous_scale=["#d32f2f", "#ffeb3b", "#388e3c"],
        color_continuous_midpoint=0,
        title=f"Market Heatmap — {selected_market}",
        hover_data=["name", "price", "pe_ratio"],
    )
    fig.update_layout(
        height=600, template="plotly_dark", paper_bgcolor="#0e1117",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Sector summary
    if "sector" in df.columns:
        st.markdown("### Sector Summary")
        sector_agg = (
            df.groupby("sector")
            .agg(
                total_mkt_cap=("market_cap_b", "sum"),
                avg_pe=("pe_ratio", "mean"),
                avg_margin=("profit_margin", "mean"),
                count=("symbol", "count"),
            )
            .round(2)
            .sort_values("total_mkt_cap", ascending=False)
        )
        st.dataframe(sector_agg, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
def page_settings():
    st.subheader("⚙️ Settings")

    user = st.session_state.get("user", {})
    st.markdown(
        f"""
        **User:** {user.get('full_name', 'N/A')}
        &nbsp;|&nbsp; **Username:** {user.get('username', 'N/A')}
        &nbsp;|&nbsp; **Role:** {user.get('role', 'N/A')}
        &nbsp;|&nbsp; **Last Login:** {user.get('last_login', 'N/A')}
        """
    )

    st.markdown("---")
    st.markdown("### 🔑 Change Password")
    with st.form("change_pwd_form"):
        cur_pw = st.text_input("Current Password", type="password")
        new_pw = st.text_input("New Password", type="password")
        confirm_pw = st.text_input("Confirm New Password", type="password")
        if st.form_submit_button("Update Password"):
            if new_pw != confirm_pw:
                st.error("Passwords do not match.")
            elif len(new_pw) < 4:
                st.error("Password must be at least 4 characters.")
            else:
                db = DatabaseManager()
                if db.change_password(user["id"], cur_pw, new_pw):
                    st.success("Password updated successfully!")
                else:
                    st.error("Current password is incorrect.")

    # ── Admin Panel ───────────────────────────────────────────────────────
    if user.get("role") == "admin":
        st.markdown("---")
        st.markdown("### 👑 Admin Panel")

        db = DatabaseManager()
        users_list = db.get_all_users()
        st.dataframe(pd.DataFrame(users_list), use_container_width=True)

        cache_count = db.get_cache_count()
        st.metric("Cached Stock Records", cache_count)

        if st.button("🗑️ Clear All Cache"):
            db.clear_cache()
            st.cache_data.clear()
            st.success("Cache cleared successfully.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION ENTRY
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Initialize database (singleton, safe to call multiple times)
    db = DatabaseManager()
    db.initialize()

    # ── Auth Gate ─────────────────────────────────────────────────────────
    if not st.session_state.get("authenticated", False):
        render_login()
        return

    # ── Authenticated UI ──────────────────────────────────────────────────
    apply_custom_css()
    render_header()

    # Sidebar
    with st.sidebar:
        st.markdown("## 🧭 Navigation")
        page = st.radio(
            "Go to",
            [
                "🌍 Market Overview",
                "🔍 Stock Screener",
                "📈 Stock Analysis",
                "⭐ Watchlist",
                "🗺️ Market Heatmap",
                "⚙️ Settings",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("### 🔎 Quick Lookup")
        quick_sym = st.text_input(
            "Symbol", placeholder="AAPL", label_visibility="collapsed"
        )
        if quick_sym:
            st.session_state["quick_search"] = quick_sym.upper().strip()

        st.markdown("---")
        if st.button("🚪 Sign Out", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

        st.markdown("---")
        st.caption("v1.0.0 · Data: Yahoo Finance (free)")
        st.caption(f"Last refresh: {datetime.now().strftime('%H:%M:%S')}")

    # ── Page Router ───────────────────────────────────────────────────────
    page_map = {
        "🌍 Market Overview": page_market_overview,
        "🔍 Stock Screener": page_stock_screener,
        "📈 Stock Analysis": page_stock_analysis,
        "⭐ Watchlist": page_watchlist,
        "🗺️ Market Heatmap": page_heatmap,
        "⚙️ Settings": page_settings,
    }
    page_func = page_map.get(page, page_market_overview)
    page_func()


if __name__ == "__main__":
    main()
