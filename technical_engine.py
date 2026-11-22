"""
technical_engine.py
===================

QuantPulse — Quantitative Engine.

Tanggung jawab modul:
    1. Market Data Loader  : OHLCV multi-aset (yfinance untuk IDX/Forex, ccxt untuk Crypto
                             dengan fallback Binance -> Bybit -> OKX -> yfinance). TF 4h
                             untuk yfinance dibentuk dari resample 1h.
    2. Indicator Engine    : EMA 200, SMA 20/50, RSI 14, MACD 12-26-9, ATR 14, ATR %,
                             Volume SMA 20 (pandas-ta, dengan fallback pandas murni).
    3. 4-Step Technical SOP (bobot 50 poin):
           Trend Filter EMA 200 ........ 15
           Value Area / Location ....... 10
           Momentum (RSI / Div / MACD) . 10
           Smart Money Volume Trigger .. 15  (mandatory trigger)
    4. Macro/Flow Modifier (bobot 50 poin) dari `SentimentContext`
       (macro_sentiment_fetcher.py) dengan redistribusi bobot dinamis untuk komponen
       berstatus NOT_APPLICABLE.
    5. Total Probability Score 0–100% dievaluasi untuk LONG dan SHORT; arah dengan skor
       tertinggi menjadi sinyal eksekusi.

Kontrak publik utama:
    engine = QuantEngine()
    result = engine.analyze("ANTM.JK", "1d")        # -> AnalysisResult (tidak pernah raise)
    rows   = engine.screen(PRESET_UNIVERSE["IDX"], "4h")
    table  = results_to_dataframe(rows)              # siap untuk st.dataframe
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    import pandas_ta as ta
except Exception:  # pragma: no cover - pandas-ta opsional, fallback pandas murni
    ta = None  # type: ignore[assignment]

try:
    import ccxt
except ImportError:  # pragma: no cover
    ccxt = None  # type: ignore[assignment]

try:
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore[assignment]

from macro_sentiment_fetcher import (
    AssetClass,
    DataStatus,
    MetricResult,
    SentimentContext,
    TickerInfo,
    get_sentiment_context,
    normalize_ticker,
    ttl_cache,
)

logger = logging.getLogger("quantpulse.engine")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())


# =============================================================================
# KONSTANTA & KONFIGURASI
# =============================================================================

# Naikkan setiap kali struktur AnalysisResult / logika scoring berubah -> hasil cache lama dibuang otomatis
ENGINE_VERSION = "2026.11.13-lean"
VALID_SETUP_VERDICTS = ("EDGE ROBUST", "EDGE TERVALIDASI")

TIMEFRAMES: Tuple[str, ...] = ("15m", "1h", "4h", "1d")
INTRADAY_TIMEFRAMES = {"15m", "1h"}
HIGHER_TIMEFRAMES = {"4h", "1d"}

TECH_MAX_POINTS = 50.0
MACRO_MAX_POINTS = 50.0

TECH_WEIGHTS: Dict[str, float] = {
    "trend": 15.0,
    "value_area": 10.0,
    "momentum": 10.0,
    "volume": 15.0,
}


# yfinance: (interval, period, resample_rule)
YF_TIMEFRAME_MAP: Dict[str, Tuple[str, str, Optional[str]]] = {
    "15m": ("15m", "60d", None),
    "1h": ("1h", "1y", None),
    "4h": ("1h", "1y", "4h"),     # yfinance tidak punya interval 4h -> resample dari 1h
    "1d": ("1d", "2y", None),
}
OHLCV_TTL: Dict[str, int] = {"15m": 120, "1h": 300, "4h": 600, "1d": 900}
CCXT_EXCHANGES: Tuple[str, ...] = ("binance", "bybit", "okx", "gate")   # gate: cadangan bila 3 lainnya diblokir
CCXT_LIMIT = 600

MIN_BARS = 60  # minimum absolut agar indikator dasar bermakna

# Durasi bar per timeframe (untuk membuang bar yang belum close -> anti repaint)
TF_DURATION: Dict[str, pd.Timedelta] = {
    "15m": pd.Timedelta(minutes=15), "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1),
}
# Bar harian bursa non-24 jam dianggap close lebih awal (offset dari open bar dalam UTC).
# IDX: index harian yfinance = 00:00 WIB (17:00 UTC hari sebelumnya); bursa tutup 16:15 WIB.
DAILY_CLOSE_OFFSET: Dict[AssetClass, pd.Timedelta] = {AssetClass.IDX: pd.Timedelta(hours=16, minutes=15)}

# Konfirmasi multi-timeframe: timeframe aktif -> timeframe lebih tinggi
HTF_MAP: Dict[str, Optional[str]] = {"15m": "1h", "1h": "4h", "4h": "1d", "1d": None}

# Preset aset untuk Mode Screener Otomatis
PRESET_UNIVERSE: Dict[str, List[str]] = {
    "IDX": [
        "BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "TLKM.JK", "ASII.JK", "AMMN.JK",
        "BREN.JK", "ICBP.JK", "UNVR.JK", "ADRO.JK", "PTBA.JK", "ITMG.JK", "ANTM.JK",
        "MDKA.JK", "INCO.JK", "PGAS.JK", "MEDC.JK", "GOTO.JK", "CPIN.JK",
    ],
    "CRYPTO": [
        "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT",
        "ADA/USDT", "AVAX/USDT", "LINK/USDT", "DOT/USDT", "LTC/USDT", "SUI/USDT",
    ],
    "FOREX": [
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "USDCHF=X",
        "NZDUSD=X", "EURJPY=X", "GBPJPY=X", "XAUUSD",
    ],
}


@dataclass(frozen=True)
class EngineConfig:
    """Parameter engine yang dapat di-tuning tanpa mengubah logika."""

    # Indikator
    ema_trend: int = 200
    sma_fast: int = 20
    sma_slow: int = 50
    rsi_length: int = 14
    atr_length: int = 14
    vol_sma_length: int = 20
    atr_avg_length: int = 100

    # Momentum
    rsi_oversold: float = 35.0
    rsi_overbought: float = 65.0
    divergence_lookback: int = 30
    macd_cross_lookback: int = 3

    # Value area (dalam satuan ATR)
    value_full_atr: float = 0.5     # <= 0.5 ATR dari level = skor penuh
    value_zero_atr: float = 3.0     # >= 3 ATR = skor nol
    overextension_atr: float = 3.5  # > 3.5 ATR dari SMA20 = overextended

    # Support/Resistance
    pivot_window: int = 3
    sr_lookback: int = 150

    # Volume
    volume_spike_ratio: float = 1.0      # Volume > SMA20

    # Sinyal
    strong_threshold: float = 80.0
    signal_threshold: float = 65.0
    enforce_volume_trigger: bool = True
    use_closed_bars: bool = True          # buang bar yang belum close (anti repaint)
    mtf_confirmation: bool = True         # penalti trend jika berlawanan dengan timeframe lebih tinggi
    mtf_opposite_penalty: float = 0.5     # skor trend dikali faktor ini bila HTF berlawanan
    redistribute_fallback: bool = False  # True: komponen FALLBACK juga dikeluarkan dari bobot

    # Trade plan (multiplier ATR untuk stop)
    stop_atr_day: float = 1.2              # dipakai backtest_engine (riset intraday lama)
    stop_atr_swing: float = 2.0            # dipakai backtest Skor Setup/Setup Lab (riset lama)
    plan_stop_atr_swing: float = 1.5       # Trade Plan swing IDX: Timing Lab Tes 3 (22 Okt 2026) — menjaga 73% keunggulan Q5
    plan_stop_atr_crypto: float = 3.0      # Trade Plan swing Crypto: Tes 3 → cadangan 3×ATR (keunggulan per putaran belum terbukti)

    def plan_stop_for(self, asset_class: str) -> float:
        return self.plan_stop_atr_crypto if asset_class == "CRYPTO" else self.plan_stop_atr_swing
    swing_hold_days: int = 20              # swing: jual di hari bursa ke-20 (horizon uji Skor Kekuatan)


DEFAULT_CONFIG = EngineConfig()


class Direction(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class DataUnavailableError(RuntimeError):
    """Data OHLCV tidak dapat diperoleh dari seluruh sumber."""


# =============================================================================
# MODEL HASIL
# =============================================================================

@dataclass
class StepScore:
    """Skor satu langkah SOP teknikal."""

    key: str
    label: str
    weight: float
    score: float                 # 0..1
    passed: Optional[bool]
    value_text: str
    detail: str

    @property
    def points(self) -> float:
        return round(self.weight * self.score, 2)


@dataclass
class MacroComponentScore:
    key: str
    label: str
    nominal_weight: float
    effective_weight: float      # setelah redistribusi
    support: float               # 0..1 dukungan terhadap arah
    status: str
    signal: str
    source: str
    included: bool
    detail: str = ""

    @property
    def points(self) -> float:
        return round(self.effective_weight * self.support, 2) if self.included else 0.0


@dataclass
class MacroBreakdown:
    points: float
    components: List[MacroComponentScore]
    excluded: List[str]
    data_quality: float          # 0..1 porsi bobot berbasis data LIVE/PROXY
    note: str = ""


@dataclass
class DirectionalScore:
    direction: Direction
    technical_points: float
    macro_points: float
    steps: List[StepScore]
    macro: MacroBreakdown

    @property
    def total(self) -> float:
        return round(min(100.0, max(0.0, self.technical_points + self.macro_points)), 2)


@dataclass
class TradePlan:
    direction: str
    entry: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    risk_per_unit: float
    risk_pct: float
    nearest_support: Optional[float]
    nearest_resistance: Optional[float]


@dataclass
class ChecklistItem:
    group: str                   # "TECHNICAL" / "FLOW"
    label: str
    passed: Optional[bool]       # True ✔, False ✘, None = netral / N/A
    value: str
    detail: str
    points: float
    max_points: float
    status: str = "LIVE"


@dataclass
class AnalysisResult:
    ticker: str
    display: str
    asset_class: str
    timeframe: str
    ok: bool
    error: Optional[str] = None
    direction: Optional[str] = None
    probability: float = 0.0
    technical_score: float = 0.0
    macro_score: float = 0.0
    signal: str = "N/A"
    volume_trigger: bool = False
    long_score: Optional[DirectionalScore] = None
    short_score: Optional[DirectionalScore] = None
    checklist: List[ChecklistItem] = field(default_factory=list)
    trade_plan: Optional[TradePlan] = None
    snapshot: Dict[str, Any] = field(default_factory=dict)
    levels: Dict[str, Any] = field(default_factory=dict)
    data_quality: float = 0.0
    data_source: str = ""
    warnings: List[str] = field(default_factory=list)
    indicators: Optional[pd.DataFrame] = field(default=None, repr=False)

    @property
    def chosen(self) -> Optional[DirectionalScore]:
        if self.direction == Direction.LONG.value:
            return self.long_score
        if self.direction == Direction.SHORT.value:
            return self.short_score
        return None

    def to_row(self) -> Dict[str, Any]:
        """Satu baris tabel screener."""
        return {
            "Ticker": self.display,
            "Asset Class": self.asset_class,
            "Signal": self.signal,
            "Direction": self.direction or "—",
            "Probability %": round(self.probability, 1),
            "Technical /50": round(self.technical_score, 1),
            "Macro /50": round(self.macro_score, 1),
            "Price": self.snapshot.get("close"),
            "RSI 14": self.snapshot.get("rsi"),
            "Vol Ratio": self.snapshot.get("vol_ratio"),
            "ATR %": self.snapshot.get("atr_pct"),
            "Vol Trigger": "✔" if self.volume_trigger else "✘",
            "Data Quality %": round(self.data_quality * 100, 0),
            "Error": self.error or "",
            "_raw_ticker": self.ticker,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialisasi (tanpa DataFrame indikator) untuk logging / export JSON."""
        return asdict(replace(self, indicators=None))


# =============================================================================
# MARKET DATA LOADER
# =============================================================================

def _standardize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Normalisasi kolom -> Open/High/Low/Close/Volume, index DatetimeIndex naive (UTC)."""
    if df is None or df.empty:
        raise DataUnavailableError("data kosong")
    cols = {c: str(c).strip().title() for c in df.columns}
    df = df.rename(columns=cols)
    missing = [c for c in ("Open", "High", "Low", "Close") if c not in df.columns]
    if missing:
        raise DataUnavailableError(f"kolom hilang: {missing}")
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce")
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    if df.empty:
        raise DataUnavailableError("seluruh baris NaN")
    return df


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = df.resample(rule, label="left", closed="left").agg(agg)
    return out.dropna(subset=["Open", "High", "Low", "Close"])


@ttl_cache(300)
def _yf_download(symbol: str, interval: str, period: str, adjust: bool = False) -> pd.DataFrame:
    """
    Download mentah yfinance, di-cache per (symbol, interval, period, adjust) — TF 1h & 4h berbagi data.
    adjust=False: harga asli (chart live). adjust=True: disesuaikan dividen & split (WAJIB untuk riset/backtest,
    agar penurunan harga saat ex-dividen tidak terbaca sebagai kerugian).
    """
    if yf is None:
        raise DataUnavailableError("yfinance tidak terpasang")
    try:
        raw = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=adjust)
    except Exception as exc:
        raise DataUnavailableError(f"yfinance {symbol}: {exc}") from exc
    return _standardize_ohlcv(raw)


def _load_yfinance(symbol: str, timeframe: str) -> pd.DataFrame:
    interval, period, rule = YF_TIMEFRAME_MAP[timeframe]
    df = _yf_download(symbol, interval, period).copy()
    if rule:
        df = _resample(df, rule)
    return df


_CCXT_CLIENTS: Dict[str, Any] = {}


_CCXT_DEAD: Dict[str, float] = {}     # bursa yang gagal dihubungi (jaringan) → dilewati 30 menit
CCXT_DEAD_TTL = 1800


def ccxt_alive(name: str) -> bool:
    t = _CCXT_DEAD.get(name)
    return t is None or time.time() - t > CCXT_DEAD_TTL


def ccxt_note_error(name: str, exc: Exception) -> None:
    """Tandai bursa 'mati' bila gagal koneksi (mis. diblokir ISP) — bukan karena rate limit."""
    try:
        if isinstance(exc, ccxt.NetworkError) and not isinstance(exc, (ccxt.DDoSProtection, ccxt.RateLimitExceeded)):
            _CCXT_DEAD[name] = time.time()
            _CCXT_CLIENTS.pop(name, None)
    except Exception:
        pass


def _ccxt_client(name: str) -> Any:
    if ccxt is None:
        raise DataUnavailableError("ccxt tidak terpasang")
    client = _CCXT_CLIENTS.get(name)
    if client is None:
        client = getattr(ccxt, name)({"enableRateLimit": True, "timeout": 10_000})
        _CCXT_CLIENTS[name] = client
    return client


def _crypto_ccxt_symbol(info: TickerInfo) -> str:
    base = (info.base or "BTC").upper()
    quote = (info.quote or "USDT").upper()
    if quote in ("USD", "BUSD", "TUSD", "DAI"):
        quote = "USDT"
    return f"{base}/{quote}"


def _load_ccxt(info: TickerInfo, timeframe: str) -> Tuple[pd.DataFrame, str]:
    symbol = _crypto_ccxt_symbol(info)
    errors: List[str] = []
    for name in CCXT_EXCHANGES:
        if not ccxt_alive(name):
            errors.append(f"{name}: dilewati (tidak bisa dihubungi)")
            continue
        try:
            client = _ccxt_client(name)
            rows = client.fetch_ohlcv(symbol, timeframe=timeframe, limit=CCXT_LIMIT)
            if not rows:
                raise DataUnavailableError("respons kosong")
            df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
            return _standardize_ohlcv(df), f"ccxt:{name}"
        except Exception as exc:  # ccxt.BaseError, network, geo-block (451), dsb.
            ccxt_note_error(name, exc)
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:120]}")
    raise DataUnavailableError(" | ".join(errors))


@ttl_cache(120)
def _load_ohlcv_cached(raw_ticker: str, timeframe: str) -> Tuple[pd.DataFrame, str]:
    info = normalize_ticker(raw_ticker)
    errors: List[str] = []

    if info.asset_class == AssetClass.CRYPTO:
        try:
            return _load_ccxt(info, timeframe)
        except DataUnavailableError as exc:
            errors.append(f"ccxt -> {exc}")

    if info.yf_symbol:
        try:
            return _load_yfinance(info.yf_symbol, timeframe), f"yfinance:{info.yf_symbol}"
        except DataUnavailableError as exc:
            errors.append(str(exc))

    raise DataUnavailableError(" || ".join(errors) or f"tidak ada sumber data untuk {raw_ticker}")


def load_ohlcv(ticker: str, timeframe: str) -> Tuple[pd.DataFrame, str]:
    """
    Ambil OHLCV untuk ticker & timeframe. Mengembalikan (DataFrame, sumber).
    Melempar DataUnavailableError jika seluruh sumber gagal.
    """
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Timeframe tidak didukung: {timeframe}. Pilih salah satu {TIMEFRAMES}")
    df, src = _load_ohlcv_cached(ticker.strip().upper(), timeframe)
    return df.copy(), src


def load_ohlcv_live(ticker: str, timeframe: str) -> Tuple[pd.DataFrame, str]:
    """OHLCV TANPA cache, termasuk candle yang belum tutup — hanya untuk tampilan chart live.

    Analisis & skor tetap memakai `load_ohlcv` (candle tertutup). Saham IDX dari Yahoo umumnya tertunda ±10–15 menit.
    """
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Timeframe tidak didukung: {timeframe}")
    info = normalize_ticker(ticker.strip().upper())
    errors: List[str] = []
    if info.asset_class == AssetClass.CRYPTO:
        try:
            return _load_ccxt(info, timeframe)
        except DataUnavailableError as exc:
            errors.append(f"ccxt -> {exc}")
    if info.yf_symbol:
        try:
            interval, period, rule = YF_TIMEFRAME_MAP[timeframe]
            df = _yf_download.__wrapped__(info.yf_symbol, interval, period).copy()  # type: ignore[attr-defined]
            if rule:
                df = _resample(df, rule)
            return df, f"yfinance:{info.yf_symbol}"
        except DataUnavailableError as exc:
            errors.append(str(exc))
    raise DataUnavailableError(" || ".join(errors) or f"tidak ada sumber data untuk {ticker}")


def drop_incomplete_bar(df: pd.DataFrame, timeframe: str, asset_class: AssetClass = AssetClass.UNKNOWN,
                       now: Optional[pd.Timestamp] = None) -> Tuple[pd.DataFrame, bool]:
    """
    Buang bar terakhir bila belum close (index = waktu open bar, UTC naive).
    Returns: (df, dropped)
    """
    if df is None or df.empty or timeframe not in TF_DURATION:
        return df, False
    now = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    duration = TF_DURATION[timeframe]
    if timeframe == "1d":
        duration = DAILY_CLOSE_OFFSET.get(asset_class, duration)
    if df.index[-1] + duration > now:
        return df.iloc[:-1], True
    return df, False


def higher_tf_trend(df: Optional[pd.DataFrame], timeframe: Optional[str]) -> Optional[Dict[str, Any]]:
    """Trend timeframe lebih tinggi: Close vs EMA200 (atau EMA50 bila data < 200 bar)."""
    if df is None or timeframe is None or len(df) < 50:
        return None
    close = df["Close"].astype(float)
    length = 200 if len(close) >= 200 else 50
    ema = _ema_pd(close, length)
    last_c, last_e = float(close.iloc[-1]), float(ema.iloc[-1])
    if not (np.isfinite(last_c) and np.isfinite(last_e) and last_e):
        return None
    dist = (last_c / last_e - 1) * 100
    return {"timeframe": timeframe, "trend": "UP" if last_c > last_e else "DOWN",
            "ema_length": length, "distance_pct": round(dist, 2)}


def daily_volatility(df: Optional[pd.DataFrame], cfg: "EngineConfig") -> Optional[Tuple[float, float]]:
    """(ATR% harian terakhir, rata-rata historis ATR% harian)."""
    if df is None or len(df) < 30:
        return None
    atr = _atr_pd(df["High"], df["Low"], df["Close"], cfg.atr_length)
    atr_pct = atr / df["Close"] * 100
    avg = atr_pct.rolling(cfg.atr_avg_length, min_periods=20).mean()
    cur, mean = _f(atr_pct.iloc[-1]), _f(avg.iloc[-1])
    if not (np.isfinite(cur) and np.isfinite(mean)):
        return None
    return round(cur, 3), round(mean, 3)


# =============================================================================
# INDICATOR ENGINE
# =============================================================================

def _ta_call(name: str, fallback: Callable[[], Any], *args: Any, **kwargs: Any) -> Any:
    """Panggil pandas-ta; gunakan fallback pandas murni bila None/NaN/exception."""
    if ta is not None:
        try:
            out = getattr(ta, name)(*args, **kwargs)
            if out is not None and len(out) and not pd.DataFrame(out).isna().all().all():
                return out
        except Exception as exc:
            logger.debug("pandas-ta %s gagal (%s), memakai fallback.", name, exc)
    return fallback()


def _ema_pd(s: pd.Series, n: int) -> pd.Series:
    """EMA dengan seed SMA (konsisten dengan pandas-ta); data < n bar -> aproksimasi."""
    if len(s) < n:
        return s.ewm(span=n, adjust=False, min_periods=min(n, 50)).mean()
    x = s.astype(float).copy()
    x.iloc[: n - 1] = np.nan
    x.iloc[n - 1] = s.iloc[:n].mean()
    return x.ewm(span=n, adjust=False).mean()


def _sma_pd(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=max(2, n // 2)).mean()


def _rsi_pd(s: pd.Series, n: int) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.where(loss != 0, 100.0)


def _atr_pd(h: pd.Series, l: pd.Series, c: pd.Series, n: int) -> pd.Series:
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _macd_pd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    macd = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    sig = macd.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"MACD": macd, "MACDh": macd - sig, "MACDs": sig})


def _adx_pd(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    """ADX (Wilder) — fallback pandas murni."""
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = _atr_pd(h, l, c, n)
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def compute_indicators(df: pd.DataFrame, cfg: EngineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    """
    Tambahkan kolom indikator ke salinan OHLCV:
        EMA_200, SMA_20, SMA_50, RSI_14, MACD, MACD_SIGNAL, MACD_HIST,
        ATR_14, ATR_PCT, ATR_PCT_AVG, VOL_SMA_20, VOL_RATIO
    df.attrs: volume_proxy (bool), ema_trend_approx (bool)
    """
    out = df.copy()
    c, h, l, v = out["Close"], out["High"], out["Low"], out["Volume"]

    out["EMA_200"] = _ta_call("ema", lambda: _ema_pd(c, cfg.ema_trend), c, length=cfg.ema_trend)
    out["SMA_20"] = _ta_call("sma", lambda: _sma_pd(c, cfg.sma_fast), c, length=cfg.sma_fast)
    out["SMA_50"] = _ta_call("sma", lambda: _sma_pd(c, cfg.sma_slow), c, length=cfg.sma_slow)
    out["RSI_14"] = _ta_call("rsi", lambda: _rsi_pd(c, cfg.rsi_length), c, length=cfg.rsi_length)

    macd = _ta_call("macd", lambda: _macd_pd(c), c, fast=12, slow=26, signal=9)
    macd = pd.DataFrame(macd)
    cols = list(macd.columns)
    pick = lambda prefix: next(col for col in cols if str(col).startswith(prefix))  # noqa: E731
    out["MACD"] = macd[pick("MACD_") if any(str(x).startswith("MACD_") for x in cols) else "MACD"]
    out["MACD_HIST"] = macd[pick("MACDh")]
    out["MACD_SIGNAL"] = macd[pick("MACDs")]

    out["ATR_14"] = _ta_call("atr", lambda: _atr_pd(h, l, c, cfg.atr_length), h, l, c, length=cfg.atr_length)
    out["ATR_PCT"] = out["ATR_14"] / c * 100.0
    out["ATR_PCT_AVG"] = out["ATR_PCT"].rolling(cfg.atr_avg_length, min_periods=20).mean()

    # Regime & struktur (dipakai setup_engine): ADX 14 + Donchian 20 bar SEBELUMNYA (tanpa bar berjalan)
    adx = pd.DataFrame(_ta_call("adx", lambda: _adx_pd(h, l, c, 14).rename("ADX_14"), h, l, c, length=14))
    adx_col = next((col for col in adx.columns if str(col).startswith("ADX_")), adx.columns[0])
    out["ADX_14"] = adx[adx_col]
    out["HH_20"] = h.rolling(20, min_periods=20).max().shift(1)
    out["LL_20"] = l.rolling(20, min_periods=20).min().shift(1)

    # Forex dari yfinance tidak memiliki volume -> gunakan proxy True Range expansion
    volume_proxy = bool((v.fillna(0) <= 0).mean() > 0.5)
    if volume_proxy:
        prev = c.shift(1)
        tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
        out["Volume"] = tr  # disimpan sebagai pseudo-volume agar chart tetap informatif
        v = tr
    out["VOL_SMA_20"] = _ta_call("sma", lambda: _sma_pd(v, cfg.vol_sma_length), v, length=cfg.vol_sma_length)
    out["VOL_RATIO"] = v / out["VOL_SMA_20"].replace(0, np.nan)

    out.attrs["volume_proxy"] = volume_proxy
    out.attrs["ema_trend_approx"] = len(out) < cfg.ema_trend
    return out


def find_support_resistance(df: pd.DataFrame, cfg: EngineConfig = DEFAULT_CONFIG) -> Dict[str, Any]:
    """
    Swing-pivot S/R (fractal) pada `sr_lookback` bar terakhir.
    Pivot di bar j hanya valid bila tersedia k bar di kiri & kanan (tanpa lookahead) — numpy, cepat.
    """
    k = cfg.pivot_window
    win = 2 * k + 1
    high = df["High"].to_numpy(dtype=float)[-cfg.sr_lookback:]
    low = df["Low"].to_numpy(dtype=float)[-cfg.sr_lookback:]
    close = float(df["Close"].iloc[-1])

    swing_highs: List[float] = []
    swing_lows: List[float] = []
    if len(high) >= win:
        hi_max = np.lib.stride_tricks.sliding_window_view(high, win).max(axis=1)
        lo_min = np.lib.stride_tricks.sliding_window_view(low, win).min(axis=1)
        centers_h = high[k: len(high) - k]
        centers_l = low[k: len(low) - k]
        swing_highs = centers_h[(centers_h == hi_max) & np.isfinite(centers_h)].tolist()
        swing_lows = centers_l[(centers_l == lo_min) & np.isfinite(centers_l)].tolist()

    supports = sorted({round(x, 8) for x in swing_lows if x < close}, reverse=True)
    resistances = sorted({round(x, 8) for x in swing_highs if x > close})

    support = supports[0] if supports else float(np.nanmin(low))
    resistance = resistances[0] if resistances else float(np.nanmax(high))
    if support >= close:
        support = None
    if resistance <= close:
        resistance = None
    return {
        "support": support,
        "resistance": resistance,
        "supports": supports[:5],
        "resistances": resistances[:5],
    }


# =============================================================================
# 4-STEP TECHNICAL SOP
# =============================================================================

def _f(x: Any) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _lin(x: float, full: float, zero: float) -> float:
    """1 jika x<=full, 0 jika x>=zero, linear di antaranya (full < zero)."""
    if not np.isfinite(x):
        return 0.0
    if x <= full:
        return 1.0
    if x >= zero:
        return 0.0
    return float((zero - x) / (zero - full))


def build_snapshot(ind: pd.DataFrame) -> Dict[str, Any]:
    last = ind.iloc[-1]
    snap = {
        "timestamp": str(ind.index[-1]),
        "open": _f(last["Open"]),
        "high": _f(last["High"]),
        "low": _f(last["Low"]),
        "close": _f(last["Close"]),
        "volume": _f(last["Volume"]),
        "ema200": _f(last["EMA_200"]),
        "sma20": _f(last["SMA_20"]),
        "sma50": _f(last["SMA_50"]),
        "rsi": _f(last["RSI_14"]),
        "macd": _f(last["MACD"]),
        "macd_signal": _f(last["MACD_SIGNAL"]),
        "macd_hist": _f(last["MACD_HIST"]),
        "atr": _f(last["ATR_14"]),
        "atr_pct": _f(last["ATR_PCT"]),
        "atr_pct_avg": _f(last["ATR_PCT_AVG"]),
        "vol_sma20": _f(last["VOL_SMA_20"]),
        "vol_ratio": _f(last["VOL_RATIO"]),
        "volume_proxy": bool(ind.attrs.get("volume_proxy", False)),
        "bars": int(len(ind)),
    }
    if len(ind) > 1 and np.isfinite(ind["Close"].iloc[-2]) and ind["Close"].iloc[-2] > 0:
        snap["change_pct"] = round((float(last["Close"]) / float(ind["Close"].iloc[-2]) - 1) * 100, 2)
    else:
        snap["change_pct"] = None
    ema = ind["EMA_200"].dropna()
    snap["ema200_slope_pct"] = (
        (float(ema.iloc[-1]) / float(ema.iloc[-11]) - 1) * 100 if len(ema) > 11 else 0.0
    )
    for k in ("close", "rsi", "vol_ratio", "atr_pct", "atr_pct_avg"):
        if np.isfinite(snap[k]):
            snap[k] = round(snap[k], 6 if k == "close" else 2)
    return snap


def score_trend(snap: Dict[str, Any], direction: Direction, approx: bool,
                htf: Optional[Dict[str, Any]] = None, opposite_penalty: float = 0.5) -> StepScore:
    """
    Step 1 — Trend Filter: Long jika Close > EMA200, Short jika Close < EMA200.
    Konfirmasi multi-timeframe: bila trend timeframe lebih tinggi berlawanan, skor dikali `opposite_penalty`.
    """
    close, ema, sma50 = snap["close"], snap["ema200"], snap["sma50"]
    slope = snap.get("ema200_slope_pct", 0.0)
    if not np.isfinite(ema):
        return StepScore("trend", "EMA 200 Trend Alignment", TECH_WEIGHTS["trend"], 0.0, False,
                         "EMA200 N/A", "Data tidak cukup untuk EMA 200.")

    is_long = direction == Direction.LONG
    aligned = close > ema if is_long else close < ema
    if not aligned:
        score = 0.0
    else:
        score = 0.6
        if (slope > 0) == is_long and slope != 0:
            score += 0.2
        if np.isfinite(sma50) and ((sma50 > ema) if is_long else (sma50 < ema)):
            score += 0.2
    if approx:
        score *= 0.8
    dist = (close / ema - 1) * 100
    side = "di atas" if close > ema else "di bawah"
    detail = f"Close {side} EMA200 ({dist:+.2f}%), slope EMA200 10-bar {slope:+.2f}%."
    if approx:
        detail += " EMA200 aproksimasi (bar < 200)."

    passed = aligned
    value_text = f"{dist:+.2f}% vs EMA200"
    if htf:
        htf_agrees = (htf["trend"] == "UP") == is_long
        value_text += f" · HTF {htf['timeframe']} {'✔' if htf_agrees else '✘'}"
        if htf_agrees:
            detail += f" Searah trend {htf['timeframe']} (EMA{htf['ema_length']} {htf['distance_pct']:+.2f}%)."
        else:
            score *= opposite_penalty
            passed = False
            detail += (f" Berlawanan dengan trend {htf['timeframe']} (EMA{htf['ema_length']} "
                       f"{htf['distance_pct']:+.2f}%) — skor dipotong.")
    return StepScore("trend", "EMA 200 Trend Alignment", TECH_WEIGHTS["trend"], round(score, 3), passed,
                     value_text, detail)


def score_value_area(snap: Dict[str, Any], levels: Dict[str, Any], direction: Direction,
                     cfg: EngineConfig) -> StepScore:
    """Step 2 — Location: kedekatan harga ke MA20/MA50/EMA200/S-R searah (dalam ATR)."""
    close, atr = snap["close"], snap["atr"]
    if not (np.isfinite(atr) and atr > 0):
        return StepScore("value_area", "Value Area / Location", TECH_WEIGHTS["value_area"], 0.0, False,
                         "ATR N/A", "ATR tidak tersedia.")
    is_long = direction == Direction.LONG
    candidates = {
        "SMA20": snap["sma20"],
        "SMA50": snap["sma50"],
        "EMA200": snap["ema200"],
        ("Support" if is_long else "Resistance"): levels.get("support" if is_long else "resistance"),
    }
    best_name, best_dist = None, float("inf")
    for name, lvl in candidates.items():
        lvl = _f(lvl)
        if not np.isfinite(lvl):
            continue
        # LONG: level berfungsi sebagai support (di bawah / sedikit di atas harga)
        valid = (lvl <= close + 0.25 * atr) if is_long else (lvl >= close - 0.25 * atr)
        if not valid:
            continue
        d = abs(close - lvl) / atr
        if d < best_dist:
            best_name, best_dist = name, d

    score = _lin(best_dist, cfg.value_full_atr, cfg.value_zero_atr) if best_name else 0.0
    ext = abs(close - snap["sma20"]) / atr if np.isfinite(snap["sma20"]) else 0.0
    overextended = ext > cfg.overextension_atr and (
        (close > snap["sma20"]) if is_long else (close < snap["sma20"])
    )
    if overextended:
        score *= 0.3

    if best_name:
        value_text = f"{best_dist:.2f} ATR dari {best_name}"
        detail = f"Level searah terdekat: {best_name} ({best_dist:.2f} ATR)."
    else:
        value_text, detail = "Tidak ada level searah", "Tidak ada MA/S-R searah di dekat harga."
    if overextended:
        detail += f" Harga overextended {ext:.1f} ATR dari SMA20."
    return StepScore("value_area", "Value Area / Location", TECH_WEIGHTS["value_area"], round(score, 3),
                     score >= 0.5, value_text, detail)


def _detect_divergence(ind: pd.DataFrame, direction: Direction, lookback: int) -> bool:
    """RSI divergence: bandingkan ekstrem harga paruh lama vs paruh baru dari `lookback` bar terakhir."""
    rsi = ind["RSI_14"].to_numpy(dtype=float)[-lookback:]
    mask = np.isfinite(rsi)
    if mask.sum() < 10:
        return False
    rsi = rsi[mask]
    half = len(rsi) // 2
    if direction == Direction.LONG:
        px = ind["Low"].to_numpy(dtype=float)[-lookback:][mask]
        i1, i2 = int(np.argmin(px[:half])), half + int(np.argmin(px[half:]))
        return bool(px[i2] < px[i1] and rsi[i2] > rsi[i1] + 2)
    px = ind["High"].to_numpy(dtype=float)[-lookback:][mask]
    i1, i2 = int(np.argmax(px[:half])), half + int(np.argmax(px[half:]))
    return bool(px[i2] > px[i1] and rsi[i2] < rsi[i1] - 2)


def _detect_macd_cross(ind: pd.DataFrame, direction: Direction, lookback: int) -> bool:
    hist = ind["MACD_HIST"].dropna().tail(lookback + 1)
    if len(hist) < 2:
        return False
    sign = np.sign(hist.values)
    for i in range(1, len(sign)):
        if direction == Direction.LONG and sign[i - 1] <= 0 < sign[i]:
            return True
        if direction == Direction.SHORT and sign[i - 1] >= 0 > sign[i]:
            return True
    return False


def score_momentum(ind: pd.DataFrame, snap: Dict[str, Any], direction: Direction,
                   cfg: EngineConfig) -> StepScore:
    """Step 3 — RSI Oversold/Overbought ATAU RSI Divergence + MACD Crossover."""
    rsi = snap["rsi"]
    is_long = direction == Direction.LONG
    if is_long:
        rsi_score = _lin(rsi, cfg.rsi_oversold, 55.0)
        rsi_extreme = np.isfinite(rsi) and rsi <= cfg.rsi_oversold
    else:
        rsi_score = _lin(-rsi, -cfg.rsi_overbought, -45.0) if np.isfinite(rsi) else 0.0
        rsi_extreme = np.isfinite(rsi) and rsi >= cfg.rsi_overbought

    div = _detect_divergence(ind, direction, cfg.divergence_lookback)
    cross = _detect_macd_cross(ind, direction, cfg.macd_cross_lookback)
    hist = snap["macd_hist"]
    hist_aligned = np.isfinite(hist) and ((hist > 0) if is_long else (hist < 0))

    combo = 1.0 if (div and cross) else 0.6 if div else 0.5 if cross else 0.25 if hist_aligned else 0.0
    score = max(rsi_score, combo)

    tags = []
    if rsi_extreme:
        tags.append("RSI Oversold" if is_long else "RSI Overbought")
    if div:
        tags.append("Bullish Divergence" if is_long else "Bearish Divergence")
    if cross:
        tags.append("MACD Bullish Cross" if is_long else "MACD Bearish Cross")
    if not tags and hist_aligned:
        tags.append("MACD histogram searah")
    if not tags and rsi_score > 0:
        tags.append("RSI mendekati zona " + ("oversold" if is_long else "overbought") + " (parsial)")
    rsi_txt = f"{rsi:.1f}" if np.isfinite(rsi) else "N/A"
    return StepScore("momentum", "RSI / MACD Momentum", TECH_WEIGHTS["momentum"], round(score, 3),
                     score >= 0.5, f"RSI {rsi_txt}",
                     ", ".join(tags) if tags else "Tidak ada konfirmasi momentum searah.")


def score_volume(ind: pd.DataFrame, direction: Direction, cfg: EngineConfig) -> Tuple[StepScore, bool]:
    """
    Step 4 — Smart Money Volume (Mandatory Trigger):
        Bullish: Volume > VolSMA20 DAN Close > Open
        Bearish: Volume > VolSMA20 DAN Close < Open
    Dievaluasi pada bar terakhir dan bar sebelumnya (bobot 0.85) agar bar berjalan
    yang belum selesai tidak menghilangkan trigger valid.
    """
    proxy = bool(ind.attrs.get("volume_proxy", False))
    best, trigger = 0.0, False
    for offset, decay in ((1, 1.0), (2, 0.85)):
        if len(ind) < offset:
            break
        row = ind.iloc[-offset]
        ratio = _f(row["VOL_RATIO"])
        candle_ok = (row["Close"] > row["Open"]) if direction == Direction.LONG else (row["Close"] < row["Open"])
        if np.isfinite(ratio) and ratio > cfg.volume_spike_ratio and candle_ok:
            trigger = True
            best = max(best, (0.7 + 0.3 * min(ratio - 1.0, 1.0)) * decay)
    if proxy:
        best *= 0.8

    last_ratio = _f(ind["VOL_RATIO"].iloc[-1])
    kind = "Bullish Spike" if direction == Direction.LONG else "Bearish Spike"
    label_ratio = f"{last_ratio:.2f}x" if np.isfinite(last_ratio) else "N/A"
    detail = f"{kind} terdeteksi." if trigger else f"Tidak ada {kind} (Vol/SMA20 = {label_ratio})."
    if proxy:
        detail += " Volume tidak tersedia (Forex) — memakai proxy True Range."
    return (
        StepScore("volume", "Volume Spike Trigger", TECH_WEIGHTS["volume"], round(best, 3), trigger,
                  f"Vol/SMA20 {label_ratio}", detail),
        trigger,
    )


# =============================================================================
# MACRO / FLOW MODIFIER (INTERFACE: SentimentContext)
# =============================================================================

FLOW_LABELS: Dict[str, str] = {
    "retail_sentiment": "Retail Positioning (SSI)",
    "cot_positioning": "COT Net Positioning",
    "dxy_alignment": "Macro Correlation: DXY",
    "derivatives_sentiment": "Retail Positioning: Funding & L/S",
    "btc_dominance": "Macro Correlation: BTC.D",
    "fear_greed": "Crowd Sentiment: Fear & Greed",
    "foreign_flow": "Foreign Flow Status",
    "usdidr": "Macro Correlation: USD/IDR",
    "commodity": "Macro Correlation: Commodity",
}


def bias_to_support(bias: float, direction: Direction) -> float:
    """bias [-1,+1] -> dukungan [0,1] terhadap arah."""
    b = float(np.clip(bias if np.isfinite(bias) else 0.0, -1.0, 1.0))
    return (1 + b) / 2 if direction == Direction.LONG else (1 - b) / 2


def evaluate_macro(ctx: SentimentContext, direction: Direction, cfg: EngineConfig = DEFAULT_CONFIG) -> MacroBreakdown:
    """
    Skor Macro/Flow (0–50) dengan redistribusi bobot dinamis:
      * Komponen NOT_APPLICABLE (dan FALLBACK bila cfg.redistribute_fallback) dikeluarkan.
      * Bobot sisa diskalakan proporsional agar totalnya tetap 50 poin.
      * Komponen FALLBACK yang tetap disertakan bernilai netral (bias 0 -> dukungan 0.5).
    """
    weights = dict(ctx.weights or {})
    comps = ctx.components or {}

    def _excluded(m: MetricResult) -> bool:
        if m.status == DataStatus.NOT_APPLICABLE:
            return True
        return cfg.redistribute_fallback and m.status == DataStatus.FALLBACK

    included = {k: w for k, w in weights.items() if k in comps and w > 0 and not _excluded(comps[k])}
    excluded = [k for k in weights if k not in included]
    total_w = sum(included.values())

    if total_w <= 0:
        neutral = MACRO_MAX_POINTS * 0.5
        return MacroBreakdown(points=neutral, components=[], excluded=excluded, data_quality=0.0,
                              note="Tidak ada komponen makro yang berlaku — skor netral 50%.")

    scale = MACRO_MAX_POINTS / total_w
    rows: List[MacroComponentScore] = []
    quality_w = 0.0
    for key, nominal in weights.items():
        m = comps.get(key)
        if m is None:
            continue
        inc = key in included
        support = bias_to_support(m.bias, direction) if inc else 0.0
        if inc and m.status == DataStatus.LIVE:
            quality_w += nominal
        elif inc and m.status == DataStatus.PROXY:
            quality_w += nominal * 0.6
        rows.append(MacroComponentScore(
            key=key,
            label=FLOW_LABELS.get(key, m.name),
            nominal_weight=nominal,
            effective_weight=round(nominal * scale, 3) if inc else 0.0,
            support=round(support, 3),
            status=m.status.value,
            signal=m.signal,
            source=m.source,
            included=inc,
            detail=str(m.details.get("reason", "")) if m.status != DataStatus.LIVE else "",
        ))

    points = sum(r.points for r in rows)
    note = ""
    if excluded:
        note = f"Bobot {', '.join(excluded)} diredistribusi ke komponen lain."
    return MacroBreakdown(points=round(points, 2), components=rows, excluded=excluded,
                          data_quality=round(quality_w / total_w, 3), note=note)


# =============================================================================
# TRADE PLAN
# =============================================================================

def build_trade_plan(snap: Dict[str, Any], levels: Dict[str, Any], direction: Direction,
                     cfg: EngineConfig = DEFAULT_CONFIG, asset_class: str = "") -> Optional[TradePlan]:
    """Entry = close, stop = k×ATR (IDX 1,5× teruji di Timing Lab; Crypto 3×)."""
    close, atr = snap["close"], snap["atr"]
    if not (np.isfinite(close) and np.isfinite(atr) and atr > 0):
        return None
    mult = cfg.plan_stop_for(asset_class)
    sign = 1 if direction == Direction.LONG else -1
    stop = close - sign * mult * atr
    risk = abs(close - stop)
    return TradePlan(
        direction=direction.value,
        entry=round(close, 6),
        stop_loss=round(stop, 6),
        take_profit_1=round(close + sign * 1.5 * risk, 6),
        take_profit_2=round(close + sign * 2.5 * risk, 6),
        risk_per_unit=round(risk, 6),
        risk_pct=round(risk / close * 100, 2),
        nearest_support=levels.get("support"),
        nearest_resistance=levels.get("resistance"),
    )


# =============================================================================
# SIGNAL & CHECKLIST
# =============================================================================

def resolve_signal(score: float, direction: Direction, volume_trigger: bool,
                   cfg: EngineConfig = DEFAULT_CONFIG) -> str:
    is_long = direction == Direction.LONG
    if score >= cfg.strong_threshold:
        sig = "STRONG BUY" if is_long else "STRONG SELL"
    elif score >= cfg.signal_threshold:
        sig = "BUY" if is_long else "SELL"
    else:
        return "NEUTRAL"
    if cfg.enforce_volume_trigger and not volume_trigger:
        return f"WAIT ({'BUY' if is_long else 'SELL'} SETUP)"
    return sig


def build_checklist(ds: DirectionalScore) -> List[ChecklistItem]:
    items = [
        ChecklistItem("TECHNICAL", s.label, s.passed, s.value_text, s.detail, s.points, s.weight)
        for s in ds.steps
    ]
    for c in ds.macro.components:
        if not c.included:
            passed, value = None, "N/A"
        else:
            passed = True if c.support >= 0.6 else False if c.support <= 0.4 else None
            value = f"{c.signal} · {c.support * 100:.0f}% support"
        detail = f"Sumber: {c.source}. Bobot {c.nominal_weight:.0f} → {c.effective_weight:.1f}."
        if c.detail:
            detail += f" {c.detail}"
        items.append(ChecklistItem("FLOW", c.label, passed, value, detail, c.points,
                                   c.effective_weight, status=c.status))
    return items


# =============================================================================
# QUANT ENGINE
# =============================================================================

class QuantEngine:
    """Orkestrator: data -> indikator -> SOP teknikal -> modifier makro -> skor & style."""

    def __init__(self, config: EngineConfig = DEFAULT_CONFIG) -> None:
        self.cfg = config

    # ---------------------------------------------------------------- public
    def analyze(self, ticker: str, timeframe: str = "1d",
                context: Optional[SentimentContext] = None) -> AnalysisResult:
        """Analisis lengkap satu ticker. Tidak pernah melempar exception."""
        info = normalize_ticker(ticker)
        base = AnalysisResult(ticker=ticker, display=info.display, asset_class=info.asset_class.value,
                              timeframe=timeframe, ok=False)
        if info.asset_class == AssetClass.UNKNOWN:
            base.error = (f"Format ticker '{ticker}' tidak dikenali. Contoh: ANTM.JK, SOL/USDT, GBPUSD=X.")
            return base
        if timeframe not in TIMEFRAMES:
            base.error = f"Timeframe '{timeframe}' tidak didukung ({', '.join(TIMEFRAMES)})."
            return base
        try:
            df, source = load_ohlcv(info.raw, timeframe)
        except (DataUnavailableError, ValueError) as exc:
            base.error = f"Data OHLCV tidak tersedia: {exc}"
            return base
        except Exception as exc:  # safety net
            logger.exception("Gagal memuat data %s", ticker)
            base.error = f"Error tak terduga saat memuat data: {exc}"
            return base

        notes: List[str] = []
        if self.cfg.use_closed_bars:
            df, dropped = drop_incomplete_bar(df, timeframe, info.asset_class)
            if dropped:
                notes.append("Bar berjalan (belum close) diabaikan agar sinyal tidak repaint.")

        htf_tf = HTF_MAP.get(timeframe) if self.cfg.mtf_confirmation else None
        htf_df = self._load_aux(info, htf_tf, notes) if htf_tf else None

        if context is None:
            context = get_sentiment_context(info.raw)
        result = self.analyze_dataframe(df, info, timeframe, context,
                                        htf_df=htf_df, htf_timeframe=htf_tf)
        result.data_source = source
        result.warnings = notes + result.warnings
        return result

    def _load_aux(self, info: TickerInfo, timeframe: str, notes: List[str]) -> Optional[pd.DataFrame]:
        """Muat data timeframe pendukung (HTF / harian). Gagal -> None + catatan, analisis tetap jalan."""
        try:
            aux, _ = load_ohlcv(info.raw, timeframe)
            if self.cfg.use_closed_bars:
                aux, _ = drop_incomplete_bar(aux, timeframe, info.asset_class)
            return aux
        except Exception as exc:
            notes.append(f"Data {timeframe} pendukung tidak tersedia ({type(exc).__name__}); konfirmasi dilewati.")
            return None

    def analyze_dataframe(self, df: pd.DataFrame, info: TickerInfo, timeframe: str,
                          context: SentimentContext, htf_df: Optional[pd.DataFrame] = None,
                          htf_timeframe: Optional[str] = None,
                          daily_df: Optional[pd.DataFrame] = None) -> AnalysisResult:
        """Analisis dari DataFrame OHLCV yang sudah tersedia (dipakai juga untuk testing/backtest)."""
        res = AnalysisResult(ticker=info.raw, display=info.display, asset_class=info.asset_class.value,
                             timeframe=timeframe, ok=False)
        try:
            df = _standardize_ohlcv(df)
            if len(df) < MIN_BARS:
                res.error = f"Data terlalu sedikit ({len(df)} bar, minimum {MIN_BARS})."
                return res

            ind = compute_indicators(df, self.cfg)
            snap = build_snapshot(ind)
            levels = find_support_resistance(ind, self.cfg)
            approx = bool(ind.attrs.get("ema_trend_approx"))
            if approx:
                res.warnings.append(f"Hanya {len(ind)} bar — EMA200 diaproksimasi.")
            if snap["volume_proxy"]:
                res.warnings.append("Volume tidak tersedia; Volume Filter memakai proxy True Range.")

            htf = higher_tf_trend(_standardize_ohlcv(htf_df), htf_timeframe) if htf_df is not None else None
            dvol = daily_volatility(_standardize_ohlcv(daily_df), self.cfg) if daily_df is not None else None
            snap["htf_trend"] = htf
            snap["daily_atr_pct"], snap["daily_atr_pct_avg"] = dvol if dvol else (None, None)

            scores: Dict[Direction, DirectionalScore] = {}
            triggers: Dict[Direction, bool] = {}
            for d in (Direction.LONG, Direction.SHORT):
                vol_step, trig = score_volume(ind, d, self.cfg)
                steps = [
                    score_trend(snap, d, approx, htf, self.cfg.mtf_opposite_penalty),
                    score_value_area(snap, levels, d, self.cfg),
                    score_momentum(ind, snap, d, self.cfg),
                    vol_step,
                ]
                macro = evaluate_macro(context, d, self.cfg)
                scores[d] = DirectionalScore(d, round(sum(s.points for s in steps), 2), macro.points, steps, macro)
                triggers[d] = trig

            # Arah terbaik; seri -> ikuti trend EMA200
            long_t, short_t = scores[Direction.LONG].total, scores[Direction.SHORT].total
            if long_t == short_t:
                chosen = Direction.LONG if snap["close"] >= _f(snap["ema200"]) else Direction.SHORT
            else:
                chosen = Direction.LONG if long_t > short_t else Direction.SHORT
            ds = scores[chosen]

            res.ok = True
            res.direction = chosen.value
            res.probability = ds.total
            res.technical_score = ds.technical_points
            res.macro_score = ds.macro_points
            res.volume_trigger = triggers[chosen]
            res.signal = resolve_signal(ds.total, chosen, triggers[chosen], self.cfg)
            res.long_score, res.short_score = scores[Direction.LONG], scores[Direction.SHORT]
            res.checklist = build_checklist(ds)
            # Saham IDX & Crypto: long saja (Skor Kekuatan teruji long) → rencana selalu LONG.
            # Arah bearish lama (Skor Setup / EMA200) tidak memblokir: Setup Lab — EMA200 tidak terbukti berguna.
            plan_dir = (Direction.LONG if info.asset_class.value in ("IDX", "CRYPTO") else chosen)
            res.trade_plan = build_trade_plan(snap, levels, plan_dir, self.cfg, info.asset_class.value)
            res.snapshot, res.levels = snap, levels
            res.data_quality = ds.macro.data_quality
            res.indicators = ind
            if ds.macro.note:
                res.warnings.append(ds.macro.note)
            fallbacks = [c.label for c in ds.macro.components if c.status == DataStatus.FALLBACK.value]
            if fallbacks:
                res.warnings.append(f"Data fallback (netral): {', '.join(fallbacks)}.")
        except Exception as exc:
            logger.exception("Analisis gagal untuk %s", info.raw)
            res.ok = False
            res.error = f"Error engine: {type(exc).__name__}: {exc}"
        return res

    def screen(self, tickers: Sequence[str], timeframe: str = "1d", max_workers: int = 6,
               progress: Optional[Callable[[int, int, str], None]] = None) -> List[AnalysisResult]:
        """
        Analisis paralel banyak ticker, diurutkan berdasarkan probabilitas tertinggi.
        `progress(done, total, ticker)` opsional untuk progress bar UI.
        """
        tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
        results: List[AnalysisResult] = []
        if not tickers:
            return results
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-screen") as pool:
            futures = {pool.submit(self.analyze, t, timeframe): t for t in tickers}
            for i, fut in enumerate(futures, start=1):
                t = futures[fut]
                try:
                    results.append(fut.result())
                except Exception as exc:  # analyze() seharusnya tidak pernah raise
                    info = normalize_ticker(t)
                    results.append(AnalysisResult(ticker=t, display=info.display,
                                                  asset_class=info.asset_class.value,
                                                  timeframe=timeframe, ok=False, error=str(exc)))
                if progress:
                    try:
                        progress(i, len(tickers), t)
                    except Exception:
                        pass
        results.sort(key=lambda r: (r.ok, r.probability), reverse=True)
        return results


# =============================================================================
# UTILITAS UNTUK UI
# =============================================================================

def results_to_dataframe(results: Sequence[AnalysisResult], min_probability: float = 0.0,
                         asset_class: Optional[str] = None, include_errors: bool = False) -> pd.DataFrame:
    """Konversi hasil screener ke DataFrame dengan filter skor minimum & kategori."""
    rows = []
    for r in results:
        if not r.ok and not include_errors:
            continue
        if asset_class and asset_class.upper() not in ("ALL", r.asset_class):
            continue
        if r.ok and r.probability < min_probability:
            continue
        rows.append(r.to_row())
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Probability %", ascending=False, kind="stable").reset_index(drop=True)
    return df


def get_preset_universe(category: str = "ALL") -> List[str]:
    cat = category.upper()
    if cat in ("ALL", "ALL ASSETS"):
        return [t for group in PRESET_UNIVERSE.values() for t in group]
    return list(PRESET_UNIVERSE.get(cat, []))


__all__ = [
    "ENGINE_VERSION", "VALID_SETUP_VERDICTS", "TIMEFRAMES", "TECH_WEIGHTS", "PRESET_UNIVERSE",
    "EngineConfig", "DEFAULT_CONFIG", "Direction", "DataUnavailableError",
    "StepScore", "MacroComponentScore", "MacroBreakdown", "DirectionalScore",
    "TradePlan", "ChecklistItem", "AnalysisResult",
    "load_ohlcv", "drop_incomplete_bar", "higher_tf_trend", "daily_volatility", "HTF_MAP",
    "compute_indicators", "find_support_resistance", "build_snapshot",
    "score_trend", "score_value_area", "score_momentum", "score_volume",
    "evaluate_macro", "bias_to_support", "build_trade_plan",
    "resolve_signal", "build_checklist", "QuantEngine", "results_to_dataframe",
    "get_preset_universe",
]


# =============================================================================
# SELF-TEST:  python technical_engine.py [TICKER] [TIMEFRAME]
# =============================================================================

if __name__ == "__main__":
    import sys

    _ticker = sys.argv[1] if len(sys.argv) > 1 else "BBCA.JK"
    _tf = sys.argv[2] if len(sys.argv) > 2 else "1d"
    _engine = QuantEngine()
    _r = _engine.analyze(_ticker, _tf)

    print(f"\n=== {_r.display} [{_r.asset_class}] TF {_r.timeframe} | sumber: {_r.data_source or '-'} ===")
    if not _r.ok:
        print("ERROR:", _r.error)
        sys.exit(1)
    print(f"Signal       : {_r.signal}  ({_r.direction})")
    print(f"Probability  : {_r.probability:.1f}%  = Technical {_r.technical_score:.1f}/50 + Macro {_r.macro_score:.1f}/50")
    print(f"LONG vs SHORT: {_r.long_score.total:.1f}% vs {_r.short_score.total:.1f}%")
    print("\nChecklist:")
    for _it in _r.checklist:
        _mark = "✔" if _it.passed else "✘" if _it.passed is False else "•"
        print(f"  {_mark} [{_it.group:<9}] {_it.label:<36} {_it.points:>5.1f}/{_it.max_points:<5.1f} {_it.value}")
    if _r.trade_plan:
        _p = _r.trade_plan
        print(f"\nTrade plan   : entry {_p.entry} | SL {_p.stop_loss} | TP1 {_p.take_profit_1} | TP2 {_p.take_profit_2}")
    for _w in _r.warnings:
        print("WARNING:", _w)
