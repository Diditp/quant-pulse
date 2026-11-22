"""
macro_sentiment_fetcher.py
==========================

QuantPulse — Macro, Flow & Smart Money Sentiment Data Layer.

Modul ini bertanggung jawab mengambil seluruh data "non-teknikal" yang menjadi
komponen Macro/Flow Modifier (bobot 50%) pada skor probabilitas QuantPulse:

    GLOBAL / COMMAND BAR
        - DXY Index (+ posisi terhadap EMA 50 Daily)
        - USD/IDR
        - Crypto Fear & Greed Index
        - Bitcoin Dominance (BTC.D) + estimasi arah 24 jam
        - VIX (untuk Global Risk Status)
        - Global Risk Status: RISK-ON / RISK-OFF / NEUTRAL

    FOREX
        - Retail Sentiment / SSI (Myfxbook Community Outlook)    [Contrarian]
        - COT Report / CFTC Net Positioning (Non-Commercial)
        - DXY alignment terhadap pair

    CRYPTO
        - Binance Futures Funding Rate & Long/Short Ratio      [Squeeze Logic]
          (fallback sekunder: Bybit v5 public API)
        - Bitcoin Dominance (BTC vs Altcoin favoritism)
        - Crypto Fear & Greed                                    [Contrarian]

    SAHAM IDX
        - Net Foreign Flow (IDX Trading Summary, fallback: proxy akumulasi
          berbasis Close-Location-Value dari data OHLCV)         [Smart Money Follow]
        - USD/IDR (penguatan Rupiah = positif ekuitas domestik)
        - Key Commodity Correlation (Batubara / Minyak / Emas / Tembaga)

Prinsip desain
--------------
* Setiap fetcher mengembalikan `MetricResult` yang seragam. Fetcher TIDAK PERNAH
  melempar exception ke pemanggil: bila sumber gagal/timeout, nilai fallback
  dikembalikan dengan `status="FALLBACK"` sehingga UI tetap berjalan.
* Setiap `MetricResult` membawa `bias` di rentang [-1.0, +1.0]:
      +1.0 = sepenuhnya mendukung LONG/BUY, -1.0 = sepenuhnya mendukung SHORT/SELL.
  `technical_engine.py` cukup memetakan bias ini ke bobot pada `MODIFIER_WEIGHTS`.
* Cache TTL in-memory (thread-safe) + circuit breaker per sumber data agar
  dashboard tidak macet ketika API publik sedang down / memblokir region.

Konfigurasi via environment variable (opsional)
-----------------------------------------------
    QP_HTTP_TIMEOUT      Timeout HTTP dalam detik (default 8)
    MYFXBOOK_EMAIL       Email akun Myfxbook (untuk Retail Sentiment live)
    MYFXBOOK_PASSWORD    Password akun Myfxbook
    QP_LOG_LEVEL         Level logging (default WARNING)
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:  # yfinance opsional saat import agar modul tetap bisa di-load untuk testing
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None  # type: ignore[assignment]


# =============================================================================
# LOGGING & KONFIGURASI
# =============================================================================

logger = logging.getLogger("quantpulse.macro")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

HTTP_TIMEOUT: float = float(os.getenv("QP_HTTP_TIMEOUT", "8"))
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0 Safari/537.36 QuantPulse/1.0"
)
JAKARTA_TZ = timezone(timedelta(hours=7))

# TTL cache (detik)
TTL_FAST = 300          # funding, long/short ratio
TTL_MEDIUM = 900        # DXY, USD/IDR, F&G, BTC.D, VIX, commodity
TTL_SLOW = 6 * 3600     # COT (rilis mingguan), foreign flow historis
TTL_FALLBACK_RETRY = 60  # hasil fallback hanya di-cache sebentar agar cepat dicoba ulang

# Endpoint publik
URL_FEAR_GREED = "https://api.alternative.me/fng/"
URL_COINGECKO_GLOBAL = "https://api.coingecko.com/api/v3/global"
URL_COINGECKO_SIMPLE = "https://api.coingecko.com/api/v3/simple/price"
URL_BINANCE_PREMIUM = "https://fapi.binance.com/fapi/v1/premiumIndex"
URL_BINANCE_LSR = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
URL_BYBIT_TICKERS = "https://api.bybit.com/v5/market/tickers"
URL_BYBIT_LSR = "https://api.bybit.com/v5/market/account-ratio"
# Gate.io futures — cadangan ketiga (sering terbuka saat Binance/Bybit diblokir jaringan/ISP)
URL_GATE_CONTRACT = "https://api.gateio.ws/api/v4/futures/usdt/contracts/{contract}"
URL_GATE_STATS = "https://api.gateio.ws/api/v4/futures/usdt/contract_stats"


def _gate_contract(exchange_symbol: str) -> str:
    """'BTCUSDT' / 'BTC/USDT' → 'BTC_USDT'."""
    s = exchange_symbol.upper().replace("/", "").replace("-", "").replace("_", "")
    return (s[:-4] if s.endswith("USDT") else s) + "_USDT"
URL_MYFXBOOK_LOGIN = "https://www.myfxbook.com/api/login.json"
URL_MYFXBOOK_OUTLOOK = "https://www.myfxbook.com/api/get-community-outlook.json"
URL_CFTC_LEGACY_FUT = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
URL_IDX_STOCK_SUMMARY = "https://www.idx.co.id/primary/TradingSummary/GetStockSummary"

# Nilai fallback ketika seluruh sumber gagal (netral / representatif)
FALLBACK_VALUES: Dict[str, float] = {
    "dxy": 100.0,
    "usdidr": 16_300.0,
    "fear_greed": 50.0,
    "btc_dominance": 57.0,
    "vix": 18.0,
    "funding_rate": 0.0001,     # 0.01% per 8 jam (baseline Binance)
    "long_pct": 50.0,
    "retail_long_pct": 50.0,
    "cot_net_pct": 0.0,
    "foreign_net": 0.0,
}


# =============================================================================
# MODEL DATA
# =============================================================================

class AssetClass(str, Enum):
    IDX = "IDX"
    CRYPTO = "CRYPTO"
    FOREX = "FOREX"
    UNKNOWN = "UNKNOWN"


class DataStatus(str, Enum):
    LIVE = "LIVE"                       # data real-time dari sumber utama/sekunder
    PROXY = "PROXY"                     # estimasi turunan (bukan data resmi)
    FALLBACK = "FALLBACK"               # sumber gagal -> nilai default netral
    NOT_APPLICABLE = "NOT_APPLICABLE"   # komponen tidak relevan untuk aset ini


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    try:
        if x is None or not np.isfinite(x):
            return 0.0
    except TypeError:
        return 0.0
    return float(max(lo, min(hi, x)))


@dataclass
class MetricResult:
    """Wadah standar untuk setiap metrik makro/sentimen."""

    name: str
    value: Optional[float]
    source: str
    status: DataStatus = DataStatus.LIVE
    signal: str = "NEUTRAL"
    bias: float = 0.0                    # [-1, +1]; + = LONG, - = SHORT
    details: Dict[str, Any] = field(default_factory=dict)
    fetched_at: str = field(default_factory=_utc_now_iso)

    def __post_init__(self) -> None:
        self.bias = _clip(self.bias)

    @property
    def is_fallback(self) -> bool:
        return self.status == DataStatus.FALLBACK

    @property
    def is_live(self) -> bool:
        return self.status == DataStatus.LIVE

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        return d


@dataclass
class TickerInfo:
    """Representasi ticker yang sudah dinormalisasi untuk berbagai sumber data."""

    raw: str
    asset_class: AssetClass
    display: str
    yf_symbol: Optional[str] = None
    ccxt_symbol: Optional[str] = None
    exchange_symbol: Optional[str] = None   # contoh: BTCUSDT (Binance/Bybit)
    base: Optional[str] = None
    quote: Optional[str] = None
    code: Optional[str] = None              # kode emiten IDX tanpa suffix, contoh: BBCA


@dataclass
class SentimentContext:
    """Paket komponen modifier untuk satu aset, siap dikonsumsi technical_engine."""

    ticker: TickerInfo
    components: Dict[str, MetricResult]
    weights: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": asdict(self.ticker) | {"asset_class": self.ticker.asset_class.value},
            "components": {k: v.to_dict() for k, v in self.components.items()},
            "weights": dict(self.weights),
        }


# Bobot modifier per sektor (total 50 poin dari skor 100) — sesuai metodologi.
MODIFIER_WEIGHTS: Dict[AssetClass, Dict[str, float]] = {
    AssetClass.FOREX: {"retail_sentiment": 20.0, "cot_positioning": 15.0, "dxy_alignment": 15.0},
    AssetClass.CRYPTO: {"derivatives_sentiment": 20.0, "btc_dominance": 15.0, "fear_greed": 15.0},
    AssetClass.IDX: {"foreign_flow": 25.0, "usdidr": 10.0, "commodity": 15.0},
}


class FetchError(RuntimeError):
    """Error internal fetcher (tidak pernah keluar dari fungsi publik)."""


# =============================================================================
# INFRASTRUKTUR: CACHE, CIRCUIT BREAKER, HTTP, YFINANCE
# =============================================================================

_CACHE_REGISTRY: List[Callable[[], None]] = []


def ttl_cache(ttl_seconds: int) -> Callable:
    """Cache TTL thread-safe. Hasil FALLBACK hanya di-cache `TTL_FALLBACK_RETRY` detik."""

    def decorator(func: Callable) -> Callable:
        store: Dict[Tuple, Tuple[float, Any]] = {}
        lock = threading.Lock()

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = (args, tuple(sorted(kwargs.items())))
            now = time.monotonic()
            with lock:
                cached = store.get(key)
                if cached and cached[0] > now:
                    return cached[1]

            result = func(*args, **kwargs)

            ttl = ttl_seconds
            if isinstance(result, MetricResult) and result.is_fallback:
                ttl = min(ttl_seconds, TTL_FALLBACK_RETRY)
            with lock:
                store[key] = (now + ttl, result)
            return result

        def cache_clear() -> None:
            with lock:
                store.clear()

        wrapper.cache_clear = cache_clear  # type: ignore[attr-defined]
        _CACHE_REGISTRY.append(cache_clear)
        return wrapper

    return decorator


def clear_all_caches() -> None:
    """Bersihkan seluruh cache (dipakai tombol 'Refresh Data' di dashboard)."""
    for clear in _CACHE_REGISTRY:
        clear()
    with _SUMMARY_LOCK:
        _SUMMARY_CACHE.clear()
    _BREAKER.reset()
    logger.info("Semua cache macro/sentiment dibersihkan.")


class _CircuitBreaker:
    """Menonaktifkan sementara sumber yang gagal berturut-turut (hindari timeout berulang)."""

    def __init__(self, threshold: int = 3, cooldown: int = 300) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self._failures: Dict[str, int] = {}
        self._open_until: Dict[str, float] = {}
        self._lock = threading.Lock()

    def allow(self, source: str) -> bool:
        with self._lock:
            until = self._open_until.get(source)
            if until is None:
                return True
            if time.monotonic() >= until:
                self._open_until.pop(source, None)
                self._failures[source] = self.threshold - 1  # half-open: 1x kesempatan
                return True
            return False

    def success(self, source: str) -> None:
        with self._lock:
            self._failures.pop(source, None)
            self._open_until.pop(source, None)

    def failure(self, source: str) -> None:
        with self._lock:
            n = self._failures.get(source, 0) + 1
            self._failures[source] = n
            if n >= self.threshold:
                self._open_until[source] = time.monotonic() + self.cooldown
                logger.warning("Circuit OPEN untuk sumber '%s' selama %ss.", source, self.cooldown)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
            self._open_until.clear()


_BREAKER = _CircuitBreaker()
_thread_local = threading.local()


def _session() -> requests.Session:
    """requests.Session per-thread dengan retry + backoff."""
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(
            total=2,
            connect=2,
            read=1,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json, text/plain, */*"})
        _thread_local.session = sess
    return sess


def _http_get_json(
    url: str,
    source: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: Optional[float] = None,
) -> Any:
    """GET JSON dengan circuit breaker. Melempar FetchError bila gagal."""
    if not _BREAKER.allow(source):
        raise FetchError(f"{source}: circuit breaker sedang open")
    try:
        resp = _session().get(url, params=params, headers=headers, timeout=timeout or HTTP_TIMEOUT)
        if resp.status_code != 200:
            raise FetchError(f"{source}: HTTP {resp.status_code}")
        data = resp.json()
    except (requests.RequestException, ValueError, FetchError) as exc:
        _BREAKER.failure(source)
        raise FetchError(f"{source}: {exc}") from exc
    _BREAKER.success(source)
    return data


def _yf_history(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Ambil OHLCV dari yfinance; melempar FetchError bila kosong/gagal."""
    if yf is None:
        raise FetchError("yfinance tidak terpasang")
    source = f"yfinance:{symbol}"
    if not _BREAKER.allow(source):
        raise FetchError(f"{source}: circuit breaker sedang open")
    try:
        df = yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=False)
    except Exception as exc:  # yfinance dapat melempar berbagai tipe exception
        _BREAKER.failure(source)
        raise FetchError(f"{source}: {exc}") from exc
    if df is None or df.empty or "Close" not in df.columns:
        _BREAKER.failure(source)
        raise FetchError(f"{source}: data kosong")
    df = df.copy()
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna(subset=["Close"])
    if df.empty:
        raise FetchError(f"{source}: seluruh Close NaN")
    _BREAKER.success(source)
    return df


def _yf_first_available(symbols: List[str], period: str = "1y", interval: str = "1d") -> Tuple[str, pd.DataFrame]:
    """Coba beberapa simbol alternatif dan kembalikan yang pertama berhasil."""
    errors = []
    for sym in symbols:
        try:
            return sym, _yf_history(sym, period=period, interval=interval)
        except FetchError as exc:
            errors.append(str(exc))
    raise FetchError(" | ".join(errors) or "tidak ada simbol")


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=max(2, span // 2)).mean()


def _pct_change(series: pd.Series, periods: int) -> float:
    if len(series) <= periods:
        return 0.0
    prev = float(series.iloc[-periods - 1])
    return 0.0 if prev == 0 else (float(series.iloc[-1]) / prev - 1.0) * 100.0


def _to_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _fallback(name: str, key: str, source: str, reason: str, **details: Any) -> MetricResult:
    logger.warning("Fallback '%s' digunakan: %s", name, reason)
    return MetricResult(
        name=name,
        value=FALLBACK_VALUES.get(key),
        source=source,
        status=DataStatus.FALLBACK,
        signal="NEUTRAL",
        bias=0.0,
        details={"reason": reason, **details},
    )


# =============================================================================
# DETEKSI & NORMALISASI TICKER
# =============================================================================

FIAT_CODES = {
    "USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD", "SGD", "HKD", "IDR",
    "CNY", "CNH", "MXN", "ZAR", "TRY", "SEK", "NOK", "DKK", "PLN", "INR", "KRW",
    "THB", "MYR", "PHP", "XAU", "XAG",
}
CRYPTO_QUOTES = ("USDT", "USDC", "FDUSD", "BUSD", "TUSD", "DAI", "BTC", "ETH", "BNB")


def detect_asset_class(ticker: str) -> AssetClass:
    """
    Deteksi kelas aset dari sintaks ticker.

        ANTM.JK, BBCA          -> IDX   (kode 4 huruf tanpa suffix dianggap emiten IDX)
        SOL/USDT, BTC-USD,     -> CRYPTO
        AVAXUSDT
        GBPUSD=X, EUR/USD,     -> FOREX
        USDJPY, XAUUSD
    """
    t = (ticker or "").strip().upper().replace(" ", "")
    if not t:
        return AssetClass.UNKNOWN

    if t.endswith(".JK"):
        return AssetClass.IDX
    if t.endswith("=X"):
        return AssetClass.FOREX

    for sep in ("/", "-", ":"):
        if sep in t:
            base, quote = t.split(sep, 1)
            quote = quote.split(":")[0]  # ccxt perpetual 'BTC/USDT:USDT'
            if base in FIAT_CODES and quote in FIAT_CODES:
                return AssetClass.FOREX
            if quote in CRYPTO_QUOTES or (quote == "USD" and base not in FIAT_CODES):
                return AssetClass.CRYPTO
            return AssetClass.UNKNOWN

    if len(t) == 6 and t[:3] in FIAT_CODES and t[3:] in FIAT_CODES:
        return AssetClass.FOREX
    for q in CRYPTO_QUOTES:
        if t.endswith(q) and len(t) > len(q) + 1:
            return AssetClass.CRYPTO
    if len(t) == 4 and t.isalpha():
        return AssetClass.IDX
    return AssetClass.UNKNOWN


def normalize_ticker(ticker: str, asset_class: Optional[AssetClass] = None) -> TickerInfo:
    """Konversi ticker bebas ke format yfinance / ccxt / exchange."""
    raw = (ticker or "").strip()
    t = raw.upper().replace(" ", "")
    ac = asset_class or detect_asset_class(t)

    if ac == AssetClass.IDX:
        code = t.replace(".JK", "")
        return TickerInfo(raw=raw, asset_class=ac, display=f"{code}.JK", yf_symbol=f"{code}.JK",
                          code=code, base=code, quote="IDR")

    if ac == AssetClass.FOREX:
        clean = t.replace("=X", "")
        for sep in ("/", "-", ":"):
            clean = clean.replace(sep, "")
        base, quote = clean[:3], clean[3:6]
        # Logam mulia tidak tersedia andal sebagai spot "=X" di yfinance -> gunakan futures COMEX
        metal_futures = {"XAUUSD": "GC=F", "XAGUSD": "SI=F"}
        yf_sym = metal_futures.get(f"{base}{quote}", f"{base}{quote}=X")
        return TickerInfo(raw=raw, asset_class=ac, display=f"{base}/{quote}", yf_symbol=yf_sym,
                          exchange_symbol=f"{base}{quote}", base=base, quote=quote)

    if ac == AssetClass.CRYPTO:
        base, quote = None, None
        for sep in ("/", "-"):
            if sep in t:
                base, quote = t.split(sep, 1)
                quote = quote.split(":")[0]
                break
        if base is None:
            for q in CRYPTO_QUOTES:
                if t.endswith(q):
                    base, quote = t[: -len(q)], q
                    break
        base = base or t
        quote = quote or "USDT"
        derivative_quote = "USDT" if quote in ("USD", "USDT", "BUSD", "TUSD", "DAI") else quote
        yf_quote = "USD" if quote in ("USD", "USDT", "USDC", "FDUSD", "BUSD", "TUSD", "DAI") else quote
        return TickerInfo(raw=raw, asset_class=ac, display=f"{base}/{quote}", yf_symbol=f"{base}-{yf_quote}",
                          ccxt_symbol=f"{base}/{quote}", exchange_symbol=f"{base}{derivative_quote}",
                          base=base, quote=quote)

    return TickerInfo(raw=raw, asset_class=AssetClass.UNKNOWN, display=t, yf_symbol=t)


# =============================================================================
# GLOBAL MACRO FETCHERS
# =============================================================================

@ttl_cache(TTL_MEDIUM)
def fetch_dxy() -> MetricResult:
    """US Dollar Index + posisi terhadap EMA 50 Daily."""
    try:
        sym, df = _yf_first_available(["DX-Y.NYB", "DX=F"], period="1y")
        close = df["Close"]
        ema50 = _ema(close, 50)
        last, last_ema = float(close.iloc[-1]), float(ema50.iloc[-1])
        dist_pct = (last / last_ema - 1.0) * 100.0 if last_ema else 0.0
        above = last > last_ema
        return MetricResult(
            name="DXY Index",
            value=round(last, 3),
            source=f"yfinance:{sym}",
            signal="USD_STRONG" if above else "USD_WEAK",
            bias=0.0,  # bias USD bergantung pada pair -> lihat dxy_pair_alignment()
            details={
                "ema50": round(last_ema, 3),
                "above_ema50": above,
                "distance_from_ema50_pct": round(dist_pct, 3),
                "change_1d_pct": round(_pct_change(close, 1), 3),
                "change_5d_pct": round(_pct_change(close, 5), 3),
            },
        )
    except FetchError as exc:
        return _fallback("DXY Index", "dxy", "fallback", str(exc), above_ema50=False,
                         ema50=FALLBACK_VALUES["dxy"], distance_from_ema50_pct=0.0)


@ttl_cache(TTL_MEDIUM)
def fetch_usdidr() -> MetricResult:
    """USD/IDR. Penguatan Rupiah (USD/IDR turun) = bias positif untuk ekuitas IDX."""
    try:
        sym, df = _yf_first_available(["IDR=X", "USDIDR=X"], period="6mo")
        close = df["Close"]
        ema20 = _ema(close, 20)
        last, last_ema = float(close.iloc[-1]), float(ema20.iloc[-1])
        chg5 = _pct_change(close, 5)
        chg20 = _pct_change(close, 20)

        # Skor: USD/IDR di bawah EMA20 & turun 5 hari -> Rupiah menguat
        raw_bias = 0.0
        raw_bias += 0.5 if last < last_ema else -0.5
        raw_bias += _clip(-chg5 / 1.0, -0.5, 0.5)   # 1% penguatan 5D ~ +0.5
        bias = _clip(raw_bias)
        if bias >= 0.4:
            signal = "IDR_STRENGTHENING"
        elif bias <= -0.4:
            signal = "IDR_WEAKENING"
        else:
            signal = "NEUTRAL"
        return MetricResult(
            name="USD/IDR",
            value=round(last, 2),
            source=f"yfinance:{sym}",
            signal=signal,
            bias=bias,
            details={
                "ema20": round(last_ema, 2),
                "change_1d_pct": round(_pct_change(close, 1), 3),
                "change_5d_pct": round(chg5, 3),
                "change_20d_pct": round(chg20, 3),
                "rupiah_strengthening": signal == "IDR_STRENGTHENING",
            },
        )
    except FetchError as exc:
        return _fallback("USD/IDR", "usdidr", "fallback", str(exc), rupiah_strengthening=False)


@ttl_cache(TTL_MEDIUM)
def fetch_fear_greed() -> MetricResult:
    """Crypto Fear & Greed Index (alternative.me). Contrarian: <25 LONG, >75 SHORT."""
    try:
        payload = _http_get_json(URL_FEAR_GREED, "alternative.me", params={"limit": 2, "format": "json"})
        rows = payload.get("data") or []
        if not rows:
            raise FetchError("alternative.me: data kosong")
        value = _to_float(rows[0].get("value"))
        if not np.isfinite(value):
            raise FetchError("alternative.me: nilai tidak valid")
        prev = _to_float(rows[1].get("value"), value) if len(rows) > 1 else value
        return MetricResult(
            name="Crypto Fear & Greed",
            value=value,
            source="alternative.me",
            signal=_fng_signal(value),
            bias=fear_greed_bias(value),
            details={
                "classification": rows[0].get("value_classification", ""),
                "previous": prev,
                "change": value - prev,
            },
        )
    except FetchError as exc:
        return _fallback("Crypto Fear & Greed", "fear_greed", "fallback", str(exc), classification="Neutral")


def _fng_signal(value: float) -> str:
    if value < 25:
        return "EXTREME_FEAR"
    if value < 45:
        return "FEAR"
    if value <= 55:
        return "NEUTRAL"
    if value <= 75:
        return "GREED"
    return "EXTREME_GREED"


def fear_greed_bias(value: float) -> float:
    """Contrarian: Extreme Fear (<25) -> +1 LONG, Extreme Greed (>75) -> -1 SHORT."""
    if value < 25:
        return 1.0
    if value > 75:
        return -1.0
    return _clip((50.0 - value) / 50.0)  # zona tengah: bias lemah dan linear


@ttl_cache(TTL_MEDIUM)
def fetch_btc_dominance() -> MetricResult:
    """BTC Dominance (CoinGecko) + estimasi arah 24 jam dari perubahan market cap."""
    try:
        g = _http_get_json(URL_COINGECKO_GLOBAL, "coingecko").get("data") or {}
        btc_d = _to_float((g.get("market_cap_percentage") or {}).get("btc"))
        total_chg = _to_float(g.get("market_cap_change_percentage_24h_usd"), 0.0)
        if not np.isfinite(btc_d):
            raise FetchError("coingecko: BTC.D tidak tersedia")

        delta_pp = 0.0
        try:
            sp = _http_get_json(
                URL_COINGECKO_SIMPLE,
                "coingecko",
                params={"ids": "bitcoin", "vs_currencies": "usd", "include_24hr_change": "true"},
            )
            btc_chg = _to_float((sp.get("bitcoin") or {}).get("usd_24h_change"), 0.0)
            # BTC.D_prev = BTC.D_now * (1 + r_total) / (1 + r_btc)
            prev_d = btc_d * (1 + total_chg / 100.0) / (1 + btc_chg / 100.0)
            delta_pp = btc_d - prev_d
        except FetchError as exc:
            logger.info("Arah BTC.D tidak dapat diestimasi: %s", exc)

        if delta_pp > 0.05:
            trend = "RISING"
        elif delta_pp < -0.05:
            trend = "FALLING"
        else:
            trend = "FLAT"
        return MetricResult(
            name="BTC Dominance",
            value=round(btc_d, 2),
            source="coingecko",
            signal={"RISING": "BTC_FAVORED", "FALLING": "ALT_FAVORED"}.get(trend, "NEUTRAL"),
            bias=0.0,  # bias bergantung aset (BTC vs alt) -> btc_dominance_bias()
            details={
                "trend": trend,
                "change_24h_pp": round(delta_pp, 3),
                "total_mcap_change_24h_pct": round(total_chg, 3),
                "eth_dominance": round(_to_float((g.get("market_cap_percentage") or {}).get("eth"), 0.0), 2),
            },
        )
    except FetchError as exc:
        return _fallback("BTC Dominance", "btc_dominance", "fallback", str(exc), trend="FLAT", change_24h_pp=0.0)


def btc_dominance_bias(base: str, btc_d: MetricResult) -> float:
    """BTC.D naik -> BTC difavoritkan, altcoin tertekan; BTC.D turun -> altseason."""
    trend = btc_d.details.get("trend", "FLAT")
    is_btc = (base or "").upper() in ("BTC", "WBTC")
    if trend == "RISING":
        return 1.0 if is_btc else -1.0
    if trend == "FALLING":
        return -0.4 if is_btc else 1.0
    return 0.0


@ttl_cache(TTL_MEDIUM)
def fetch_vix() -> MetricResult:
    """CBOE VIX sebagai barometer risk appetite global."""
    try:
        sym, df = _yf_first_available(["^VIX"], period="3mo")
        close = df["Close"]
        last = float(close.iloc[-1])
        signal = "LOW_VOL" if last < 16 else "HIGH_VOL" if last > 22 else "NORMAL"
        return MetricResult(
            name="VIX",
            value=round(last, 2),
            source=f"yfinance:{sym}",
            signal=signal,
            bias=_clip((20.0 - last) / 8.0),
            details={"change_5d_pct": round(_pct_change(close, 5), 2)},
        )
    except FetchError as exc:
        return _fallback("VIX", "vix", "fallback", str(exc))


def compute_global_risk_status(
    dxy: MetricResult, fear_greed: MetricResult, vix: MetricResult
) -> MetricResult:
    """
    Global Risk Status (bukan contrarian — mengukur risk appetite saat ini):
        VIX rendah, F&G > 55, DXY di bawah EMA50  -> RISK-ON
        VIX tinggi, F&G < 45, DXY di atas EMA50   -> RISK-OFF
    """
    score = 0.0
    components: Dict[str, float] = {}

    if vix.value is not None and not vix.is_fallback:
        components["vix"] = 1.0 if vix.value < 16 else -1.0 if vix.value > 22 else 0.0
    if fear_greed.value is not None and not fear_greed.is_fallback:
        v = fear_greed.value
        components["fear_greed"] = 1.0 if v > 55 else -1.0 if v < 45 else 0.0
    if not dxy.is_fallback:
        dist = dxy.details.get("distance_from_ema50_pct", 0.0)
        components["dxy"] = -1.0 if dist > 0.5 else 1.0 if dist < -0.5 else 0.0

    score = sum(components.values())
    if score >= 2:
        status = "RISK-ON"
    elif score <= -2:
        status = "RISK-OFF"
    else:
        status = "NEUTRAL"

    live_count = len(components)
    return MetricResult(
        name="Global Risk Status",
        value=score,
        source="composite",
        status=DataStatus.LIVE if live_count >= 2 else DataStatus.FALLBACK,
        signal=status,
        bias=_clip(score / 3.0),
        details={"components": components, "live_inputs": live_count},
    )


def get_macro_snapshot() -> Dict[str, MetricResult]:
    """
    Ambil seluruh metrik Top Global Command Bar secara paralel.

    Returns:
        dict dengan key: dxy, btc_dominance, fear_greed, usdidr, vix, risk_status
    """
    tasks: Dict[str, Callable[[], MetricResult]] = {
        "dxy": fetch_dxy,
        "btc_dominance": fetch_btc_dominance,
        "fear_greed": fetch_fear_greed,
        "usdidr": fetch_usdidr,
        "vix": fetch_vix,
    }
    results = _run_parallel(tasks)
    results["risk_status"] = compute_global_risk_status(results["dxy"], results["fear_greed"], results["vix"])
    return results


def _run_parallel(tasks: Dict[str, Callable[[], MetricResult]], max_workers: int = 6) -> Dict[str, MetricResult]:
    """Eksekusi fetcher secara paralel; setiap kegagalan tak terduga dibungkus fallback."""
    out: Dict[str, MetricResult] = {}
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-macro") as pool:
        futures = {key: pool.submit(fn) for key, fn in tasks.items()}
        for key, fut in futures.items():
            try:
                out[key] = fut.result(timeout=HTTP_TIMEOUT * 4)
            except Exception as exc:  # safety net: fetcher seharusnya tidak pernah melempar
                logger.exception("Fetcher '%s' gagal tak terduga", key)
                out[key] = _fallback(key, key, "fallback", f"unexpected: {exc}")
    return out


# =============================================================================
# CRYPTO: FUNDING RATE, LONG/SHORT RATIO, SQUEEZE DETECTION
# =============================================================================

FUNDING_EXTREME_POS = 0.0005    # +0.05% / 8 jam -> long sangat crowded
FUNDING_ELEVATED_POS = 0.0002   # +0.02%
FUNDING_EXTREME_NEG = -0.0003   # -0.03% -> short sangat crowded


@ttl_cache(TTL_FAST)
def fetch_funding_rate(exchange_symbol: str) -> MetricResult:
    """Funding rate perpetual futures: Binance USDⓈ-M, fallback Bybit linear."""
    sym = exchange_symbol.upper()
    errors: List[str] = []

    try:
        data = _http_get_json(URL_BINANCE_PREMIUM, "binance-futures", params={"symbol": sym})
        rate = _to_float(data.get("lastFundingRate"))
        if np.isfinite(rate):
            return _funding_result(rate, "binance-futures", sym,
                                   mark_price=_to_float(data.get("markPrice")),
                                   next_funding_time=data.get("nextFundingTime"))
        errors.append("binance: funding rate tidak valid")
    except FetchError as exc:
        errors.append(str(exc))

    try:
        data = _http_get_json(URL_BYBIT_TICKERS, "bybit", params={"category": "linear", "symbol": sym})
        rows = (data.get("result") or {}).get("list") or []
        if rows:
            rate = _to_float(rows[0].get("fundingRate"))
            if np.isfinite(rate):
                return _funding_result(rate, "bybit", sym, mark_price=_to_float(rows[0].get("markPrice")),
                                       next_funding_time=rows[0].get("nextFundingTime"))
        errors.append("bybit: simbol tidak ditemukan")
    except FetchError as exc:
        errors.append(str(exc))

    try:
        contract = _gate_contract(sym)
        data = _http_get_json(URL_GATE_CONTRACT.format(contract=contract), "gate-futures")
        rate = _to_float((data or {}).get("funding_rate"))
        if np.isfinite(rate):
            return _funding_result(rate, "gate-futures", sym, mark_price=_to_float(data.get("mark_price")),
                                   next_funding_time=data.get("funding_next_apply"))
        errors.append("gate: funding rate tidak valid")
    except FetchError as exc:
        errors.append(str(exc))

    return _fallback("Funding Rate", "funding_rate", "fallback", " | ".join(errors), symbol=sym)


def _funding_result(rate: float, source: str, symbol: str, **extra: Any) -> MetricResult:
    if rate >= FUNDING_EXTREME_POS:
        signal = "EXTREME_POSITIVE"
    elif rate >= FUNDING_ELEVATED_POS:
        signal = "ELEVATED_POSITIVE"
    elif rate <= FUNDING_EXTREME_NEG:
        signal = "EXTREME_NEGATIVE"
    elif rate < 0:
        signal = "NEGATIVE"
    else:
        signal = "NORMAL"
    # Contrarian: funding positif tinggi -> long crowded -> bias SHORT
    bias = _clip(-(rate - 0.0001) / (FUNDING_EXTREME_POS - 0.0001))
    return MetricResult(
        name="Funding Rate",
        value=rate,
        source=source,
        signal=signal,
        bias=bias,
        details={"symbol": symbol, "rate_pct": round(rate * 100, 4),
                 "annualized_pct": round(rate * 3 * 365 * 100, 2), **extra},
    )


@ttl_cache(TTL_FAST)
def fetch_long_short_ratio(exchange_symbol: str, period: str = "1h") -> MetricResult:
    """Rasio akun Long/Short global (ritel): Binance, fallback Bybit."""
    sym = exchange_symbol.upper()
    errors: List[str] = []

    try:
        rows = _http_get_json(URL_BINANCE_LSR, "binance-futures",
                              params={"symbol": sym, "period": period, "limit": 1})
        if isinstance(rows, list) and rows:
            long_pct = _to_float(rows[-1].get("longAccount")) * 100.0
            if np.isfinite(long_pct):
                return _lsr_result(long_pct, "binance-futures", sym,
                                   ratio=_to_float(rows[-1].get("longShortRatio")))
        errors.append("binance: data L/S kosong")
    except FetchError as exc:
        errors.append(str(exc))

    try:
        data = _http_get_json(URL_BYBIT_LSR, "bybit",
                              params={"category": "linear", "symbol": sym, "period": period, "limit": 1})
        rows = (data.get("result") or {}).get("list") or []
        if rows:
            long_pct = _to_float(rows[0].get("buyRatio")) * 100.0
            if np.isfinite(long_pct):
                short_pct = 100.0 - long_pct
                return _lsr_result(long_pct, "bybit", sym,
                                   ratio=round(long_pct / short_pct, 4) if short_pct else None)
        errors.append("bybit: data L/S kosong")
    except FetchError as exc:
        errors.append(str(exc))

    try:
        rows = _http_get_json(URL_GATE_STATS, "gate-futures",
                              params={"contract": _gate_contract(sym), "interval": "1h", "limit": 1})
        if isinstance(rows, list) and rows:
            ratio = _to_float(rows[-1].get("lsr_account"))      # rasio akun long/short (semua akun)
            if np.isfinite(ratio) and ratio > 0:
                return _lsr_result(ratio / (1 + ratio) * 100.0, "gate-futures", sym, ratio=round(ratio, 4))
        errors.append("gate: data L/S kosong")
    except FetchError as exc:
        errors.append(str(exc))

    return _fallback("Long/Short Ratio", "long_pct", "fallback", " | ".join(errors),
                     symbol=sym, long_pct=50.0, short_pct=50.0)


def _lsr_result(long_pct: float, source: str, symbol: str, ratio: Optional[float] = None) -> MetricResult:
    short_pct = 100.0 - long_pct
    if long_pct >= 70:
        signal = "RETAIL_EXTREME_LONG"
    elif long_pct >= 60:
        signal = "RETAIL_LONG"
    elif long_pct <= 30:
        signal = "RETAIL_EXTREME_SHORT"
    elif long_pct <= 40:
        signal = "RETAIL_SHORT"
    else:
        signal = "BALANCED"
    return MetricResult(
        name="Long/Short Ratio",
        value=round(long_pct, 2),
        source=source,
        signal=signal,
        bias=_clip((50.0 - long_pct) / 20.0),  # contrarian: 70% long -> -1
        details={"symbol": symbol, "long_pct": round(long_pct, 2), "short_pct": round(short_pct, 2),
                 "long_short_ratio": ratio},
    )


def fetch_crypto_derivatives_sentiment(exchange_symbol: str) -> MetricResult:
    """
    Gabungan Funding Rate + Long/Short Ratio dengan deteksi risiko squeeze.

        Funding ekstrem positif + ritel dominan long  -> LONG_SQUEEZE_RISK  (bias SHORT kuat)
        Funding ekstrem negatif + ritel dominan short -> SHORT_SQUEEZE_RISK (bias LONG kuat)
    """
    funding = fetch_funding_rate(exchange_symbol)
    lsr = fetch_long_short_ratio(exchange_symbol)

    rate = funding.value if funding.value is not None else FALLBACK_VALUES["funding_rate"]
    long_pct = lsr.details.get("long_pct", 50.0)

    squeeze = "NONE"
    if rate >= FUNDING_ELEVATED_POS and long_pct >= 60:
        squeeze = "LONG_SQUEEZE_RISK"
    elif rate <= FUNDING_EXTREME_NEG / 2 and long_pct <= 45:
        squeeze = "SHORT_SQUEEZE_RISK"

    # Bobot internal: funding 50%, L/S 50%; squeeze memperkuat bias
    bias = 0.5 * funding.bias + 0.5 * lsr.bias
    if squeeze == "LONG_SQUEEZE_RISK":
        bias = min(bias, -0.75)
    elif squeeze == "SHORT_SQUEEZE_RISK":
        bias = max(bias, 0.75)

    if funding.is_fallback and lsr.is_fallback:
        status = DataStatus.FALLBACK
    else:
        status = DataStatus.LIVE

    return MetricResult(
        name="Derivatives Sentiment",
        value=round(bias, 3),
        source=f"{funding.source} + {lsr.source}",
        status=status,
        signal=squeeze if squeeze != "NONE" else lsr.signal,
        bias=bias,
        details={
            "funding_rate": funding.value,
            "funding_rate_pct": funding.details.get("rate_pct"),
            "funding_signal": funding.signal,
            "funding_status": funding.status.value,
            "long_pct": long_pct,
            "short_pct": lsr.details.get("short_pct", 50.0),
            "lsr_signal": lsr.signal,
            "lsr_status": lsr.status.value,
            "squeeze_risk": squeeze,
        },
    )


# =============================================================================
# FOREX: RETAIL SENTIMENT (MYFXBOOK), COT (CFTC), DXY ALIGNMENT
# =============================================================================

class _MyfxbookClient:
    """Wrapper minimal Myfxbook Community Outlook dengan manajemen session."""

    SESSION_TTL = 3600

    def __init__(self) -> None:
        self._session_id: Optional[str] = None
        self._session_ts: float = 0.0
        self._lock = threading.Lock()

    @staticmethod
    def credentials() -> Tuple[Optional[str], Optional[str]]:
        return os.getenv("MYFXBOOK_EMAIL"), os.getenv("MYFXBOOK_PASSWORD")

    def _login(self) -> str:
        email, password = self.credentials()
        if not email or not password:
            raise FetchError("MYFXBOOK_EMAIL / MYFXBOOK_PASSWORD belum di-set")
        data = _http_get_json(URL_MYFXBOOK_LOGIN, "myfxbook", params={"email": email, "password": password})
        if data.get("error") or not data.get("session"):
            raise FetchError(f"myfxbook login gagal: {data.get('message', 'unknown')}")
        return str(data["session"])

    def _get_session(self, force: bool = False) -> str:
        with self._lock:
            expired = time.monotonic() - self._session_ts > self.SESSION_TTL
            if force or self._session_id is None or expired:
                self._session_id = self._login()
                self._session_ts = time.monotonic()
            return self._session_id

    def community_outlook(self) -> Dict[str, Dict[str, Any]]:
        for attempt in range(2):
            session_id = self._get_session(force=attempt > 0)
            data = _http_get_json(URL_MYFXBOOK_OUTLOOK, "myfxbook", params={"session": session_id})
            if not data.get("error"):
                symbols = data.get("symbols") or []
                return {str(s.get("name", "")).upper(): s for s in symbols if s.get("name")}
            logger.info("Session Myfxbook invalid, login ulang (%s)", data.get("message"))
        raise FetchError("myfxbook: community outlook gagal setelah re-login")


_MYFXBOOK = _MyfxbookClient()


@ttl_cache(600)
def _myfxbook_outlook_cached() -> Dict[str, Dict[str, Any]]:
    return _MYFXBOOK.community_outlook()


@ttl_cache(600)
def fetch_forex_retail_sentiment(pair: str) -> MetricResult:
    """
    Retail Sentiment (SSI) — Contrarian:
        Retail > 70% Long  -> bias SHORT (-1)
        Retail > 70% Short -> bias LONG  (+1)
    """
    pair = pair.upper().replace("/", "").replace("=X", "")
    try:
        outlook = _myfxbook_outlook_cached()
        row = outlook.get(pair)
        if not row:
            raise FetchError(f"myfxbook: pair {pair} tidak tersedia")
        long_pct = _to_float(row.get("longPercentage"))
        short_pct = _to_float(row.get("shortPercentage"), 100.0 - long_pct)
        if not np.isfinite(long_pct):
            raise FetchError("myfxbook: longPercentage tidak valid")

        if long_pct > 70:
            signal = "RETAIL_EXTREME_LONG"
        elif short_pct > 70:
            signal = "RETAIL_EXTREME_SHORT"
        elif long_pct > 55:
            signal = "RETAIL_LONG"
        elif short_pct > 55:
            signal = "RETAIL_SHORT"
        else:
            signal = "BALANCED"
        return MetricResult(
            name="Retail Sentiment (SSI)",
            value=round(long_pct, 1),
            source="myfxbook",
            signal=signal,
            bias=_clip((50.0 - long_pct) / 20.0),
            details={
                "pair": pair,
                "long_pct": round(long_pct, 1),
                "short_pct": round(short_pct, 1),
                "long_volume_lots": _to_float(row.get("longVolume"), 0.0),
                "short_volume_lots": _to_float(row.get("shortVolume"), 0.0),
                "avg_long_price": _to_float(row.get("avgLongPrice"), 0.0),
                "avg_short_price": _to_float(row.get("avgShortPrice"), 0.0),
            },
        )
    except FetchError as exc:
        return _fallback("Retail Sentiment (SSI)", "retail_long_pct", "fallback", str(exc),
                         pair=pair, long_pct=50.0, short_pct=50.0)


# Nama pasar CFTC (Legacy Futures-Only). Pola diakhiri " - " untuk menghindari cross-rate.
CFTC_MARKET_PATTERNS: Dict[str, List[str]] = {
    "EUR": ["EURO FX - "],
    "GBP": ["BRITISH POUND - ", "BRITISH POUND STERLING - "],
    "JPY": ["JAPANESE YEN - "],
    "CHF": ["SWISS FRANC - "],
    "CAD": ["CANADIAN DOLLAR - "],
    "AUD": ["AUSTRALIAN DOLLAR - "],
    "NZD": ["NZ DOLLAR - ", "NEW ZEALAND DOLLAR - "],
    "MXN": ["MEXICAN PESO - "],
    "USD": ["USD INDEX - ", "U.S. DOLLAR INDEX - "],
    "XAU": ["GOLD - COMMODITY EXCHANGE"],
    "XAG": ["SILVER - COMMODITY EXCHANGE"],
}


@ttl_cache(TTL_SLOW)
def fetch_cot_currency(currency: str) -> MetricResult:
    """
    COT Non-Commercial (spekulan besar / hedge fund) net positioning untuk satu mata uang.
    bias = net / (long + short), diskalakan; perubahan mingguan menambah momentum.
    """
    currency = currency.upper()
    patterns = CFTC_MARKET_PATTERNS.get(currency)
    if not patterns:
        return MetricResult(name=f"COT {currency}", value=None, source="cftc",
                            status=DataStatus.NOT_APPLICABLE,
                            details={"reason": f"{currency} tidak memiliki kontrak CFTC"})
    where = " OR ".join(f"upper(market_and_exchange_names) like '{p}%'" for p in patterns)
    params = {
        "$select": ("report_date_as_yyyy_mm_dd,market_and_exchange_names,open_interest_all,"
                    "noncomm_positions_long_all,noncomm_positions_short_all,"
                    "comm_positions_long_all,comm_positions_short_all"),
        "$where": f"({where})",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": 2,
    }
    try:
        rows = _http_get_json(URL_CFTC_LEGACY_FUT, "cftc", params=params, timeout=HTTP_TIMEOUT + 4)
        if not isinstance(rows, list) or not rows:
            raise FetchError(f"cftc: tidak ada data untuk {currency}")

        def _net(r: Dict[str, Any]) -> Tuple[float, float]:
            lg = _to_float(r.get("noncomm_positions_long_all"), 0.0)
            sh = _to_float(r.get("noncomm_positions_short_all"), 0.0)
            return lg - sh, (lg - sh) / (lg + sh) if (lg + sh) else 0.0

        net, net_pct = _net(rows[0])
        prev_net, prev_pct = _net(rows[1]) if len(rows) > 1 else (net, net_pct)
        comm_net = (_to_float(rows[0].get("comm_positions_long_all"), 0.0)
                    - _to_float(rows[0].get("comm_positions_short_all"), 0.0))
        weekly_change = net - prev_net

        bias = _clip(net_pct / 0.5) * 0.75 + _clip((net_pct - prev_pct) / 0.1) * 0.25
        signal = "NET_LONG" if net > 0 else "NET_SHORT" if net < 0 else "FLAT"
        return MetricResult(
            name=f"COT {currency}",
            value=round(net_pct * 100, 2),
            source="cftc",
            signal=signal,
            bias=bias,
            details={
                "market": rows[0].get("market_and_exchange_names"),
                "report_date": str(rows[0].get("report_date_as_yyyy_mm_dd", ""))[:10],
                "noncomm_net": net,
                "noncomm_net_pct": round(net_pct * 100, 2),
                "weekly_change": weekly_change,
                "commercial_net": comm_net,
                "open_interest": _to_float(rows[0].get("open_interest_all"), 0.0),
            },
        )
    except FetchError as exc:
        return _fallback(f"COT {currency}", "cot_net_pct", "fallback", str(exc))


def fetch_cot_positioning(base: str, quote: str) -> MetricResult:
    """Net positioning relatif sebuah pair: bias(base) − bias(quote)."""
    cot_base = fetch_cot_currency(base)
    cot_quote = fetch_cot_currency(quote)

    usable = [r for r in (cot_base, cot_quote) if r.status == DataStatus.LIVE]
    b_base = cot_base.bias if cot_base.status == DataStatus.LIVE else 0.0
    b_quote = cot_quote.bias if cot_quote.status == DataStatus.LIVE else 0.0
    bias = _clip(b_base - b_quote)

    if bias > 0.25:
        signal = f"FUNDS_FAVOR_{base}"
    elif bias < -0.25:
        signal = f"FUNDS_FAVOR_{quote}"
    else:
        signal = "NEUTRAL"
    return MetricResult(
        name="COT Net Positioning",
        value=round(bias, 3),
        source="cftc",
        status=DataStatus.LIVE if usable else DataStatus.FALLBACK,
        signal=signal,
        bias=bias,
        details={
            "base": base, "quote": quote,
            "base_net_pct": cot_base.details.get("noncomm_net_pct"),
            "quote_net_pct": cot_quote.details.get("noncomm_net_pct"),
            "base_status": cot_base.status.value, "quote_status": cot_quote.status.value,
            "report_date": cot_base.details.get("report_date") or cot_quote.details.get("report_date"),
        },
    )


def dxy_pair_alignment(base: str, quote: str, dxy: MetricResult) -> MetricResult:
    """
    DXY > EMA50 Daily: memotong probabilitas non-USD Long & mendorong USD Long.
        EURUSD (USD quote) -> bias SHORT;  USDJPY (USD base) -> bias LONG.
    Pair tanpa USD (cross) -> NOT_APPLICABLE (bias 0).
    """
    base, quote = base.upper(), quote.upper()
    if "USD" not in (base, quote):
        return MetricResult(name="DXY Alignment", value=dxy.value, source=dxy.source,
                            status=DataStatus.NOT_APPLICABLE, signal="CROSS_PAIR", bias=0.0,
                            details={"reason": "Pair tidak mengandung USD"})

    dist = float(dxy.details.get("distance_from_ema50_pct", 0.0) or 0.0)
    above = bool(dxy.details.get("above_ema50", dist > 0))
    strength = _clip(abs(dist) / 1.5, 0.35, 1.0)   # jarak 1.5% dari EMA50 = keyakinan penuh
    usd_bias = strength if above else -strength      # + = USD menguat
    bias = usd_bias if base == "USD" else -usd_bias
    return MetricResult(
        name="DXY Alignment",
        value=dxy.value,
        source=dxy.source,
        status=dxy.status,
        signal="USD_TAILWIND" if usd_bias > 0 else "USD_HEADWIND",
        bias=0.0 if dxy.is_fallback else bias,
        details={"dxy_above_ema50": above, "distance_from_ema50_pct": dist, "usd_side": "base" if base == "USD" else "quote"},
    )


# =============================================================================
# IDX: NET FOREIGN FLOW & COMMODITY CORRELATION
# =============================================================================

FOREIGN_STREAK_THRESHOLD = 3   # akumulasi > 3 hari berturut-turut


_SUMMARY_CACHE: Dict[str, Tuple[float, Any]] = {}
_SUMMARY_LOCK = threading.Lock()


def _idx_stock_summary(date_str: str) -> Dict[str, Dict[str, Any]]:
    """
    Ringkasan perdagangan seluruh saham IDX pada tanggal tertentu (YYYYMMDD).
    Single-flight (satu request per tanggal walau dipanggil banyak thread) + klien BEI bersama (idx_client:
    rate limit global & retry 429). Gagal → di-cache negatif 10 menit agar BEI tidak dibanjiri.
    """
    with _SUMMARY_LOCK:
        hit = _SUMMARY_CACHE.get(date_str)
        if hit and hit[0] > time.monotonic():
            if isinstance(hit[1], Exception):
                raise FetchError(str(hit[1]))
            return hit[1]
        try:
            import idx_client  # lokal: modul ringan tanpa dependensi QuantPulse lain
            data = idx_client.get_json(f"{URL_IDX_STOCK_SUMMARY}?length=9999&start=0&date={date_str}")
            rows = data.get("data") if isinstance(data, dict) else None
            if not rows:
                raise FetchError(f"idx.co.id: tidak ada data {date_str}")
            result = {str(r.get("StockCode", "")).upper(): r for r in rows}
            _SUMMARY_CACHE[date_str] = (time.monotonic() + TTL_SLOW, result)
            return result
        except Exception as exc:
            err = FetchError(f"idx.co.id: {exc}")
            _SUMMARY_CACHE[date_str] = (time.monotonic() + 600, err)
            raise err


def _recent_business_days(n: int) -> List[pd.Timestamp]:
    now_wib = datetime.now(JAKARTA_TZ)
    end = pd.Timestamp(now_wib.date())
    if now_wib.hour < 17:  # data hari ini belum final sebelum ~17:00 WIB
        end -= pd.Timedelta(days=1)
    days = pd.bdate_range(end=end, periods=n)
    return list(reversed(days))  # terbaru dulu


def _streak(values: List[float]) -> Tuple[int, int]:
    """Hitung streak net buy & net sell berturut-turut dari data terbaru."""
    buy = sell = 0
    for v in values:
        if v > 0 and sell == 0:
            buy += 1
        elif v < 0 and buy == 0:
            sell += 1
        else:
            break
    return buy, sell


def _foreign_flow_result(code: str, series: pd.Series, source: str, status: DataStatus,
                         extra: Optional[Dict[str, Any]] = None) -> MetricResult:
    """series: index tanggal ascending, nilai net (positif = net buy)."""
    latest_first = list(series.iloc[::-1].values)
    buy_streak, sell_streak = _streak(latest_first)
    cum5 = float(series.tail(5).sum())
    total_abs = float(series.tail(10).abs().sum()) or 1.0

    if buy_streak > FOREIGN_STREAK_THRESHOLD:
        signal, bias = "FOREIGN_ACCUMULATION", 1.0
    elif sell_streak > FOREIGN_STREAK_THRESHOLD:
        signal, bias = "FOREIGN_DISTRIBUTION", -1.0
    else:
        signal = "NET_BUY_BIAS" if cum5 > 0 else "NET_SELL_BIAS" if cum5 < 0 else "NEUTRAL"
        bias = _clip(cum5 / total_abs) * 0.6 + _clip((buy_streak - sell_streak) / 4.0) * 0.4

    if status == DataStatus.PROXY:
        bias *= 0.7  # proxy kurang andal dibanding data broker/foreign resmi

    return MetricResult(
        name="Net Foreign Flow",
        value=float(series.iloc[-1]) if len(series) else 0.0,
        source=source,
        status=status,
        signal=signal,
        bias=bias,
        details={
            "code": code,
            "consecutive_net_buy_days": buy_streak,
            "consecutive_net_sell_days": sell_streak,
            "cumulative_net_5d": cum5,
            "history": {str(k.date() if hasattr(k, "date") else k): float(v) for k, v in series.tail(10).items()},
            **(extra or {}),
        },
    )


def _foreign_flow_proxy(code: str, lookback: int) -> MetricResult:
    """
    Proxy Smart-Money Flow (jika data foreign flow resmi tidak tersedia):
    Close-Location-Value × Volume × Close -> estimasi nilai akumulasi/distribusi harian.
    """
    df = _yf_history(f"{code}.JK", period="3mo", interval="1d")
    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    clv = (((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / rng).fillna(0.0)
    flow = (clv * df["Volume"] * df["Close"]).tail(lookback)
    return _foreign_flow_result(
        code, flow, source="proxy:clv-money-flow", status=DataStatus.PROXY,
        extra={"note": "Estimasi akumulasi berbasis OHLCV, bukan data foreign flow resmi IDX."},
    )


@ttl_cache(TTL_MEDIUM)
def fetch_idx_foreign_flow(ticker: str, lookback_days: int = 10) -> MetricResult:
    """
    Net Foreign Flow emiten IDX (Smart Money Follow):
        Net Foreign Buy > 3 hari berturut-turut -> FOREIGN_ACCUMULATION (bias BUY)

    Sumber utama: IDX Trading Summary (ForeignBuy − ForeignSell, nilai Rupiah).
    Fallback: proxy CLV money flow (status PROXY), lalu nilai netral (FALLBACK).
    """
    code = ticker.upper().replace(".JK", "").strip()
    errors: List[str] = []

    # --- Sumber utama: IDX ---
    net_by_date: Dict[pd.Timestamp, float] = {}
    for day in _recent_business_days(lookback_days + 4):  # +4 hari buffer libur bursa
        if len(net_by_date) >= lookback_days:
            break
        if not _BREAKER.allow("idx.co.id"):
            errors.append("idx.co.id: circuit open")
            break
        try:
            summary = _idx_stock_summary(day.strftime("%Y%m%d"))
        except FetchError as exc:
            errors.append(str(exc))
            continue
        row = summary.get(code)
        if row is None:
            continue
        fb = _to_float(row.get("ForeignBuy"), 0.0)
        fs = _to_float(row.get("ForeignSell"), 0.0)
        close = _to_float(row.get("Close"), 0.0)
        # Data IDX dalam lembar saham -> konversi ke nilai Rupiah
        net_by_date[day] = (fb - fs) * (close if close > 0 else 1.0)

    if len(net_by_date) >= 4:
        series = pd.Series(net_by_date).sort_index()
        return _foreign_flow_result(code, series, source="idx.co.id", status=DataStatus.LIVE,
                                    extra={"unit": "IDR (net shares × close)"})

    # --- Fallback 1: proxy ---
    try:
        res = _foreign_flow_proxy(code, lookback_days)
        res.details["primary_error"] = errors[-1] if errors else "data IDX tidak cukup"
        return res
    except FetchError as exc:
        errors.append(str(exc))

    # --- Fallback 2: netral ---
    return _fallback("Net Foreign Flow", "foreign_net", "fallback", " | ".join(errors[-3:]),
                     code=code, consecutive_net_buy_days=0, consecutive_net_sell_days=0)


# Komoditas -> simbol yfinance (dicoba berurutan; simbol saham = proxy)
COMMODITY_SYMBOLS: Dict[str, List[str]] = {
    "COAL": ["MTF=F", "BTU"],        # Coal (Rotterdam) futures; fallback proxy Peabody Energy
    "OIL": ["BZ=F", "CL=F"],         # Brent, WTI
    "GOLD": ["GC=F"],
    "COPPER": ["HG=F"],
    "NICKEL": [],                    # tidak ada feed gratis yang andal
}

IDX_COMMODITY_MAP: Dict[str, str] = {
    # Batubara
    **{c: "COAL" for c in ("ADRO", "AADI", "ADMR", "PTBA", "ITMG", "BUMI", "INDY", "HRUM", "BSSR",
                           "GEMS", "DSSA", "ABMM", "TOBA", "MBAP", "KKGI", "DOID", "PTRO")},
    # Minyak & Gas
    **{c: "OIL" for c in ("MEDC", "PGAS", "ELSA", "AKRA", "ENRG", "RAJA", "ESSA", "APEX", "SURE")},
    # Emas
    **{c: "GOLD" for c in ("ANTM", "MDKA", "BRMS", "PSAB", "ARCI", "HRTA", "EMAS")},
    # Tembaga
    **{c: "COPPER" for c in ("AMMN",)},
    # Nikel
    **{c: "NICKEL" for c in ("INCO", "NCKL", "MBMA", "NIKL")},
}


@ttl_cache(TTL_MEDIUM)
def fetch_commodity_trend(commodity: str) -> MetricResult:
    """Tren komoditas: Close vs EMA20 vs EMA50 + momentum 20 hari."""
    commodity = commodity.upper()
    symbols = COMMODITY_SYMBOLS.get(commodity, [])
    if not symbols:
        return _fallback(f"Commodity {commodity}", "", "fallback",
                         f"tidak ada feed gratis untuk {commodity}", commodity=commodity, trend="UNKNOWN")
    try:
        sym, df = _yf_first_available(symbols, period="1y")
        close = df["Close"]
        ema20, ema50 = _ema(close, 20), _ema(close, 50)
        last, e20, e50 = float(close.iloc[-1]), float(ema20.iloc[-1]), float(ema50.iloc[-1])
        chg20 = _pct_change(close, 20)

        if last > e20 > e50:
            trend, base_bias = "UPTREND", 0.7
        elif last < e20 < e50:
            trend, base_bias = "DOWNTREND", -0.7
        else:
            trend, base_bias = "SIDEWAYS", 0.0
        bias = _clip(base_bias + _clip(chg20 / 10.0, -0.3, 0.3))

        is_proxy = sym != symbols[0] and not sym.endswith("=F")
        return MetricResult(
            name=f"Commodity {commodity}",
            value=round(last, 3),
            source=f"yfinance:{sym}",
            status=DataStatus.PROXY if is_proxy else DataStatus.LIVE,
            signal=trend,
            bias=bias * (0.7 if is_proxy else 1.0),
            details={"commodity": commodity, "symbol": sym, "trend": trend, "ema20": round(e20, 3),
                     "ema50": round(e50, 3), "change_20d_pct": round(chg20, 2)},
        )
    except FetchError as exc:
        return _fallback(f"Commodity {commodity}", "", "fallback", str(exc), commodity=commodity, trend="UNKNOWN")


def fetch_idx_commodity_correlation(code: str) -> MetricResult:
    """Komoditas pendorong emiten IDX; emiten non-komoditas -> NOT_APPLICABLE."""
    code = code.upper().replace(".JK", "")
    commodity = IDX_COMMODITY_MAP.get(code)
    if commodity is None:
        return MetricResult(name="Commodity Correlation", value=None, source="n/a",
                            status=DataStatus.NOT_APPLICABLE, signal="NO_COMMODITY_LINK", bias=0.0,
                            details={"code": code, "reason": "Emiten tidak terkait komoditas utama"})
    res = fetch_commodity_trend(commodity)
    res.details = {**res.details, "code": code, "linked_commodity": commodity}
    res.name = "Commodity Correlation"
    return res


def get_commodity_dashboard() -> Dict[str, MetricResult]:
    """Ringkasan tren seluruh komoditas utama (opsional untuk panel UI)."""
    return _run_parallel({c: functools.partial(fetch_commodity_trend, c)
                          for c, syms in COMMODITY_SYMBOLS.items() if syms})


# =============================================================================
# SENTIMENT CONTEXT BUILDER (DIPAKAI technical_engine.py)
# =============================================================================

def get_forex_context(info: TickerInfo) -> SentimentContext:
    base, quote = info.base or "", info.quote or ""
    results = _run_parallel({
        "retail_sentiment": lambda: fetch_forex_retail_sentiment(f"{base}{quote}"),
        "cot_positioning": lambda: fetch_cot_positioning(base, quote),
        "dxy": fetch_dxy,
    })
    components = {
        "retail_sentiment": results["retail_sentiment"],
        "cot_positioning": results["cot_positioning"],
        "dxy_alignment": dxy_pair_alignment(base, quote, results["dxy"]),
    }
    return SentimentContext(ticker=info, components=components, weights=MODIFIER_WEIGHTS[AssetClass.FOREX])


def get_crypto_context(info: TickerInfo) -> SentimentContext:
    results = _run_parallel({
        "derivatives_sentiment": lambda: fetch_crypto_derivatives_sentiment(info.exchange_symbol or "BTCUSDT"),
        "btc_dominance": fetch_btc_dominance,
        "fear_greed": fetch_fear_greed,
    })
    btc_d = results["btc_dominance"]
    btc_d_asset = MetricResult(
        name=btc_d.name, value=btc_d.value, source=btc_d.source, status=btc_d.status,
        signal=btc_d.signal,
        bias=0.0 if btc_d.is_fallback else btc_dominance_bias(info.base or "", btc_d),
        details={**btc_d.details, "asset_type": "BTC" if (info.base or "").upper() in ("BTC", "WBTC") else "ALTCOIN"},
        fetched_at=btc_d.fetched_at,
    )
    components = {
        "derivatives_sentiment": results["derivatives_sentiment"],
        "btc_dominance": btc_d_asset,
        "fear_greed": results["fear_greed"],
    }
    return SentimentContext(ticker=info, components=components, weights=MODIFIER_WEIGHTS[AssetClass.CRYPTO])


def get_idx_context(info: TickerInfo) -> SentimentContext:
    code = info.code or (info.yf_symbol or "").replace(".JK", "")
    results = _run_parallel({
        "foreign_flow": lambda: fetch_idx_foreign_flow(code),
        "usdidr": fetch_usdidr,
        "commodity": lambda: fetch_idx_commodity_correlation(code),
    })
    return SentimentContext(ticker=info, components=results, weights=MODIFIER_WEIGHTS[AssetClass.IDX])


def get_sentiment_context(ticker: str) -> SentimentContext:
    """
    Entry point utama untuk technical_engine.py.

    >>> ctx = get_sentiment_context("ANTM.JK")
    >>> ctx.components["foreign_flow"].bias, ctx.weights["foreign_flow"]
    """
    info = normalize_ticker(ticker)
    try:
        if info.asset_class == AssetClass.FOREX:
            return get_forex_context(info)
        if info.asset_class == AssetClass.CRYPTO:
            return get_crypto_context(info)
        if info.asset_class == AssetClass.IDX:
            return get_idx_context(info)
    except Exception as exc:  # safety net terakhir agar engine tidak crash
        logger.exception("Gagal membangun sentiment context untuk %s", ticker)
        return SentimentContext(
            ticker=info,
            components={"error": _fallback("Sentiment Context", "", "fallback", str(exc))},
            weights={},
        )
    return SentimentContext(
        ticker=info,
        components={"unknown": MetricResult(name="Unknown Asset", value=None, source="n/a",
                                            status=DataStatus.NOT_APPLICABLE,
                                            details={"reason": f"Kelas aset '{ticker}' tidak dikenali"})},
        weights={},
    )


__all__ = [
    "AssetClass", "DataStatus", "MetricResult", "TickerInfo", "SentimentContext",
    "MODIFIER_WEIGHTS", "FALLBACK_VALUES",
    "detect_asset_class", "normalize_ticker",
    "fetch_dxy", "fetch_usdidr", "fetch_fear_greed", "fetch_btc_dominance", "fetch_vix",
    "compute_global_risk_status", "get_macro_snapshot",
    "fetch_funding_rate", "fetch_long_short_ratio", "fetch_crypto_derivatives_sentiment",
    "fear_greed_bias", "btc_dominance_bias",
    "fetch_forex_retail_sentiment", "fetch_cot_currency", "fetch_cot_positioning", "dxy_pair_alignment",
    "fetch_idx_foreign_flow", "fetch_commodity_trend", "fetch_idx_commodity_correlation",
    "get_commodity_dashboard",
    "get_forex_context", "get_crypto_context", "get_idx_context", "get_sentiment_context",
    "clear_all_caches",
]


# =============================================================================
# SELF-TEST:  python macro_sentiment_fetcher.py
# =============================================================================

if __name__ == "__main__":
    logger.setLevel(logging.INFO)

    def _fmt(r: MetricResult) -> str:
        val = "—" if r.value is None else f"{r.value:,.4f}".rstrip("0").rstrip(".")
        return f"{r.name:<26} {val:>14}  {r.status.value:<14} {r.signal:<22} bias={r.bias:+.2f}  [{r.source}]"

    print("\n=== GLOBAL MACRO SNAPSHOT ===")
    for _r in get_macro_snapshot().values():
        print(_fmt(_r))

    for _t in ("BBCA.JK", "ANTM.JK", "BTC/USDT", "SOL/USDT", "EURUSD=X", "USDJPY=X"):
        _ctx = get_sentiment_context(_t)
        print(f"\n=== {_t}  ->  {_ctx.ticker.asset_class.value} ({_ctx.ticker.display}) ===")
        for _k, _r in _ctx.components.items():
            print(f"  [{_ctx.weights.get(_k, 0):>4.0f}] {_fmt(_r)}")
