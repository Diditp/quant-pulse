"""
backtest_engine.py
==================

QuantPulse — Walk-forward Backtest & Score Calibration.

Tujuan
------
"Probability Score" di screener adalah skor berbobot (heuristik). Modul ini mengukur seberapa
sering skor teknikal tertentu BENAR-BENAR menghasilkan profit di data historis, lalu menyimpan
peta kalibrasi  skor → hit-rate  yang dipakai engine secara live.

Metodologi
----------
1. Walk-forward tanpa lookahead: indikator dihitung sekali (semuanya kausal: EMA/SMA/RSI/ATR/MACD),
   lalu di setiap bar t engine hanya melihat data s.d. t (S/R, divergence, volume, HTF dari bar
   yang sudah close).
2. Di setiap bar dievaluasi skor Technical SOP (0–50) untuk LONG & SHORT — sama persis dengan
   fungsi scoring live (termasuk konfirmasi multi-timeframe). Arah dengan skor tertinggi dipilih.
3. Label hasil memakai trade plan engine: stop = k×ATR (1.2 intraday / 2.0 swing), target = RR×risk
   (default 1.5R = TP1). Bar berikutnya dipindai s.d. horizon H:
       TP tersentuh dulu → WIN (+RR) · SL tersentuh dulu → LOSS (−1R)
       Keduanya dalam bar yang sama → LOSS (konservatif)
       Tidak keduanya → TIMEOUT (dihitung bukan WIN; R = mark-to-market, dibatasi [−1, RR])
4. Kalibrasi per (kelas aset, timeframe), di-pool lintas ticker:
       bin skor 5 poin → hit-rate empiris di-shrink ke base rate (Bayesian, prior k=20).
   Kurva TIDAK dipaksa monoton: bila skor tinggi justru lebih buruk, itu ditampilkan apa adanya.
   Daya prediksi diringkas dengan AUC (0.5 = acak; >0.55 = mulai bermakna).

5. Validasi: train/test split BERDASARKAN WAKTU (70% awal train, 30% terakhir out-of-sample) dan
   expectancy dihitung NET setelah biaya round-trip (IDX 0.40%, Crypto 0.20%, Forex 0.03%).
6. Diagnosis komponen: AUC tiap langkah SOP (Trend, Value Area, Momentum, Volume) di train & test.
7. Setup Lab (setup_engine): Trend Pullback / Breakout / Range Reversal disimulasikan terpisah
   (satu posisi per setup per ticker). Verdict "EDGE TERVALIDASI" hanya bila expectancy net > 0
   di train DAN test dengan ≥30 trade per split.
8. Robustness: walk-forward 5 periode berurutan + bootstrap CI 90% + breakdown per regime (ADX).
   "EDGE ROBUST" = tervalidasi + positif di ≥60% periode valid (≥3 periode) + batas bawah CI > 0.

Keterbatasan (penting)
----------------------
* Komponen Macro/Flow (50%) TIDAK di-backtest: data sentimen historis (funding, SSI, foreign flow,
  COT mingguan) tidak tersedia gratis. Kalibrasi hanya untuk skor teknikal.
* Biaya memakai estimasi rata-rata; spread saat berita/likuiditas rendah bisa jauh lebih besar.
* Data intraday yfinance terbatas (15m: 60 hari; 1h: 730 hari).

Kontrak publik:
    report = run_backtest(PRESET_UNIVERSE["IDX"], "1d")   # -> BacktestReport (tidak raise)
    save_calibration(report.table)
    table  = get_calibration("IDX", "1d")                  # dipakai technical_engine
    table.estimate(technical_score)                        # -> dict hit-rate, expectancy, n
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import setup_engine as se
import technical_engine as te
from macro_sentiment_fetcher import AssetClass, normalize_ticker, ttl_cache

logger = logging.getLogger("quantpulse.backtest")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())


# =============================================================================
# KONFIGURASI
# =============================================================================

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
CALIBRATION_FILE = CACHE_DIR / "calibration.json"
CALIBRATION_VERSION = 3

DEFAULT_HORIZON: Dict[str, int] = {"15m": 32, "1h": 48, "4h": 30, "1d": 20}   # bar ke depan
DEFAULT_STEP: Dict[str, int] = {"15m": 2, "1h": 3, "4h": 2, "1d": 1}         # evaluasi skor tiap n bar
# Histori maksimum: 4h ≈ 2.7 tahun (crypto via ccxt; Forex/IDX dibatasi yfinance 730 hari data 1h)
HISTORY_BARS: Dict[str, int] = {"15m": 3000, "1h": 6000, "4h": 6000, "1d": 1500}

# Periode download historis yfinance (lebih panjang dari mode live)
BT_YF_MAP: Dict[str, Tuple[str, str, Optional[str]]] = {
    "15m": ("15m", "60d", None),
    "1h": ("1h", "730d", None),
    "4h": ("1h", "730d", "4h"),
    "1d": ("1d", "10y", None),
}
HTF_RESAMPLE_RULE: Dict[str, str] = {"1h": "1h", "4h": "4h", "1d": "1D"}

SCORE_MAX = te.TECH_MAX_POINTS  # 50

# Universe diperluas KHUSUS backtest (lebih banyak sampel -> verdict lebih andal). Preset screener tetap kecil.
EXTENDED_UNIVERSE: Dict[str, List[str]] = {
    "IDX": list(dict.fromkeys(te.PRESET_UNIVERSE["IDX"] + [
        "BRIS.JK", "ARTO.JK", "KLBF.JK", "INDF.JK", "SMGR.JK", "INTP.JK", "EXCL.JK", "ISAT.JK", "JSMR.JK",
        "UNTR.JK", "AKRA.JK", "ESSA.JK", "HRUM.JK", "MBMA.JK", "NCKL.JK", "MAPI.JK", "ACES.JK", "SIDO.JK",
        "TOWR.JK", "AMRT.JK"])),
    "CRYPTO": list(dict.fromkeys(te.PRESET_UNIVERSE["CRYPTO"] + [
        "TRX/USDT", "TON/USDT", "NEAR/USDT", "APT/USDT", "ARB/USDT", "OP/USDT", "ATOM/USDT", "UNI/USDT",
        "AAVE/USDT", "FIL/USDT", "INJ/USDT", "ETC/USDT", "BCH/USDT", "XLM/USDT", "HBAR/USDT", "ICP/USDT",
        "SEI/USDT", "TIA/USDT"])),
    "FOREX": list(dict.fromkeys(te.PRESET_UNIVERSE["FOREX"] + [
        "EURAUD=X", "EURCHF=X", "AUDJPY=X", "CADJPY=X", "CHFJPY=X", "GBPCHF=X", "AUDNZD=X", "NZDJPY=X",
        "GBPAUD=X", "EURCAD=X", "XAGUSD"])),
}

# Universe BESAR khusus riset IDX (±100 saham likuid lintas sektor). Daftar disusun SEBELUM melihat hasil;
# saham yang baru listing/terlalu pendek historinya otomatis dilewati oleh loader.
# Catatan: memakai saham yang likuid HARI INI → ada bias survivorship (lebih berpengaruh ke return absolut
# daripada ke urutan antar saham yang diuji Teknikal v2).
LARGE_UNIVERSE: Dict[str, List[str]] = {
    "IDX": list(dict.fromkeys(EXTENDED_UNIVERSE["IDX"] + [f"{c}.JK" for c in (
        # Bank & keuangan
        "BBTN", "BNGA", "BDMN", "BJBR", "BJTM", "PNBN", "BTPS", "NISP", "MEGA", "BBYB", "BFIN",
        # Telko & teknologi
        "MTEL", "TBIG", "EMTK", "BUKA",
        # Konsumer, ritel, agri
        "MYOR", "CMRY", "HMSP", "GGRM", "ULTJ", "ROTI", "MIDI", "MAPA", "ERAA", "JPFA", "AALI", "LSIP",
        "DSNG", "TAPG",
        # Energi & tambang
        "AADI", "INDY", "BUMI", "ELSA", "TINS", "PSAB", "BRMS", "ENRG", "RAJA", "PGEO", "CUAN", "DEWA", "DOID",
        # Properti, konstruksi, media, kesehatan, industri
        "PTPP", "ADHI", "SCMA", "MNCN", "BSDE", "CTRA", "PWON", "SMRA", "PANI", "HEAL", "MIKA", "SILO",
        "AUTO", "SRTG", "BRPT", "TPIA", "INKP", "TKIM", "ARNA", "AVIA", "SMSM", "MARK",
    )])),
    # Crypto ±75 koin likuid (Binance spot USDT). Bias survivorship lebih besar dari saham: koin yang mati
    # tidak ada di daftar. Koin yang baru listing (< ±1,2 tahun) otomatis dilewati.
    "CRYPTO": list(dict.fromkeys(EXTENDED_UNIVERSE["CRYPTO"] + [f"{c}/USDT" for c in (
        "SHIB", "PEPE", "WIF", "BONK", "FLOKI",
        "FET", "TAO", "WLD", "ONDO", "JUP", "ENA", "PYTH", "JTO", "STRK", "PENDLE",
        "STX", "IMX", "GRT", "ALGO", "VET", "SAND", "MANA", "AXS", "GALA", "APE", "CHZ",
        "CRV", "LDO", "COMP", "SNX", "1INCH", "DYDX", "RUNE", "EGLD", "THETA", "FLOW",
        "KAVA", "XTZ", "NEO", "IOTA", "ZEC", "DASH", "MINA", "ORDI", "BLUR", "GMT",
    )])),
}

# Biaya round-trip (% dari harga entry): komisi + spread + slippage tipikal
DEFAULT_COST_PCT: Dict[str, float] = {"IDX": 0.40, "CRYPTO": 0.20, "FOREX": 0.03}

COMPONENTS: Tuple[Tuple[str, str, float], ...] = (
    ("s_trend", "Trend EMA200 (+HTF)", te.TECH_WEIGHTS["trend"]),
    ("s_value", "Value Area / Location", te.TECH_WEIGHTS["value_area"]),
    ("s_momentum", "RSI / MACD Momentum", te.TECH_WEIGHTS["momentum"]),
    ("s_volume", "Volume Spike", te.TECH_WEIGHTS["volume"]),
    ("tech_score", "TOTAL Technical SOP", te.TECH_MAX_POINTS),
)


@dataclass(frozen=True)
class BacktestConfig:
    rr: float = 1.5                      # target dalam kelipatan risiko (TP1 engine = 1.5R)
    horizon: Optional[int] = None        # None -> DEFAULT_HORIZON[timeframe]
    step: Optional[int] = None           # None -> DEFAULT_STEP[timeframe]
    warmup: int = 220                    # bar pemanasan (EMA200 stabil)
    bins: int = 10                       # bin skor 0–50 (lebar 5 poin)
    prior_k: float = 20.0                # kekuatan shrinkage ke base rate
    min_samples: int = 150               # minimum sampel agar kalibrasi disimpan
    max_workers: int = 4
    test_fraction: float = 0.30          # porsi data TERAKHIR (berdasarkan waktu) sebagai out-of-sample
    cost_pct: Optional[float] = None     # None -> DEFAULT_COST_PCT[kelas aset]
    min_setup_trades: int = 30           # minimum trade per split agar verdict setup sah
    n_folds: int = 5                     # walk-forward: jumlah periode berurutan untuk uji stabilitas
    min_fold_trades: int = 10            # periode dengan trade lebih sedikit tidak dihitung
    bootstrap_iter: int = 2000           # iterasi bootstrap rentang kepercayaan expectancy
    ci_level: float = 0.90               # rentang kepercayaan 90%


DEFAULT_BT_CONFIG = BacktestConfig()


# =============================================================================
# MODEL DATA
# =============================================================================

@dataclass
class TradeSample:
    ticker: str
    time: str
    direction: str
    tech_score: float
    volume_trigger: bool
    htf_agrees: Optional[bool]
    outcome: int          # 1 = TP sebelum SL, 0 = lainnya
    exit_type: str        # TP / SL / TIMEOUT
    r_multiple: float     # R kotor
    bars_held: int
    r_net: float = 0.0    # R setelah biaya
    s_trend: float = 0.0
    s_value: float = 0.0
    s_momentum: float = 0.0
    s_volume: float = 0.0
    regime: str = "UNKNOWN"


@dataclass
class SetupTrade:
    ticker: str
    time: str
    setup: str
    direction: str
    regime: str
    outcome: int
    exit_type: str
    r_gross: float
    r_net: float
    bars_held: int


@dataclass
class CalibrationTable:
    key: str                         # "IDX|1d"
    asset_class: str
    timeframe: str
    edges: List[float]
    raw_rates: List[Optional[float]]
    rates: List[float]               # hit-rate per bin setelah shrinkage (dipakai live)
    counts: List[int]
    expectancy: List[float]          # rata-rata R per bin (di-shrink)
    base_rate: float
    base_expectancy: float
    n: int
    rr: float
    horizon: int
    breakeven: float                 # 1 / (1 + RR)
    auc: float                       # daya prediksi skor terhadap WIN (0.5 = acak)
    tickers: List[str]
    created_at: str
    auc_train: float = 0.5
    auc_test: float = 0.5
    base_expectancy_gross: float = 0.0
    cost_pct: float = 0.0
    version: int = CALIBRATION_VERSION

    def _bin(self, score: float) -> int:
        width = (self.edges[-1] - self.edges[0]) / max(len(self.edges) - 1, 1)
        idx = int((float(score) - self.edges[0]) // width) if width > 0 else 0
        return int(np.clip(idx, 0, len(self.rates) - 1))

    def estimate(self, tech_score: float) -> Dict[str, Any]:
        """Estimasi hit-rate TP-sebelum-SL untuk skor teknikal tertentu."""
        i = self._bin(tech_score)
        rate = float(self.rates[i])
        return {
            "key": self.key,
            "win_rate": round(rate, 4),
            "expectancy_r": round(float(self.expectancy[i]), 3),
            "bucket": f"{self.edges[i]:.0f}–{self.edges[i + 1]:.0f}",
            "bucket_samples": int(self.counts[i]),
            "samples": int(self.n),
            "base_rate": round(self.base_rate, 4),
            "breakeven": round(self.breakeven, 4),
            "edge": round(rate - self.breakeven, 4),
            "auc": round(self.auc, 3),
            "auc_test": round(self.auc_test, 3),
            "cost_pct": self.cost_pct,
            "rr": self.rr,
            "horizon": self.horizon,
            "created_at": self.created_at,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CalibrationTable":
        fields = CalibrationTable.__dataclass_fields__.keys()
        return CalibrationTable(**{k: d[k] for k in fields if k in d})


@dataclass
class BacktestReport:
    key: str
    asset_class: str
    timeframe: str
    samples: pd.DataFrame
    table: Optional[CalibrationTable]
    per_ticker: pd.DataFrame
    bucket_table: pd.DataFrame
    errors: Dict[str, str]
    elapsed_s: float
    config: BacktestConfig
    saved: bool = False
    notes: List[str] = field(default_factory=list)
    component_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    setup_stats: pd.DataFrame = field(default_factory=pd.DataFrame)
    setup_trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    split_time: Optional[str] = None
    cost_pct: float = 0.0
    setup_folds: pd.DataFrame = field(default_factory=pd.DataFrame)
    setup_regimes: pd.DataFrame = field(default_factory=pd.DataFrame)
    fold_edges: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.table is not None


# =============================================================================
# DATA HISTORIS
# =============================================================================

_TF_MS = {"15m": 15 * 60_000, "1h": 3_600_000, "4h": 4 * 3_600_000, "1d": 86_400_000}


def _load_ccxt_history(ticker: str, timeframe: str, bars: int) -> Tuple[pd.DataFrame, str]:
    """Paginate ccxt (Binance → Bybit → OKX) untuk histori lebih panjang dari mode live."""
    info = normalize_ticker(ticker)
    symbol = te._crypto_ccxt_symbol(info)
    tf_ms = _TF_MS[timeframe]
    errors: List[str] = []
    for name in te.CCXT_EXCHANGES:
        if not te.ccxt_alive(name):
            errors.append(f"{name}: dilewati (tidak bisa dihubungi)")
            continue
        try:
            client = te._ccxt_client(name)
            since = int(time.time() * 1000) - bars * tf_ms
            rows: List[List[float]] = []
            for _ in range(20):  # batas keamanan pagination
                chunk = client.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
                if not chunk:
                    break
                rows.extend(chunk)
                last = chunk[-1][0]
                if len(chunk) < 2 or last + tf_ms >= time.time() * 1000:
                    break
                since = last + tf_ms
            if not rows:
                raise te.DataUnavailableError("respons kosong")
            df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df = df.drop_duplicates("ts")
            df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
            return te._standardize_ohlcv(df), f"ccxt:{name}"
        except Exception as exc:
            te.ccxt_note_error(name, exc)
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:100]}")
    raise te.DataUnavailableError(" | ".join(errors))


# -----------------------------------------------------------------------------
# Cache disk histori harian (1d): pembukaan aplikasi berikutnya hanya mengunduh ±1 bulan terakhir per aset,
# bukan seluruh histori (±180 aset Skor Kekuatan). Unduh penuh lagi bila cache > 7 hari, harga lama berubah
# (penyesuaian dividen/split), atau data baru tidak menyambung. QP_HIST_CACHE=0 mematikan.
# -----------------------------------------------------------------------------
HIST_DIR = CACHE_DIR / "hist"
HIST_FRESH_S = 3600            # < 1 jam: pakai apa adanya
HIST_FULL_MAX_S = 7 * 86400    # > 7 hari sejak unduh penuh: unduh penuh lagi
HIST_OVERLAP_TOL = 0.002       # beda harga di tanggal yang tumpang-tindih > 0,2% → histori lama berubah → unduh penuh
_hist_refresh_mark = 0.0          # tombol Refresh: cache yang disimpan sebelum ini tidak dianggap segar


def mark_history_refresh() -> None:
    global _hist_refresh_mark
    _hist_refresh_mark = time.time()


def _hist_enabled() -> bool:
    return os.getenv("QP_HIST_CACHE", "1") != "0"


def _hist_path(ticker: str) -> Path:
    safe = "".join(ch if ch.isalnum() else "_" for ch in ticker.upper())
    return HIST_DIR / f"{safe}_1d.pkl"


def _hist_read(ticker: str) -> Optional[Dict[str, Any]]:
    try:
        obj = pd.read_pickle(_hist_path(ticker))
        return obj if isinstance(obj, dict) and isinstance(obj.get("df"), pd.DataFrame) else None
    except Exception:
        return None


def _hist_write(ticker: str, df: pd.DataFrame, src: str, full_ts: float) -> None:
    try:
        HIST_DIR.mkdir(parents=True, exist_ok=True)
        path = _hist_path(ticker)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        pd.to_pickle({"df": df, "src": src, "saved": time.time(), "full": full_ts}, tmp)
        os.replace(tmp, path)
    except Exception as exc:
        logger.info("cache histori %s gagal ditulis: %s", ticker, exc)


def _merge_recent(old: pd.DataFrame, new: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Sambung data baru ke cache. None bila tidak menyambung atau harga lama berubah (perlu unduh penuh)."""
    if new is None or new.empty or old.empty:
        return None
    common = old.index.intersection(new.index)
    if len(common) < 3:
        return None
    chk = common[:-2]                          # 2 bar terakhir boleh berubah (bar berjalan / koreksi)
    if len(chk):
        a = old.loc[chk, "Close"].astype(float)
        b = new.loc[chk, "Close"].astype(float)
        if float(((a - b).abs() / a.abs().replace(0, np.nan)).max()) > HIST_OVERLAP_TOL:
            return None
    out = pd.concat([old[old.index < new.index[0]], new])
    return out[~out.index.duplicated(keep="last")].sort_index()


def _fetch_recent(ticker: str, info: Any) -> Tuple[pd.DataFrame, str]:
    if info.asset_class == AssetClass.CRYPTO:
        return _load_ccxt_history(info.raw, "1d", 40)
    df = te._yf_download.__wrapped__(info.yf_symbol, "1d", "1mo", adjust=True).copy()   # type: ignore[attr-defined]
    return df, f"yfinance:{info.yf_symbol}"


@ttl_cache(1800)
def load_history(ticker: str, timeframe: str) -> Tuple[pd.DataFrame, str]:
    """OHLCV historis panjang (bar yang belum close dibuang). Cache memori 30 menit; 1d juga cache disk inkremental."""
    if timeframe != "1d" or not _hist_enabled():
        return _load_history_full(ticker, timeframe)
    info = normalize_ticker(ticker)
    cached = _hist_read(ticker)
    now = time.time()
    if cached is not None:
        age, full_age = now - float(cached.get("saved", 0)), now - float(cached.get("full", 0))
        if age < HIST_FRESH_S and float(cached.get("saved", 0)) > _hist_refresh_mark:
            return cached["df"].tail(HISTORY_BARS[timeframe]), str(cached.get("src", "cache"))
        if full_age < HIST_FULL_MAX_S:
            try:
                recent, src = _fetch_recent(ticker, info)
                merged = _merge_recent(cached["df"], recent)
                if merged is not None:
                    merged = te.drop_incomplete_bar(merged, timeframe, info.asset_class)[0].tail(HISTORY_BARS[timeframe])
                    _hist_write(ticker, merged, src, float(cached.get("full", now)))
                    return merged, src
            except Exception as exc:
                logger.info("update inkremental %s gagal (%s) — unduh penuh", ticker, exc)
    try:
        df, src = _load_history_full(ticker, timeframe)
    except te.DataUnavailableError:
        if cached is not None:                 # jaringan gagal → pakai cache lama daripada kosong
            return cached["df"].tail(HISTORY_BARS[timeframe]), str(cached.get("src", "cache")) + " (cache)"
        raise
    _hist_write(ticker, df, src, now)
    return df, src


def _load_history_full(ticker: str, timeframe: str) -> Tuple[pd.DataFrame, str]:
    """Unduh penuh (tanpa cache disk)."""
    info = normalize_ticker(ticker)
    errors: List[str] = []
    if info.asset_class == AssetClass.CRYPTO:
        try:
            df, src = _load_ccxt_history(info.raw, timeframe, HISTORY_BARS[timeframe])
            return te.drop_incomplete_bar(df, timeframe, info.asset_class)[0].tail(HISTORY_BARS[timeframe]), src
        except te.DataUnavailableError as exc:
            errors.append(f"ccxt -> {exc}")
    if info.yf_symbol:
        interval, period, rule = BT_YF_MAP[timeframe]
        try:
            df = te._yf_download(info.yf_symbol, interval, period, adjust=True).copy()   # total return
            if rule:
                df = te._resample(df, rule)
            df = te.drop_incomplete_bar(df, timeframe, info.asset_class)[0].tail(HISTORY_BARS[timeframe])
            return df, f"yfinance:{info.yf_symbol}"
        except te.DataUnavailableError as exc:
            errors.append(str(exc))
    raise te.DataUnavailableError(" || ".join(errors) or f"tidak ada sumber histori untuk {ticker}")


# =============================================================================
# WALK-FORWARD SAMPLING
# =============================================================================

def _prepare_htf(df: pd.DataFrame, timeframe: str) -> Optional[Dict[str, Any]]:
    """Resample ke timeframe lebih tinggi sekali; lookup HTF yang sudah close per bar."""
    htf_tf = te.HTF_MAP.get(timeframe)
    if not htf_tf:
        return None
    htf = te._resample(df, HTF_RESAMPLE_RULE[htf_tf])
    if len(htf) < 50:
        return None
    close = htf["Close"].astype(float)
    return {
        "tf": htf_tf,
        "close_time": (htf.index + te.TF_DURATION[htf_tf]).values,
        "close": close.values,
        "ema200": close.ewm(span=200, adjust=False, min_periods=200).mean().values,
        "ema50": close.ewm(span=50, adjust=False, min_periods=50).mean().values,
    }


def _htf_at(htf: Optional[Dict[str, Any]], bar_close: np.datetime64) -> Optional[Dict[str, Any]]:
    if htf is None:
        return None
    pos = int(np.searchsorted(htf["close_time"], bar_close, side="right")) - 1
    if pos < 49:
        return None
    use200 = pos >= 199 and np.isfinite(htf["ema200"][pos])
    ema = htf["ema200"][pos] if use200 else htf["ema50"][pos]
    c = htf["close"][pos]
    if not (np.isfinite(ema) and ema):
        return None
    return {"timeframe": htf["tf"], "trend": "UP" if c > ema else "DOWN",
            "ema_length": 200 if use200 else 50, "distance_pct": round((c / ema - 1) * 100, 2)}


def label_outcome(high: np.ndarray, low: np.ndarray, close: np.ndarray, t: int, is_long: bool,
                  entry: float, stop: float, target: float, horizon: int, rr: float) -> Tuple[int, str, float, int]:
    """Pindai bar t+1..t+H: (outcome, exit_type, R, bars_held). SL & TP di bar sama → SL (konservatif)."""
    risk = abs(entry - stop)
    for k in range(1, horizon + 1):
        i = t + k
        if is_long:
            hit_sl, hit_tp = low[i] <= stop, high[i] >= target
        else:
            hit_sl, hit_tp = high[i] >= stop, low[i] <= target
        if hit_sl:
            return 0, "SL", -1.0, k
        if hit_tp:
            return 1, "TP", rr, k
    final = close[t + horizon]
    r = ((final - entry) if is_long else (entry - final)) / risk if risk > 0 else 0.0
    return 0, "TIMEOUT", float(np.clip(r, -1.0, rr)), horizon


def _cost_pct_for(ticker: str, cfg: BacktestConfig) -> float:
    if cfg.cost_pct is not None:
        return float(cfg.cost_pct)
    return DEFAULT_COST_PCT.get(normalize_ticker(ticker).asset_class.value, 0.1)


def generate_samples(df: pd.DataFrame, ticker: str, timeframe: str,
                     cfg: BacktestConfig = DEFAULT_BT_CONFIG,
                     eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG) -> List[TradeSample]:
    """Walk-forward: skor teknikal (per komponen) di setiap bar + label hasil trade plan (kotor & net biaya)."""
    df = te._standardize_ohlcv(df)
    horizon = cfg.horizon or DEFAULT_HORIZON[timeframe]
    step = max(1, cfg.step or DEFAULT_STEP[timeframe])
    n = len(df)
    if n < cfg.warmup + horizon + 10:
        return []

    ind = te.compute_indicators(df, eng_cfg)
    attrs = dict(ind.attrs)
    htf = _prepare_htf(df, timeframe) if eng_cfg.mtf_confirmation else None
    high, low, close = (ind[c].to_numpy(dtype=float) for c in ("High", "Low", "Close"))
    bar_close_times = (ind.index + te.TF_DURATION[timeframe]).values
    stop_mult = eng_cfg.stop_atr_day if timeframe in te.INTRADAY_TIMEFRAMES else eng_cfg.stop_atr_swing
    cost_frac = _cost_pct_for(ticker, cfg) / 100.0
    regimes = se.classify_regime(ind["ADX_14"]).to_numpy()

    samples: List[TradeSample] = []
    for t in range(cfg.warmup, n - horizon, step):
        sub = ind.iloc[: t + 1]
        sub.attrs.update(attrs)
        snap = te.build_snapshot(sub)
        atr = snap["atr"]
        if not (np.isfinite(atr) and atr > 0 and np.isfinite(snap["close"])):
            continue
        levels = te.find_support_resistance(sub, eng_cfg)
        htf_info = _htf_at(htf, bar_close_times[t])

        best: Optional[Tuple[float, te.Direction, bool, List[float]]] = None
        for d in (te.Direction.LONG, te.Direction.SHORT):
            vol_step, trig = te.score_volume(sub, d, eng_cfg)
            parts = [s.points for s in (
                te.score_trend(snap, d, False, htf_info, eng_cfg.mtf_opposite_penalty),
                te.score_value_area(snap, levels, d, eng_cfg),
                te.score_momentum(sub, snap, d, eng_cfg),
                vol_step,
            )]
            pts = sum(parts)
            if best is None or pts > best[0] or (
                    pts == best[0] and d == (te.Direction.LONG if snap["close"] >= snap["ema200"] else te.Direction.SHORT)):
                best = (pts, d, trig, parts)
        assert best is not None
        score, direction, trig, parts = best
        is_long = direction == te.Direction.LONG

        entry = float(close[t])
        risk = stop_mult * atr
        stop = entry - risk if is_long else entry + risk
        target = entry + cfg.rr * risk if is_long else entry - cfg.rr * risk
        outcome, exit_type, r, bars = label_outcome(high, low, close, t, is_long, entry, stop, target,
                                                    horizon, cfg.rr)
        htf_agrees = None if htf_info is None else ((htf_info["trend"] == "UP") == is_long)
        cost_r = cost_frac * entry / risk
        samples.append(TradeSample(
            ticker=ticker, time=str(ind.index[t]), direction=direction.value, tech_score=round(float(score), 2),
            volume_trigger=bool(trig), htf_agrees=htf_agrees, outcome=outcome, exit_type=exit_type,
            r_multiple=round(r, 3), bars_held=bars, r_net=round(r - cost_r, 3),
            s_trend=parts[0], s_value=parts[1], s_momentum=parts[2], s_volume=parts[3],
            regime=str(regimes[t]),
        ))
    return samples


# =============================================================================
# SETUP LAB — simulasi trade per setup (vektor deteksi, tanpa posisi tumpang tindih)
# =============================================================================

def _htf_sign_array(htf: Optional[Dict[str, Any]], bar_close_times: np.ndarray) -> np.ndarray:
    """+1/−1/0 trend HTF yang sudah close untuk setiap bar (vektor)."""
    if htf is None:
        return np.zeros(len(bar_close_times))
    pos = np.searchsorted(htf["close_time"], bar_close_times, side="right") - 1
    sign = np.zeros(len(bar_close_times))
    ok = pos >= 49
    p = pos[ok]
    ema = np.where((p >= 199) & np.isfinite(htf["ema200"][p]), htf["ema200"][p], htf["ema50"][p])
    c = htf["close"][p]
    sign[ok] = np.where(np.isfinite(ema), np.sign(c - ema), 0)
    return sign


def simulate_setups(df: pd.DataFrame, ticker: str, timeframe: str,
                    cfg: BacktestConfig = DEFAULT_BT_CONFIG,
                    eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG) -> List[SetupTrade]:
    """
    Untuk setiap setup: entry di close bar sinyal, exit memakai aturan yang sama dengan skor teknikal.
    Satu posisi per setup per ticker (sinyal saat posisi masih terbuka diabaikan) → sampel independen.
    """
    df = te._standardize_ohlcv(df)
    horizon = cfg.horizon or DEFAULT_HORIZON[timeframe]
    n = len(df)
    if n < cfg.warmup + horizon + 10:
        return []
    ind = te.compute_indicators(df, eng_cfg)
    bar_close_times = (ind.index + te.TF_DURATION[timeframe]).values
    htf = _prepare_htf(df, timeframe) if eng_cfg.mtf_confirmation else None
    flags = se.detect_setups(ind, _htf_sign_array(htf, bar_close_times))
    high, low, close = (ind[c].to_numpy(dtype=float) for c in ("High", "Low", "Close"))
    atr = ind["ATR_14"].to_numpy(dtype=float)
    regimes = flags["REGIME"].to_numpy()
    stop_mult = eng_cfg.stop_atr_day if timeframe in te.INTRADAY_TIMEFRAMES else eng_cfg.stop_atr_swing
    cost_frac = _cost_pct_for(ticker, cfg) / 100.0

    trades: List[SetupTrade] = []
    for sid, cols in se.SETUP_COLUMNS.items():
        long_idx = set(np.flatnonzero(flags[cols["LONG"]].to_numpy()))
        short_idx = set(np.flatnonzero(flags[cols["SHORT"]].to_numpy()))
        next_free = cfg.warmup
        for t in sorted(long_idx | short_idx):
            if t < next_free or t >= n - horizon:
                continue
            if not (np.isfinite(atr[t]) and atr[t] > 0):
                continue
            is_long = t in long_idx
            entry, risk = float(close[t]), stop_mult * float(atr[t])
            stop = entry - risk if is_long else entry + risk
            target = entry + cfg.rr * risk if is_long else entry - cfg.rr * risk
            outcome, exit_type, r, bars = label_outcome(high, low, close, t, is_long, entry, stop, target,
                                                        horizon, cfg.rr)
            trades.append(SetupTrade(
                ticker=ticker, time=str(ind.index[t]), setup=sid, direction="LONG" if is_long else "SHORT",
                regime=str(regimes[t]), outcome=outcome, exit_type=exit_type, r_gross=round(r, 3),
                r_net=round(r - cost_frac * entry / risk, 3), bars_held=bars,
            ))
            next_free = t + bars + 1
    return trades


# =============================================================================
# KALIBRASI
# =============================================================================

def score_auc(scores: np.ndarray, outcomes: np.ndarray) -> float:
    """AUC (Mann–Whitney) skor vs WIN: peluang skor sampel WIN > skor sampel non-WIN. 0.5 = acak."""
    pos = outcomes == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_calibration(samples: Sequence[TradeSample], asset_class: str, timeframe: str,
                    cfg: BacktestConfig = DEFAULT_BT_CONFIG, split_time: Optional[str] = None,
                    cost_pct: float = 0.0) -> Optional[CalibrationTable]:
    if len(samples) < cfg.min_samples:
        return None
    scores = np.array([s.tech_score for s in samples], dtype=float)
    wins = np.array([s.outcome for s in samples], dtype=float)
    rs = np.array([s.r_net for s in samples], dtype=float)          # expectancy setelah biaya
    rs_gross = np.array([s.r_multiple for s in samples], dtype=float)
    edges = np.linspace(0.0, SCORE_MAX, cfg.bins + 1)
    idx = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, cfg.bins - 1)

    base = float(wins.mean())
    base_r = float(rs.mean())
    counts, raw, shrunk, exp_r = [], [], [], []
    for b in range(cfg.bins):
        m = idx == b
        nb = int(m.sum())
        wb = float(wins[m].sum())
        counts.append(nb)
        raw.append(round(wb / nb, 4) if nb else None)
        shrunk.append((wb + cfg.prior_k * base) / (nb + cfg.prior_k))
        exp_r.append(round((float(rs[m].sum()) + cfg.prior_k * base_r) / (nb + cfg.prior_k), 4))

    tickers = sorted({s.ticker for s in samples})
    times = np.array([s.time for s in samples])
    train = times < split_time if split_time else np.ones(len(samples), dtype=bool)
    return CalibrationTable(
        key=f"{asset_class}|{timeframe}", asset_class=asset_class, timeframe=timeframe,
        edges=[round(float(e), 2) for e in edges], raw_rates=raw, rates=[round(float(v), 4) for v in shrunk],
        counts=counts, expectancy=exp_r, base_rate=round(base, 4), base_expectancy=round(base_r, 4),
        n=len(samples), rr=cfg.rr, horizon=cfg.horizon or DEFAULT_HORIZON[timeframe],
        breakeven=round(1.0 / (1.0 + cfg.rr), 4), auc=round(score_auc(scores, wins), 4), tickers=tickers,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        auc_train=round(score_auc(scores[train], wins[train]), 4) if train.any() else 0.5,
        auc_test=round(score_auc(scores[~train], wins[~train]), 4) if (~train).any() else 0.5,
        base_expectancy_gross=round(float(rs_gross.mean()), 4), cost_pct=cost_pct,
    )


# =============================================================================
# PERSISTENSI (thread-safe, cache berbasis mtime)
# =============================================================================

_io_lock = threading.Lock()
_mem: Dict[str, Any] = {"mtime": None, "tables": {}, "setups": {}, "exits": {}}


def _load_payload() -> Tuple[Dict[str, CalibrationTable], Dict[str, Dict[str, Any]]]:
    """Baca file kalibrasi (cache berbasis mtime). Versi lama diabaikan."""
    with _io_lock:
        try:
            mtime = CALIBRATION_FILE.stat().st_mtime
        except OSError:
            _mem.update(mtime=None, tables={}, setups={}, exits={})
            return {}, {}
        if _mem["mtime"] == mtime:
            return dict(_mem["tables"]), dict(_mem["setups"])
        try:
            payload = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
            if payload.get("version") != CALIBRATION_VERSION:
                raise ValueError(f"versi {payload.get('version')} != {CALIBRATION_VERSION}")
            tables = {k: CalibrationTable.from_dict(v) for k, v in (payload.get("tables") or {}).items()}
            setups = dict(payload.get("setups") or {})
            exits = dict(payload.get("exits") or {})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logger.warning("File kalibrasi diabaikan (%s) — jalankan ulang backtest.", exc)
            tables, setups, exits = {}, {}, {}
        _mem.update(mtime=mtime, tables=tables, setups=setups, exits=exits)
        return dict(tables), dict(setups)


def _write_payload(tables: Dict[str, CalibrationTable], setups: Dict[str, Dict[str, Any]],
                   exits: Optional[Dict[str, Any]] = None) -> bool:
    if exits is None:
        exits = dict(_mem.get("exits") or {})  # pertahankan hasil Exit Lab yang sudah ada
    try:
        with _io_lock:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = CALIBRATION_FILE.with_suffix(".tmp")
            payload = {"version": CALIBRATION_VERSION,
                       "tables": {k: v.to_dict() for k, v in tables.items()}, "setups": setups, "exits": exits}
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            tmp.replace(CALIBRATION_FILE)
            _mem["mtime"] = None  # paksa reload
        return True
    except OSError as exc:
        logger.error("Gagal menyimpan kalibrasi: %s", exc)
        return False


def load_calibrations() -> Dict[str, CalibrationTable]:
    return _load_payload()[0]


def save_calibration(table: CalibrationTable, setup_stats: Optional[Dict[str, Any]] = None) -> bool:
    tables, setups = _load_payload()
    tables[table.key] = table
    if setup_stats is not None:
        setups[table.key] = setup_stats
    return _write_payload(tables, setups)


def delete_calibration(key: str) -> bool:
    tables, setups = _load_payload()
    if key not in tables and key not in setups:
        return False
    tables.pop(key, None)
    setups.pop(key, None)
    exits = dict(_mem.get("exits") or {})
    exits.pop(key, None)
    return _write_payload(tables, setups, exits)


def get_calibration(asset_class: str, timeframe: str) -> Optional[CalibrationTable]:
    return load_calibrations().get(f"{asset_class}|{timeframe}")


def save_exit_result(key: str, setup_id: str, result: Dict[str, Any]) -> bool:
    """Simpan konfigurasi exit terpilih (Exit Lab) untuk kelas aset|TF + setup."""
    tables, setups = _load_payload()
    exits = dict(_mem.get("exits") or {})
    exits.setdefault(key, {})[setup_id] = result
    return _write_payload(tables, setups, exits)


def get_exit_result(asset_class: str, timeframe: str, setup_id: str) -> Optional[Dict[str, Any]]:
    _load_payload()
    return (_mem.get("exits") or {}).get(f"{asset_class}|{timeframe}", {}).get(setup_id)


def get_setup_stats(asset_class: str, timeframe: str) -> Dict[str, Any]:
    """{setup_id: {verdict, n_test, hit_test, exp_test, ...}} untuk kelas aset & TF (scope ALL)."""
    return _load_payload()[1].get(f"{asset_class}|{timeframe}", {}).get("setups", {})


# =============================================================================
# ORKESTRATOR
# =============================================================================

def _summaries(samples_df: pd.DataFrame, table: Optional[CalibrationTable]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if samples_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    per_ticker = (samples_df.groupby("ticker")
                  .agg(samples=("outcome", "size"), hit_rate=("outcome", "mean"),
                       expectancy_r=("r_net", "mean"), avg_score=("tech_score", "mean"))
                  .reset_index().sort_values("expectancy_r", ascending=False))
    rows = []
    if table:
        for i in range(len(table.rates)):
            rows.append({
                "bucket": f"{table.edges[i]:.0f}–{table.edges[i + 1]:.0f}",
                "mid": (table.edges[i] + table.edges[i + 1]) / 2,
                "samples": table.counts[i],
                "raw_hit_rate": table.raw_rates[i],
                "calibrated_hit_rate": table.rates[i],
                "expectancy_r": table.expectancy[i],
            })
    return per_ticker, pd.DataFrame(rows)


def _split_time(times: Sequence[str], test_fraction: float) -> Optional[str]:
    """Batas waktu train/test: kuantil (1 − test_fraction) dari seluruh timestamp sampel."""
    if not times:
        return None
    arr = np.sort(np.array(times))
    return str(arr[min(len(arr) - 1, int(len(arr) * (1 - test_fraction)))])


def component_diagnostics(samples_df: pd.DataFrame, split_time: Optional[str]) -> pd.DataFrame:
    """AUC per komponen SOP (train vs test) + verdict."""
    if samples_df.empty:
        return pd.DataFrame()
    train = samples_df["time"] < split_time if split_time else pd.Series(True, index=samples_df.index)
    rows = []
    y = samples_df["outcome"].to_numpy()
    for col, label, weight in COMPONENTS:
        x = samples_df[col].to_numpy(dtype=float)
        a_tr = score_auc(x[train.to_numpy()], y[train.to_numpy()])
        a_te = score_auc(x[~train.to_numpy()], y[~train.to_numpy()])
        if a_te >= 0.53 and a_tr >= 0.52:
            verdict = "BERGUNA"
        elif a_te < 0.48 and a_tr < 0.49:
            verdict = "TERBALIK"
        else:
            verdict = "NOISE"
        hi = samples_df[col] >= weight * 0.7
        rows.append({
            "component": label, "key": col, "weight": weight,
            "auc_train": round(a_tr, 4), "auc_test": round(a_te, 4),
            "hit_when_high": round(float(samples_df.loc[hi, "outcome"].mean()), 4) if hi.any() else None,
            "hit_when_low": round(float(samples_df.loc[~hi, "outcome"].mean()), 4) if (~hi).any() else None,
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


def _fold_edges(times: Sequence[str], k: int) -> List[str]:
    """Batas antar periode walk-forward: kuantil waktu sampel (k periode berurutan, ukuran setara)."""
    if not times or k < 2:
        return []
    arr = np.sort(np.array(times))
    return [str(arr[min(len(arr) - 1, int(len(arr) * i / k))]) for i in range(1, k)]


def _fold_of(times: pd.Series, edges: List[str]) -> np.ndarray:
    return np.searchsorted(np.array(edges), times.to_numpy(dtype=str), side="right") if edges else \
        np.zeros(len(times), dtype=int)


def bootstrap_ci(x: np.ndarray, iters: int = 2000, level: float = 0.90, seed: int = 42) -> Tuple[float, float]:
    """Rentang kepercayaan rata-rata (bootstrap persentil). Seed tetap -> hasil reprodusibel."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(iters, len(x)), replace=True).mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def _setup_row(df: pd.DataFrame, split_time: Optional[str], cfg: BacktestConfig,
               fold_edges: Optional[List[str]] = None) -> Dict[str, Any]:
    train = df["time"] < split_time if split_time else pd.Series(True, index=df.index)
    tr, te_ = df[train], df[~train]

    def _pf(x: pd.DataFrame) -> Optional[float]:
        gains, losses = x.loc[x["r_net"] > 0, "r_net"].sum(), -x.loc[x["r_net"] < 0, "r_net"].sum()
        return round(float(gains / losses), 3) if losses > 0 else None

    row = {
        "n_train": int(len(tr)), "n_test": int(len(te_)),
        "hit_train": round(float(tr["outcome"].mean()), 4) if len(tr) else None,
        "hit_test": round(float(te_["outcome"].mean()), 4) if len(te_) else None,
        "exp_train": round(float(tr["r_net"].mean()), 4) if len(tr) else None,
        "exp_test": round(float(te_["r_net"].mean()), 4) if len(te_) else None,
        "pf_test": _pf(te_) if len(te_) else None,
    }
    if row["n_train"] < cfg.min_setup_trades or row["n_test"] < cfg.min_setup_trades:
        row["verdict"] = "SAMPEL KURANG"
    elif row["exp_train"] > 0 and row["exp_test"] > 0:
        row["verdict"] = "EDGE TERVALIDASI"
    elif row["exp_train"] > 0:
        row["verdict"] = "GAGAL OUT-OF-SAMPLE"
    else:
        row["verdict"] = "TIDAK ADA EDGE"

    # --- Robustness: walk-forward multi-periode + bootstrap CI (seluruh trade) ---
    folds = _fold_of(df["time"], fold_edges or [])
    fold_exp = [float(df.loc[folds == f, "r_net"].mean()) for f in range(cfg.n_folds)
                if int((folds == f).sum()) >= cfg.min_fold_trades]
    row["folds_valid"] = len(fold_exp)
    row["folds_positive"] = int(sum(e > 0 for e in fold_exp))
    lo, hi = bootstrap_ci(df["r_net"].to_numpy(), cfg.bootstrap_iter, cfg.ci_level)
    row["exp_all"] = round(float(df["r_net"].mean()), 4)
    row["ci_low"] = None if math.isnan(lo) else round(lo, 4)
    row["ci_high"] = None if math.isnan(hi) else round(hi, 4)
    stable = row["folds_valid"] >= 3 and row["folds_positive"] >= math.ceil(0.6 * row["folds_valid"])
    if row["verdict"] == "EDGE TERVALIDASI" and stable and (row["ci_low"] or -1) > 0:
        row["verdict"] = "EDGE ROBUST"
    return row


EMPTY_SETUP_ROW = {"n_train": 0, "n_test": 0, "hit_train": None, "hit_test": None, "exp_train": None,
                   "exp_test": None, "pf_test": None, "verdict": "SAMPEL KURANG", "folds_valid": 0,
                   "folds_positive": 0, "exp_all": None, "ci_low": None, "ci_high": None}


def setup_statistics(trades_df: pd.DataFrame, split_time: Optional[str], cfg: BacktestConfig,
                     fold_edges: Optional[List[str]] = None) -> pd.DataFrame:
    rows = []
    for sid, info in se.SETUPS.items():
        sub = trades_df[trades_df["setup"] == sid] if not trades_df.empty else trades_df
        for scope in ("ALL", "LONG", "SHORT"):
            part = sub if scope == "ALL" or sub.empty else sub[sub["direction"] == scope]
            base = {"setup_id": sid, "setup": f"{info.icon} {info.name}", "scope": scope}
            if part is None or part.empty:
                rows.append({**base, **EMPTY_SETUP_ROW})
            else:
                rows.append({**base, **_setup_row(part, split_time, cfg, fold_edges)})
    return pd.DataFrame(rows)


def setup_fold_table(trades_df: pd.DataFrame, fold_edges: List[str], first_time: Optional[str],
                     last_time: Optional[str], cfg: BacktestConfig) -> pd.DataFrame:
    """Expectancy net per setup per periode walk-forward (untuk grafik stabilitas)."""
    if trades_df.empty:
        return pd.DataFrame()
    bounds = [first_time] + list(fold_edges) + [last_time]
    folds = _fold_of(trades_df["time"], fold_edges)
    rows = []
    for sid, info in se.SETUPS.items():
        for f in range(cfg.n_folds):
            m = (trades_df["setup"] == sid).to_numpy() & (folds == f)
            n = int(m.sum())
            rows.append({
                "setup_id": sid, "setup": f"{info.icon} {info.name}", "fold": f + 1,
                "period": f"P{f + 1} {str(bounds[f])[:7]}→{str(bounds[f + 1])[:7]}",
                "n": n, "exp": round(float(trades_df.loc[m, "r_net"].mean()), 4) if n else None,
                "hit": round(float(trades_df.loc[m, "outcome"].mean()), 4) if n else None,
                "valid": n >= cfg.min_fold_trades,
            })
    return pd.DataFrame(rows)


def setup_regime_table(trades_df: pd.DataFrame, split_time: Optional[str]) -> pd.DataFrame:
    """Performa setup per regime pasar saat sinyal (seluruh periode + periode test)."""
    if trades_df.empty:
        return pd.DataFrame()
    rows = []
    for (sid, regime), part in trades_df.groupby(["setup", "regime"]):
        info = se.SETUPS.get(sid)
        test = part[part["time"] >= split_time] if split_time else part.iloc[0:0]
        rows.append({
            "setup_id": sid, "setup": f"{info.icon} {info.name}" if info else sid, "regime": regime,
            "n": int(len(part)), "hit": round(float(part["outcome"].mean()), 4),
            "exp": round(float(part["r_net"].mean()), 4),
            "n_test": int(len(test)), "exp_test": round(float(test["r_net"].mean()), 4) if len(test) else None,
        })
    order = {"TRENDING": 0, "TRANSITION": 1, "RANGING": 2, "UNKNOWN": 3}
    out = pd.DataFrame(rows)
    return out.sort_values(["setup_id", "regime"], key=lambda c: c.map(order) if c.name == "regime" else c)


def run_backtest(tickers: Sequence[str], timeframe: str, cfg: BacktestConfig = DEFAULT_BT_CONFIG,
                 eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG,
                 progress: Optional[Callable[[int, int, str], None]] = None,
                 loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None,
                 save: bool = True) -> BacktestReport:
    """
    Backtest walk-forward untuk satu kelas aset & timeframe, lalu fit (dan simpan) kalibrasi.
    Tidak pernah melempar exception. `loader` opsional untuk testing.
    """
    started = time.time()
    tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    classes = {normalize_ticker(t).asset_class.value for t in tickers}
    asset_class = classes.pop() if len(classes) == 1 else "MIXED"
    key = f"{asset_class}|{timeframe}"
    loader = loader or load_history
    errors: Dict[str, str] = {}
    notes: List[str] = []
    all_samples: List[TradeSample] = []
    all_trades: List[SetupTrade] = []

    if timeframe not in te.TIMEFRAMES:
        errors["*"] = f"Timeframe tidak didukung: {timeframe}"
    elif asset_class == "MIXED":
        errors["*"] = "Semua ticker harus berasal dari satu kelas aset (IDX / CRYPTO / FOREX)."
    else:
        def _one(t: str) -> Tuple[str, List[TradeSample], List[SetupTrade], Optional[str]]:
            try:
                df, _src = loader(t, timeframe)
                return (t, generate_samples(df, t, timeframe, cfg, eng_cfg),
                        simulate_setups(df, t, timeframe, cfg, eng_cfg), None)
            except Exception as exc:
                return t, [], [], f"{type(exc).__name__}: {str(exc)[:160]}"

        with ThreadPoolExecutor(max_workers=cfg.max_workers, thread_name_prefix="qp-bt") as pool:
            futures = [pool.submit(_one, t) for t in tickers]
            for i, fut in enumerate(futures, start=1):
                t, samples, trades, err = fut.result()
                if err:
                    errors[t] = err
                elif not samples:
                    errors[t] = "Histori terlalu pendek untuk backtest."
                all_samples.extend(samples)
                all_trades.extend(trades)
                if progress:
                    try:
                        progress(i, len(tickers), t)
                    except Exception:
                        pass

    samples_df = pd.DataFrame([asdict(s) for s in all_samples])
    trades_df = pd.DataFrame([asdict(t) for t in all_trades])
    split = _split_time([s.time for s in all_samples], cfg.test_fraction)
    cost = float(cfg.cost_pct) if cfg.cost_pct is not None else DEFAULT_COST_PCT.get(asset_class, 0.1)

    table = fit_calibration(all_samples, asset_class, timeframe, cfg, split, cost) if all_samples else None
    if all_samples and table is None:
        notes.append(f"Sampel hanya {len(all_samples)} (< {cfg.min_samples}) — kalibrasi tidak disimpan.")
    comp = component_diagnostics(samples_df, split)
    sample_times = [s.time for s in all_samples]
    edges = _fold_edges(sample_times, cfg.n_folds)
    setup_df = setup_statistics(trades_df, split, cfg, edges)
    fold_df = setup_fold_table(trades_df, edges, min(sample_times) if sample_times else None,
                               max(sample_times) if sample_times else None, cfg)
    regime_df = setup_regime_table(trades_df, split)
    by_regime: Dict[str, Dict[str, Any]] = {}
    for r in regime_df.to_dict("records") if not regime_df.empty else []:
        by_regime.setdefault(r["setup_id"], {})[r["regime"]] = {"n": r["n"], "exp": r["exp"], "hit": r["hit"]}
    setup_store = {
        "split_time": split, "cost_pct": cost, "fold_edges": edges,
        "setups": {r["setup_id"]: {**{k: r[k] for k in ("verdict", "n_train", "n_test", "hit_train", "hit_test",
                                                           "exp_train", "exp_test", "pf_test", "folds_valid",
                                                           "folds_positive", "exp_all", "ci_low", "ci_high")},
                                   "by_regime": by_regime.get(r["setup_id"], {})}
                   for r in setup_df.to_dict("records") if r["scope"] == "ALL"},
        "by_direction": {f"{r['setup_id']}_{r['scope']}": {"verdict": r["verdict"], "n_test": r["n_test"],
                                                          "exp_test": r["exp_test"], "hit_test": r["hit_test"]}
                         for r in setup_df.to_dict("records") if r["scope"] != "ALL"},
    }
    saved = bool(table and save and save_calibration(table, setup_store))
    notes.append(f"Train/test split berdasarkan waktu: {int((1 - cfg.test_fraction) * 100)}% awal untuk "
                 f"train, {int(cfg.test_fraction * 100)}% terakhir (≥ {str(split)[:10]}) sebagai out-of-sample.")
    notes.append(f"Expectancy sudah dikurangi biaya round-trip {cost:.2f}% (komisi + spread + slippage).")
    notes.append(f"Stabilitas: {cfg.n_folds} periode walk-forward berurutan; CI {int(cfg.ci_level * 100)}% dari "
                 f"bootstrap {cfg.bootstrap_iter}×. EDGE ROBUST = tervalidasi + positif di ≥60% periode + CI bawah > 0.")
    notes.append("Hanya komponen teknikal yang di-backtest; Macro/Flow tidak memiliki data historis.")
    per_ticker, bucket_table = _summaries(samples_df, table)
    return BacktestReport(key=key, asset_class=asset_class, timeframe=timeframe, samples=samples_df,
                          table=table, per_ticker=per_ticker, bucket_table=bucket_table, errors=errors,
                          elapsed_s=round(time.time() - started, 1), config=cfg, saved=saved, notes=notes,
                          component_stats=comp, setup_stats=setup_df, setup_trades=trades_df,
                          split_time=split, cost_pct=cost, setup_folds=fold_df, setup_regimes=regime_df,
                          fold_edges=edges)


__all__ = [
    "BacktestConfig", "DEFAULT_BT_CONFIG", "DEFAULT_HORIZON", "DEFAULT_COST_PCT", "EXTENDED_UNIVERSE", "TradeSample", "SetupTrade",
    "CalibrationTable", "BacktestReport", "load_history", "generate_samples", "simulate_setups", "label_outcome",
    "fit_calibration", "score_auc", "component_diagnostics", "setup_statistics", "setup_fold_table",
    "setup_regime_table", "bootstrap_ci",
    "load_calibrations", "save_calibration", "delete_calibration", "get_calibration", "get_setup_stats",
    "save_exit_result", "get_exit_result",
    "run_backtest",
]


# =============================================================================
# CLI:  python backtest_engine.py IDX 1d
# =============================================================================

if __name__ == "__main__":
    import sys

    _cls = (sys.argv[1] if len(sys.argv) > 1 else "IDX").upper()
    _tf = sys.argv[2] if len(sys.argv) > 2 else "1d"
    _tickers = te.PRESET_UNIVERSE.get(_cls, [])
    print(f"Backtest {_cls} {_tf} · {len(_tickers)} ticker …")
    _rep = run_backtest(_tickers, _tf, progress=lambda d, n, t: print(f"  [{d}/{n}] {t}"))
    print(f"\nSelesai {_rep.elapsed_s}s · sampel {len(_rep.samples)} · disimpan: {_rep.saved}")
    for _t, _e in _rep.errors.items():
        print(f"  ERROR {_t}: {_e}")
    if _rep.table:
        _tb = _rep.table
        print(f"Base hit-rate {_tb.base_rate:.1%} · breakeven {_tb.breakeven:.1%} · "
              f"expectancy {_tb.base_expectancy:+.3f}R · AUC {_tb.auc:.3f}")
        print(_rep.bucket_table.to_string(index=False))
        print("\nDiagnosis komponen:")
        print(_rep.component_stats.to_string(index=False))
        print("\nSetup Lab:")
        print(_rep.setup_stats[_rep.setup_stats["scope"] == "ALL"].to_string(index=False))
