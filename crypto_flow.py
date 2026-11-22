"""
crypto_flow.py
==============

QuantPulse — Histori Funding Rate perpetual futures (gratis) sebagai fitur Teknikal v2 Crypto.

Funding rate = biaya yang dibayar posisi long ke short (positif) atau sebaliknya, tiap 8 jam.
Funding tinggi = long ramai (crowded) → secara teori rawan koreksi; funding negatif = short ramai.
Modul ini TIDAK memaksakan arah: model Teknikal v2 yang mempelajari apakah funding membantu, lalu diuji
out-of-sample (dengan vs tanpa funding).

Sumber (ccxt, berurutan): Binance USDⓈ-M → Bybit linear. Kontrak berawalan "1000" (PEPE, SHIB, BONK, …)
dicoba otomatis. Cache disk per koin: .qp_cache/funding/BASE.csv.gz (inkremental).

Fitur harian (tanggal UTC; funding 00:00/08:00/16:00 hari d sudah diketahui saat candle harian d ditutup):
    fr_7     rata-rata funding 7 hari terakhir (% per 8 jam)
    fr_30    rata-rata funding 30 hari terakhir
    fr_chg   fr_7 − fr_30 (funding sedang naik/turun dibanding biasanya)

Kontrak publik:
    df, src = load_funding_history("BTC/USDT", since=date(2021, 1, 1))
    feats = funding_features(df)                 # index tanggal: fr_7, fr_30, fr_chg
    extras = funding_features_for(tickers, since, progress)   # {ticker: feats}
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

import backtest_engine as bt
from macro_sentiment_fetcher import normalize_ticker

logger = logging.getLogger("quantpulse.crypto_flow")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

FUND_DIR = bt.CACHE_DIR / "funding"
# Dicoba berurutan; bursa yang tidak bisa dihubungi (diblokir jaringan) dilewati untuk koin berikutnya.
EXCHANGES: Tuple[Tuple[str, int], ...] = (
    ("binanceusdm", 1000), ("bybit", 200), ("bitget", 200), ("gate", 1000), ("mexc", 100),
    ("bingx", 1000), ("kucoinfutures", 100), ("okx", 100),
)
ARCHIVE_URL = "https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{y:04d}-{m:02d}.zip"
FUNDING_FEATURES: Tuple[Tuple[str, str], ...] = (
    ("fr_7", "Funding rate rata-rata 7 hari"),
    ("fr_30", "Funding rate rata-rata 30 hari"),
    ("fr_chg", "Perubahan funding (7h − 30h)"),
)
EIGHT_H_MS = 8 * 3600 * 1000

_clients: Dict[str, object] = {}
_clients_lock = threading.Lock()
_ex_locks: Dict[str, threading.Lock] = {name: threading.Lock() for name, _ in EXCHANGES}
_dead: Dict[str, float] = {}        # bursa yang gagal dihubungi → dilewati selama DEAD_TTL detik
DEAD_TTL = 1800


def _is_dead(name: str) -> bool:
    t = _dead.get(name)
    return t is not None and time.time() - t < DEAD_TTL


class FundingUnavailable(Exception):
    pass


def _client(name: str):
    with _clients_lock:
        if name not in _clients:
            import ccxt
            ex = getattr(ccxt, name)({"enableRateLimit": True, "timeout": 20000})
            if name == "bybit":
                try:
                    ex.options["fetchMarkets"]["types"] = ["linear"]   # cukup kontrak perpetual USDT
                except Exception:
                    pass
            ex.load_markets()
            _clients[name] = ex
        return _clients[name]


def _base(ticker: str) -> str:
    info = normalize_ticker(ticker)
    return (info.base or ticker.split("/")[0]).upper()


def _swap_symbol(ex, base: str) -> Optional[str]:
    for b in (base, f"1000{base}", f"1000000{base}"):
        sym = f"{b}/USDT:USDT"
        if sym in ex.markets:
            return sym
    return None


def _cache_path(base: str):
    return FUND_DIR / f"{base}.csv.gz"


def _read_cache(base: str) -> pd.DataFrame:
    p = _cache_path(base)
    if not p.exists():
        return pd.DataFrame(columns=["ts", "rate", "src"])
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame(columns=["ts", "rate", "src"])


def _write_cache(base: str, df: pd.DataFrame) -> None:
    try:
        FUND_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path(base).with_suffix(".tmp")
        df.sort_values("ts").to_csv(tmp, index=False, compression="gzip")
        tmp.replace(_cache_path(base))
    except Exception as exc:
        logger.warning("Cache funding %s gagal ditulis: %s", base, exc)


def _fetch_exchange(name: str, limit: int, base: str, since_ms: int) -> List[Tuple[int, float]]:
    ex = _client(name)
    sym = _swap_symbol(ex, base)
    if sym is None:
        raise FundingUnavailable(f"{name}: tidak ada kontrak perpetual {base}")
    out: List[Tuple[int, float]] = []
    cursor = since_ms
    now_ms = int(time.time() * 1000)
    with _ex_locks[name]:
        for _ in range(200):     # batas keamanan pagination
            rows = ex.fetch_funding_rate_history(sym, since=cursor, limit=limit)
            if not rows:
                break
            for r in rows:
                if r.get("timestamp") is not None and r.get("fundingRate") is not None:
                    out.append((int(r["timestamp"]), float(r["fundingRate"])))
            last = int(rows[-1]["timestamp"])
            if last <= cursor or last + EIGHT_H_MS > now_ms:
                break
            cursor = last + 1
    return out


def _is_network_error(exc: Exception) -> bool:
    try:
        import ccxt
        return isinstance(exc, (ccxt.NetworkError, ccxt.ExchangeNotAvailable))
    except Exception:
        return False


def _fetch_any_exchange(base: str, since_ms: int) -> Tuple[List[Tuple[int, float]], List[str], List[str]]:
    errors: List[str] = []
    for name, limit in EXCHANGES:
        if _is_dead(name):
            continue
        try:
            rows = _fetch_exchange(name, limit, base, since_ms)
            if rows:
                return rows, [name], errors
            errors.append(f"{name}: kosong")
        except Exception as exc:
            if _is_network_error(exc):
                _dead[name] = time.time()
                with _clients_lock:
                    _clients.pop(name, None)
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:70]}")
    return [], [], errors


def _fetch_archive(base: str, since_ms: int, until_ms: Optional[int]) -> List[Tuple[int, float]]:
    """Arsip bulanan publik Binance (data.binance.vision) — histori panjang tanpa API bursa."""
    if _is_dead("archive"):
        return []
    import io
    import zipfile
    import requests
    start = datetime.fromtimestamp(since_ms / 1000, tz=timezone.utc)
    stop = datetime.fromtimestamp((until_ms or time.time() * 1000) / 1000, tz=timezone.utc)
    months = pd.period_range(start.strftime("%Y-%m"), stop.strftime("%Y-%m"), freq="M")
    out: List[Tuple[int, float]] = []
    symbol = None
    for b in (base, f"1000{base}", f"1000000{base}"):       # cari simbol yang ada di arsip
        try:
            p = months[-2] if len(months) > 1 else months[-1]
            r = requests.head(ARCHIVE_URL.format(s=f"{b}USDT", y=p.year, m=p.month), timeout=15)
            if r.status_code == 200:
                symbol = f"{b}USDT"
                break
        except Exception as exc:
            _dead["archive"] = time.time()
            logger.info("arsip Binance tidak bisa dihubungi: %s", exc)
            return []
    if symbol is None:
        return []
    for p in months:
        try:
            r = requests.get(ARCHIVE_URL.format(s=symbol, y=p.year, m=p.month), timeout=30)
            if r.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                df = pd.read_csv(z.open(z.namelist()[0]))
            cols = {c.lower(): c for c in df.columns}
            tcol = next((cols[c] for c in cols if "time" in c), df.columns[0])
            rcol = next((cols[c] for c in cols if "rate" in c), df.columns[-1])
            out.extend(zip(pd.to_numeric(df[tcol], errors="coerce").astype("Int64").dropna().astype(int).tolist(),
                           pd.to_numeric(df[rcol], errors="coerce").tolist()))
        except Exception as exc:
            logger.info("arsip %s %s gagal: %s", symbol, p, exc)
    return [(t, r) for t, r in out if r == r and t >= since_ms]


def diagnose(base: str = "BTC") -> Dict[str, str]:
    """Cek bursa mana yang bisa dihubungi dari jaringan ini (untuk dilaporkan ke pengembang)."""
    res: Dict[str, str] = {}
    since = int(time.time() * 1000) - 3 * 86_400_000
    for name, limit in EXCHANGES:
        try:
            rows = _fetch_exchange(name, limit, base, since)
            res[name] = f"OK ({len(rows)} funding 3 hari)"
        except Exception as exc:
            res[name] = f"GAGAL {type(exc).__name__}: {str(exc)[:80]}"
    try:
        arch = _fetch_archive(base, since - 40 * 86_400_000, since - 20 * 86_400_000)
        res["data.binance.vision"] = f"OK ({len(arch)} funding)" if arch else (
            "GAGAL (tidak bisa dihubungi)" if _is_dead("archive") else "GAGAL (file tidak ditemukan)")
    except Exception as exc:
        res["data.binance.vision"] = f"GAGAL {type(exc).__name__}"
    return res


def load_funding_history(ticker: str, since: date,
                         fetcher: Optional[Callable[[str, int], Tuple[List[Tuple[int, float]], str]]] = None
                         ) -> Tuple[pd.DataFrame, str]:
    """Histori funding (ts ms UTC, rate desimal per 8 jam) sejak `since`. Cache + unduh sisanya. Raise FundingUnavailable."""
    base = _base(ticker)
    cache = _read_cache(base)
    since_ms = int(datetime(since.year, since.month, since.day, tzinfo=timezone.utc).timestamp() * 1000)
    start_ms = since_ms
    have_from = int(cache["ts"].min()) if not cache.empty else None
    if have_from is not None and have_from <= since_ms + 3 * 86_400_000:
        start_ms = int(cache["ts"].max()) + 1           # hanya bagian terbaru
    elif have_from is not None:
        start_ms = since_ms                               # perlu histori lebih lama: ambil ulang semuanya

    def _default(b: str, s_ms: int) -> Tuple[List[Tuple[int, float]], str]:
        rows, srcs, errors = _fetch_any_exchange(b, s_ms)
        earliest = min((r[0] for r in rows), default=None)
        if earliest is None or earliest > s_ms + 5 * 86_400_000:
            arch = _fetch_archive(b, s_ms, earliest)
            if arch:
                rows = arch + rows
                srcs.append("binance-archive")
            elif earliest is None:
                errors.append("arsip data.binance.vision: tidak tersedia")
        if not rows:
            raise FundingUnavailable(" | ".join(errors)[:400])
        return rows, "+".join(srcs)

    fetcher = fetcher or _default
    src = str(cache["src"].iloc[-1]) if not cache.empty else ""
    try:
        rows, src = fetcher(base, start_ms)
        if rows:
            new = pd.DataFrame(rows, columns=["ts", "rate"]).assign(src=src)
            cache = pd.concat([cache, new] if not cache.empty else [new], ignore_index=True)
            cache = cache.drop_duplicates("ts", keep="last")
            _write_cache(base, cache)
    except FundingUnavailable:
        if cache.empty:
            raise
    out = cache[cache["ts"] >= since_ms].sort_values("ts").reset_index(drop=True)
    if out.empty:
        raise FundingUnavailable(f"tidak ada data funding {base}")
    return out, src or "cache"


def funding_features(hist: pd.DataFrame) -> pd.DataFrame:
    """Fitur harian dari histori funding. Index = tanggal UTC (tz-naive), nilai dalam % per 8 jam."""
    if hist is None or hist.empty:
        return pd.DataFrame(columns=[f for f, _ in FUNDING_FEATURES])
    ts = pd.to_datetime(hist["ts"].astype("int64"), unit="ms", utc=True).dt.tz_localize(None)
    daily = pd.Series(hist["rate"].astype(float).to_numpy() * 100, index=ts).groupby(ts.dt.normalize().values).mean()
    daily.index = pd.DatetimeIndex(daily.index)
    daily = daily.asfreq("D")                            # hari tanpa data tetap NaN (tidak diisi)
    f = pd.DataFrame(index=daily.index)
    f["fr_7"] = daily.rolling(7, min_periods=5).mean()
    f["fr_30"] = daily.rolling(30, min_periods=20).mean()
    f["fr_chg"] = f["fr_7"] - f["fr_30"]
    return f


def funding_features_for(tickers: Sequence[str], since: date,
                         progress: Optional[Callable[[int, int, str], None]] = None,
                         max_workers: int = 4) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Fitur funding untuk banyak koin. Return ({ticker: fitur}, {ticker: error}). Tidak raise."""
    feats: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    def _one(t: str):
        try:
            h, _src = load_funding_history(t, since)
            return t, funding_features(h), None
        except Exception as exc:
            return t, None, f"{type(exc).__name__}: {str(exc)[:120]}"

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-fund") as pool:
        for i, (t, f, err) in enumerate(pool.map(_one, list(tickers)), start=1):
            if f is not None and not f.empty:
                feats[t] = f
            elif err:
                errors[t] = err
            if progress:
                progress(i, len(tickers), t)
    return feats, errors


__all__ = ["FUNDING_FEATURES", "FundingUnavailable", "load_funding_history", "funding_features",
           "funding_features_for"]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1].upper() == "DIAG":
        for k, v in diagnose().items():
            print(f"{k:22s} {v}")
        sys.exit(0)
    t = sys.argv[1] if len(sys.argv) > 1 else "BTC/USDT"
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    h, src = load_funding_history(t, date.today() - timedelta(days=days))
    print(f"{t}: {len(h)} funding ({src}), {pd.to_datetime(h['ts'].min(), unit='ms')} → "
          f"{pd.to_datetime(h['ts'].max(), unit='ms')}")
    print(funding_features(h).tail(5).round(4).to_string())
