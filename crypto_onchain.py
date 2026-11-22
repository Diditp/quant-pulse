"""
QuantPulse · crypto_onchain.py
==============================
Aliran dana & "whale" crypto dari sumber GRATIS, plus data suplai/unlock.

Per koin (Binance USDⓈ-M futures, endpoint publik, riwayat ±30 hari):
    top_ls     rasio long/short POSISI akun teratas (top trader) — proxy whale di bursa
    oi_usd     open interest (USD)
    taker      rasio volume taker beli/jual (siapa yang agresif)
    → disimpan harian di .qp_cache/onchain/BASE.csv (digabung tiap kali diambil, jadi riwayat terus bertambah
      selama aplikasi dibuka minimal sekali per 30 hari). Inilah bahan uji di pemeliharaan Januari 2027.

Pasar (berlaku untuk semua koin):
    premium    Coinbase premium BTC = harga BTC-USD Coinbase / BTCUSDT Binance − 1 (permintaan institusi AS)
    stable     total suplai stablecoin (DefiLlama) — "amunisi" baru di pasar crypto

Suplai (CoinGecko, gratis): % suplai beredar, FDV / market cap → risiko unlock struktural.
Jadwal unlock: dicatat manual (.qp_cache/unlock_notes.json) karena API jadwal yang otomatis berbayar.

UJI (pre-registered, python crypto_onchain.py TEST → .qp_cache/onchain_lab.json):
    Sinyal: premium rata-rata 7 hari (z-score 90 hari) dan pertumbuhan suplai stablecoin 30 hari.
    Target: return BTC & ETH 20 hari ke depan. Sampel tiap 5 hari.
    LOLOS bila: IC (Spearman) > 0, CI 95% block-bootstrap (blok 12 sampel ≈ 60 hari) di atas 0,
                IC > persentil 95 placebo (geser melingkar), dan IC positif di ≥2 dari 3 periode.
    Selain itu "tidak terbukti". Rasio akun top / OI / taker belum bisa diuji (riwayat API ±30 hari).

CLI:  python crypto_onchain.py PROBE | TEST | SNAPSHOT [BTC ETH SOL ...]
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("quantpulse.onchain")

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
STORE_DIR = CACHE_DIR / "onchain"
UNLOCK_FILE = CACHE_DIR / "unlock_notes.json"
LAB_FILE = CACHE_DIR / "onchain_lab.json"

FAPI = "https://fapi.binance.com/futures/data"
BYBIT_OI = "https://api.bybit.com/v5/market/open-interest"
GATE_STATS = "https://api.gateio.ws/api/v4/futures/usdt/contract_stats"
OKX_RUBIK = "https://www.okx.com/api/v5/rubik/stat"
KRAKEN_OHLC = "https://api.kraken.com/0/public/OHLC"
BITSTAMP_OHLC = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/{pid}/candles"
LLAMA_STABLE = "https://stablecoins.llama.fi/stablecoincharts/all"
COINGECKO_MARKETS = "https://api.coingecko.com/api/v3/coins/markets"
COINGECKO_SEARCH = "https://api.coingecko.com/api/v3/search"

Getter = Callable[[str, Optional[Dict[str, Any]]], Any]


def _default_get(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    import macro_sentiment_fetcher as msf   # lokal: pakai session + circuit breaker yang sama
    source = url.split("/")[2]
    return msf._http_get_json(url, source, params=params, timeout=12)


def _base(ticker: str) -> str:
    return ticker.upper().split("/")[0].split("-")[0].replace("USDT", "")


def _day(ts_ms: Any) -> str:
    return datetime.fromtimestamp(int(ts_ms) / 1000, tz=timezone.utc).date().isoformat()


# =============================================================================
# PER KOIN: AKUN TOP, OPEN INTEREST, TAKER
# =============================================================================

def fetch_futures_flow(ticker: str, get: Getter = _default_get, limit: int = 30) -> pd.DataFrame:
    """DataFrame harian (index tanggal ISO): top_ls, top_long_pct, oi_usd, taker. Kolom yang gagal = NaN.
    Tidak raise; DataFrame kosong bila semua sumber gagal."""
    sym = f"{_base(ticker)}USDT"
    cols: Dict[str, Dict[str, float]] = dict(_gate_flow(_base(ticker), get, limit))   # sumber utama: Gate.io
    tries = [] if any("top_ls" in v for v in cols.values()) else [sym]
    if tries and _base(ticker) in ("PEPE", "SHIB", "BONK", "FLOKI", "LUNC", "XEC", "SATS", "RATS"):
        tries = [f"1000{_base(ticker)}USDT", sym]
    for s in tries:
        p = {"symbol": s, "period": "1d", "limit": limit}
        try:
            for row in get(f"{FAPI}/topLongShortPositionRatio", p) or []:
                d = cols.setdefault(_day(row["timestamp"]), {})
                d["top_ls"] = float(row["longShortRatio"])
                d["top_long_pct"] = float(row["longAccount"]) * 100
        except Exception as exc:  # noqa: BLE001
            logger.info("top L/S %s gagal: %s", s, exc)
        try:
            for row in get(f"{FAPI}/openInterestHist", p) or []:
                cols.setdefault(_day(row["timestamp"]), {})["oi_usd"] = float(row["sumOpenInterestValue"])
        except Exception as exc:  # noqa: BLE001
            logger.info("OI %s gagal: %s", s, exc)
        try:
            for row in get(f"{FAPI}/takerlongshortRatio", p) or []:
                cols.setdefault(_day(row["timestamp"]), {})["taker"] = float(row["buySellRatio"])
        except Exception as exc:  # noqa: BLE001
            logger.info("taker %s gagal: %s", s, exc)
        if cols:
            break
    if not any("top_ls" in v for v in cols.values()):         # Gate & Binance gagal → OKX
        for d, v in _okx_flow(_base(ticker), get, limit).items():
            cols.setdefault(d, {}).update(v)
    if not any("oi_usd" in v for v in cols.values()):          # cadangan OI: Bybit (dalam koin × harga tidak ada)
        try:
            res = get(BYBIT_OI, {"category": "linear", "symbol": sym, "intervalTime": "1d", "limit": limit})
            for row in (res or {}).get("result", {}).get("list", []):
                cols.setdefault(_day(row["timestamp"]), {})["oi_coin"] = float(row["openInterest"])
        except Exception as exc:  # noqa: BLE001
            logger.info("OI Bybit %s gagal: %s", sym, exc)
    cols.pop(datetime.now(timezone.utc).date().isoformat(), None)   # hari berjalan belum lengkap (taker = 0)
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(cols, orient="index").sort_index()


def _ls_to_pct(r: float) -> float:
    return r / (1 + r) * 100 if r > 0 else 50.0


def _gate_flow(base: str, get: Getter, limit: int = 30) -> Dict[str, Dict[str, float]]:
    """Gate.io contract_stats: rasio long/short ukuran posisi akun top, OI USD, rasio taker."""
    out: Dict[str, Dict[str, float]] = {}
    try:
        rows = get(GATE_STATS, {"contract": f"{base}_USDT", "interval": "1d", "limit": limit}) or []
        for r in rows:
            d = out.setdefault(_day(int(r["time"]) * 1000), {"src_gate": 1.0})
            top = float(r.get("top_lsr_size") or r.get("top_lsr_account") or 0)
            if top > 0:
                d["top_ls"], d["top_long_pct"] = top, _ls_to_pct(top)
            if r.get("open_interest_usd") is not None:
                d["oi_usd"] = float(r["open_interest_usd"])
            if r.get("lsr_taker") is not None:
                d["taker"] = float(r["lsr_taker"])
    except Exception as exc:  # noqa: BLE001
        logger.info("Gate %s gagal: %s", base, exc)
    return out


def _okx_flow(base: str, get: Getter, limit: int = 30) -> Dict[str, Dict[str, float]]:
    """OKX rubik: rasio posisi top trader, OI (USD), volume taker beli/jual."""
    out: Dict[str, Dict[str, float]] = {}
    inst = {"instId": f"{base}-USDT-SWAP", "period": "1D"}
    try:
        for ts, ratio in ((get(f"{OKX_RUBIK}/contracts/long-short-position-ratio-contract-top-trader", inst)
                           or {}).get("data") or [])[:limit]:
            r = float(ratio)
            out.setdefault(_day(ts), {"src_okx": 1.0}).update(top_ls=r, top_long_pct=_ls_to_pct(r))
    except Exception as exc:  # noqa: BLE001
        logger.info("OKX top %s gagal: %s", base, exc)
    try:
        for row in ((get(f"{OKX_RUBIK}/contracts/open-interest-history", inst) or {}).get("data") or [])[:limit]:
            out.setdefault(_day(row[0]), {"src_okx": 1.0})["oi_usd"] = float(row[3])
    except Exception as exc:  # noqa: BLE001
        logger.info("OKX OI %s gagal: %s", base, exc)
    try:
        for row in ((get(f"{OKX_RUBIK}/taker-volume-contract", {**inst, "unit": "2"}) or {}).get("data")
                    or [])[:limit]:
            sell, buy = float(row[1]), float(row[2])
            if sell > 0:
                out.setdefault(_day(row[0]), {"src_okx": 1.0})["taker"] = buy / sell
    except Exception as exc:  # noqa: BLE001
        logger.info("OKX taker %s gagal: %s", base, exc)
    return out


def _store_path(base: str) -> Path:
    return STORE_DIR / f"{base.upper()}.csv"


def merge_store(base: str, new: pd.DataFrame) -> pd.DataFrame:
    """Gabungkan data baru ke riwayat disk (data baru menang untuk tanggal yang sama)."""
    path = _store_path(base)
    try:
        old = pd.read_csv(path, index_col=0)
    except (OSError, ValueError):
        old = pd.DataFrame()
    if new is None or new.empty:
        return old
    out = new.combine_first(old) if not old.empty else new
    out = out.sort_index()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path)
    except OSError as exc:
        logger.warning("simpan %s gagal: %s", path, exc)
    return out


def coin_flow(ticker: str, get: Getter = _default_get) -> pd.DataFrame:
    """Ambil 30 hari terbaru, simpan, kembalikan riwayat lengkap dari disk."""
    return merge_store(_base(ticker), fetch_futures_flow(ticker, get))


# =============================================================================
# PASAR: COINBASE PREMIUM & STABLECOIN
# =============================================================================

def fetch_coinbase_daily(product: str = "BTC-USD", days: int = 300, get: Getter = _default_get,
                         end: Optional[datetime] = None) -> pd.Series:
    """Close harian Coinbase (UTC) — maks 300 candle per permintaan, dipaginasi mundur."""
    end = end or datetime.now(timezone.utc)
    out: Dict[str, float] = {}
    remaining = days
    while remaining > 0:
        n = min(300, remaining)
        start = end - timedelta(days=n)
        rows = get(COINBASE_CANDLES.format(pid=product),
                   {"granularity": 86400, "start": start.isoformat(), "end": end.isoformat()}) or []
        for t, _lo, _hi, _op, close, _vol in rows:
            out[datetime.fromtimestamp(int(t), tz=timezone.utc).date().isoformat()] = float(close)
        if not rows:
            break
        end, remaining = start, remaining - n
    return pd.Series(out, dtype=float).sort_index()


def fetch_kraken_daily(days: int = 300, get: Getter = _default_get) -> pd.Series:
    """Close harian XBT/USD Kraken (maks ±720 hari terakhir)."""
    res = get(KRAKEN_OHLC, {"pair": "XBTUSD", "interval": 1440}) or {}
    rows = next(iter((res.get("result") or {}).values()), []) if res.get("result") else []
    rows = [r for r in rows if isinstance(r, list)]
    out = {datetime.fromtimestamp(int(r[0]), tz=timezone.utc).date().isoformat(): float(r[4]) for r in rows}
    return pd.Series(out, dtype=float).sort_index().tail(days)


def fetch_bitstamp_daily(days: int = 300, get: Getter = _default_get) -> pd.Series:
    """Close harian BTC/USD Bitstamp (maks 1000 per permintaan, dipaginasi mundur)."""
    out: Dict[str, float] = {}
    end = int(datetime.now(timezone.utc).timestamp())
    remaining = days
    while remaining > 0:
        n = min(1000, remaining)
        res = get(BITSTAMP_OHLC, {"step": 86400, "limit": n, "end": end}) or {}
        rows = (res.get("data") or {}).get("ohlc") or []
        for r in rows:
            out[datetime.fromtimestamp(int(r["timestamp"]), tz=timezone.utc).date().isoformat()] = float(r["close"])
        if not rows:
            break
        end, remaining = int(rows[0]["timestamp"]) - 86400, remaining - n
    return pd.Series(out, dtype=float).sort_index()


def fetch_usd_daily(days: int = 300, get: Getter = _default_get) -> Tuple[pd.Series, str]:
    """Harga BTC dalam USD dari bursa AS: Coinbase → Kraken → Bitstamp. (series, sumber)."""
    for name, fn in (("Coinbase", lambda: fetch_coinbase_daily("BTC-USD", days=days, get=get)),
                     ("Kraken", lambda: fetch_kraken_daily(days, get)),
                     ("Bitstamp", lambda: fetch_bitstamp_daily(days, get))):
        try:
            sr = fn()
            if len(sr) >= min(5, days):
                return sr, name
        except Exception as exc:  # noqa: BLE001
            logger.info("%s gagal: %s", name, exc)
    raise RuntimeError("semua sumber harga USD (Coinbase, Kraken, Bitstamp) gagal")


def coinbase_premium(cb_close: pd.Series, usdt_close: pd.Series) -> pd.Series:
    """Premium % harian = Coinbase USD / bursa USDT − 1 (tanggal UTC yang sama)."""
    u = usdt_close.copy()
    u.index = pd.to_datetime(u.index).tz_localize(None).normalize().strftime("%Y-%m-%d")
    j = pd.concat([cb_close.rename("cb"), u.rename("usdt")], axis=1, join="inner").dropna()
    return ((j["cb"] / j["usdt"] - 1) * 100).rename("premium")


COINGECKO_TICKERS = "https://api.coingecko.com/api/v3/coins/bitcoin/tickers"
PREMIUM_FILE = STORE_DIR / "_premium.csv"


def fetch_premium_now(get: Getter = _default_get) -> Optional[float]:
    """Premium % saat ini = BTC/USD Coinbase vs BTC/USDT Binance, lewat CoinGecko (bila bursa diblokir langsung)."""
    res = get(COINGECKO_TICKERS, {"exchange_ids": "gdax,binance", "include_exchange_logo": "false"}) or {}
    cb = bn = None
    for t in res.get("tickers") or []:
        ex = (t.get("market") or {}).get("identifier")
        if ex == "gdax" and t.get("target") == "USD":
            cb = float(t["last"])
        elif ex == "binance" and t.get("target") == "USDT":
            bn = float(t["last"])
    return (cb / bn - 1) * 100 if cb and bn else None


def premium_history(get: Getter = _default_get) -> pd.Series:
    """Simpan snapshot premium harian (CoinGecko) → riwayat untuk rata-rata 7 hari."""
    try:
        old = pd.read_csv(PREMIUM_FILE, index_col=0)["premium"]
    except (OSError, ValueError, KeyError):
        old = pd.Series(dtype=float)
    try:
        now = fetch_premium_now(get)
    except Exception as exc:  # noqa: BLE001
        logger.info("premium CoinGecko gagal: %s", exc)
        now = None
    if now is not None:
        old.loc[datetime.now(timezone.utc).date().isoformat()] = now
        try:
            PREMIUM_FILE.parent.mkdir(parents=True, exist_ok=True)
            old.sort_index().rename("premium").to_frame().to_csv(PREMIUM_FILE)
        except OSError:
            pass
    return old.sort_index().astype(float)


def fetch_stablecoin_supply(get: Getter = _default_get) -> pd.Series:
    """Total suplai stablecoin USD harian (DefiLlama)."""
    rows = get(LLAMA_STABLE, None) or []
    out = {}
    for r in rows:
        v = (r.get("totalCirculatingUSD") or {}).get("peggedUSD")
        if v:
            out[_day(int(r["date"]) * 1000)] = float(v)
    return pd.Series(out, dtype=float).sort_index()


# =============================================================================
# SUPLAI (UNLOCK STRUKTURAL) & CATATAN JADWAL UNLOCK
# =============================================================================

def fetch_supply(bases: Sequence[str], get: Getter = _default_get) -> Dict[str, Dict[str, Any]]:
    """{BASE: {circ_pct, fdv_mc, mcap, rank, id}} dari CoinGecko. Simbol ganda → kapitalisasi terbesar."""
    syms = ",".join(sorted({b.lower() for b in bases}))
    out: Dict[str, Dict[str, Any]] = {}
    try:
        rows = get(COINGECKO_MARKETS, {"vs_currency": "usd", "symbols": syms, "per_page": 250}) or []
    except Exception as exc:  # noqa: BLE001
        logger.info("CoinGecko gagal: %s", exc)
        return out
    for r in sorted(rows, key=lambda x: x.get("market_cap") or 0):
        b = str(r.get("symbol", "")).upper()
        circ, mx, tot = r.get("circulating_supply"), r.get("max_supply"), r.get("total_supply")
        cap = mx or tot
        mc, fdv = r.get("market_cap"), r.get("fully_diluted_valuation")
        out[b] = {"id": r.get("id"), "rank": r.get("market_cap_rank"), "mcap": mc,
                  "circ_pct": (circ / cap * 100) if circ and cap else None,
                  "fdv_mc": (fdv / mc) if fdv and mc else None}
    return out


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def load_unlocks(base: Optional[str] = None) -> Any:
    data = _read_json(UNLOCK_FILE, {})
    return data.get(base.upper(), []) if base else data


def add_unlock(base: str, when: date, pct_supply: float, note: str = "") -> None:
    data = _read_json(UNLOCK_FILE, {})
    data.setdefault(base.upper(), []).append({"date": when.isoformat(), "pct": float(pct_supply), "note": note})
    data[base.upper()].sort(key=lambda x: x["date"])
    UNLOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    UNLOCK_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def delete_unlock(base: str, index: int) -> None:
    data = _read_json(UNLOCK_FILE, {})
    lst = data.get(base.upper(), [])
    if 0 <= index < len(lst):
        lst.pop(index)
        UNLOCK_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def upcoming_unlocks(base: str, today: Optional[date] = None, days: int = 30) -> List[Dict[str, Any]]:
    today = today or date.today()
    return [u for u in load_unlocks(base) if 0 <= (date.fromisoformat(u["date"]) - today).days <= days]


# =============================================================================
# RINGKASAN UNTUK LAPORAN
# =============================================================================

def summarize_coin(hist: pd.DataFrame, price: Optional[pd.Series] = None) -> Dict[str, Any]:
    """Angka 7 hari dari riwayat harian koin."""
    out: Dict[str, Any] = {}
    if hist is None or hist.empty:
        return out
    h = hist.sort_index()
    if "top_ls" in h and h["top_ls"].notna().sum() >= 2:
        s = h["top_ls"].dropna()
        out["top_ls"] = float(s.iloc[-1])
        out["top_long_pct"] = float(h["top_long_pct"].dropna().iloc[-1]) if "top_long_pct" in h else None
        ref = s.iloc[-8] if len(s) >= 8 else s.iloc[0]
        out["top_ls_chg"] = float(s.iloc[-1] / ref - 1) * 100
    oi_col = "oi_usd" if "oi_usd" in h and h["oi_usd"].notna().sum() >= 2 else (
        "oi_coin" if "oi_coin" in h and h["oi_coin"].notna().sum() >= 2 else None)
    if oi_col:
        s = h[oi_col].dropna()
        ref = s.iloc[-8] if len(s) >= 8 else s.iloc[0]
        out["oi_chg"] = float(s.iloc[-1] / ref - 1) * 100
        out["oi_usd"] = float(s.iloc[-1]) if oi_col == "oi_usd" else None
    if "taker" in h and h["taker"].notna().sum() >= 1:
        out["taker7"] = float(h["taker"].dropna().tail(7).mean())
    if price is not None and len(price) >= 8:
        out["price_chg7"] = float(price.iloc[-1] / price.iloc[-8] - 1) * 100
    out["days"] = int(len(h))
    return out


def market_flow(premium: Optional[pd.Series], stable: Optional[pd.Series], premium_src: str = "Coinbase"
                ) -> Dict[str, Any]:
    out: Dict[str, Any] = {"premium_src": premium_src}
    if premium is not None and len(premium.dropna()) >= 3:
        p = premium.dropna()
        out["premium7"] = float(p.tail(7).mean())
        if len(p) >= 60:
            mu, sd = float(p.tail(90).mean()), float(p.tail(90).std())
            out["premium_z"] = (out["premium7"] - mu) / sd if sd > 0 else 0.0
    if stable is not None and len(stable.dropna()) >= 31:
        s = stable.dropna()
        out["stable_chg30"] = float(s.iloc[-1] / s.iloc[-31] - 1) * 100
        out["stable_usd"] = float(s.iloc[-1])
    return out


def load_lab() -> Dict[str, Any]:
    return _read_json(LAB_FILE, {})


# =============================================================================
# UJI
# =============================================================================

def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 10:
        return float("nan")
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def _block_boot(x: np.ndarray, y: np.ndarray, block: int = 12, n: int = 2000, seed: int = 7) -> List[float]:
    rng = np.random.default_rng(seed)
    m = len(x)
    stats = []
    for _ in range(n):
        idx = []
        while len(idx) < m:
            s = int(rng.integers(0, max(1, m - block)))
            idx.extend(range(s, min(m, s + block)))
        idx = np.array(idx[:m])
        stats.append(_spearman(x[idx], y[idx]))
    return [float(np.nanpercentile(stats, 2.5)), float(np.nanpercentile(stats, 97.5))]


def _placebo_p95(x: np.ndarray, y: np.ndarray, n: int = 500, seed: int = 11) -> float:
    rng = np.random.default_rng(seed)
    m = len(x)
    vals = [_spearman(np.roll(x, int(rng.integers(m // 10, m - m // 10))), y) for _ in range(n)]
    return float(np.nanpercentile(vals, 95))


def evaluate_signal(signal: pd.Series, close: pd.Series, horizon: int = 20, step: int = 5) -> Dict[str, Any]:
    """IC sinyal vs return `horizon` hari ke depan + aturan LOLOS (lihat docstring modul)."""
    c = close.copy()
    c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
    sig = signal.copy()
    sig.index = pd.to_datetime(sig.index).tz_localize(None).normalize()
    fwd = (c.shift(-horizon) / c - 1) * 100
    df = pd.concat([sig.rename("s"), fwd.rename("f")], axis=1, join="inner").dropna().iloc[::step]
    if len(df) < 40:
        return {"verdict": "data kurang", "n": int(len(df))}
    x, y = df["s"].to_numpy(), df["f"].to_numpy()
    ic = _spearman(x, y)
    ci = _block_boot(x, y)
    p95 = _placebo_p95(x, y)
    thirds = np.array_split(np.arange(len(df)), 3)
    eras = [_spearman(x[t], y[t]) for t in thirds]
    hi = df["s"] >= df["s"].median()
    spread = float(df.loc[hi, "f"].mean() - df.loc[~hi, "f"].mean())
    ok = ic > 0 and ci[0] > 0 and ic > p95 and sum(e > 0 for e in eras) >= 2
    return {"verdict": "LOLOS" if ok else "tidak terbukti", "ic": round(ic, 4), "ci": [round(v, 4) for v in ci],
            "placebo_p95": round(p95, 4), "eras": [round(e, 3) for e in eras], "spread_hi_lo": round(spread, 2),
            "n": int(len(df)), "from": str(df.index[0].date()), "to": str(df.index[-1].date())}


def run_lab(get: Getter = _default_get, loader: Optional[Callable[[str], pd.DataFrame]] = None,
            log: Callable[[str], None] = print) -> Dict[str, Any]:
    if loader is None:
        import backtest_engine as bt
        loader = lambda t: bt.load_history(t, "1d")[0]  # noqa: E731
    closes = {}
    for t in ("BTC/USDT", "ETH/USDT"):
        df = loader(t)
        closes[t] = df["Close"] if "Close" in df.columns else df["close"]
    out: Dict[str, Any] = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tests": {}}
    try:
        days = min(1500, len(closes["BTC/USDT"]))
        cb, src = fetch_usd_daily(days, get)
        out["premium_source"] = src
        prem = coinbase_premium(cb, closes["BTC/USDT"])
        p7 = prem.rolling(7).mean()
        z = (p7 - p7.rolling(90).mean()) / p7.rolling(90).std()
        for t, c in closes.items():
            out["tests"][f"premium_z→{t.split('/')[0]}"] = evaluate_signal(z.dropna(), c)
        log(f"Premium BTC ({src}): {len(prem)} hari")
    except Exception as exc:  # noqa: BLE001
        out["tests"]["premium"] = {"verdict": "gagal", "error": str(exc)}
        log(f"Coinbase premium gagal: {exc}")
    try:
        sc = fetch_stablecoin_supply(get)
        g30 = (sc / sc.shift(30) - 1) * 100
        for t, c in closes.items():
            out["tests"][f"stable30→{t.split('/')[0]}"] = evaluate_signal(g30.dropna(), c)
        log(f"Stablecoin: {len(sc)} hari")
    except Exception as exc:  # noqa: BLE001
        out["tests"]["stable"] = {"verdict": "gagal", "error": str(exc)}
        log(f"Stablecoin gagal: {exc}")
    LAB_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAB_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def lab_verdict(kind: str) -> Optional[str]:
    """'LOLOS' / 'tidak terbukti' / None untuk 'premium' atau 'stable' (BTC & ETH harus sama-sama LOLOS)."""
    tests = load_lab().get("tests", {})
    vs = [v.get("verdict") for k, v in tests.items() if k.startswith(kind)]
    if not vs:
        return None
    return "LOLOS" if all(v == "LOLOS" for v in vs) else "tidak terbukti"


# =============================================================================
# CLI
# =============================================================================

def _probe() -> None:
    checks = {
        "Akun top gabungan (Gate→Binance→OKX)": lambda: fetch_futures_flow("BTC/USDT", limit=3),
        "Gate.io akun top (BTC)": lambda: _gate_flow("BTC", _default_get, 3),
        "OKX akun top (BTC)": lambda: _okx_flow("BTC", _default_get, 3),
        "Coinbase BTC-USD": lambda: fetch_coinbase_daily("BTC-USD", days=5),
        "Kraken BTC-USD": lambda: fetch_kraken_daily(5),
        "Bitstamp BTC-USD": lambda: fetch_bitstamp_daily(5),
        "Premium via CoinGecko (Coinbase vs Binance)": lambda: [fetch_premium_now()],
        "DefiLlama stablecoin": lambda: fetch_stablecoin_supply().tail(3),
        "CoinGecko suplai (SOL, ARB)": lambda: fetch_supply(["SOL", "ARB"]),
    }
    lines = []
    for name, fn in checks.items():
        try:
            res = fn()
            ok = (len(res) > 0) if hasattr(res, "__len__") else bool(res)
            lines.append(f"{'OK  ' if ok else 'KOSONG'} {name}: {str(res)[:300]}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"GAGAL {name}: {exc}")
        print(lines[-1])
    try:
        out = CACHE_DIR / "onchain_probe.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}\n" + "\n".join(lines),
                       encoding="utf-8")
        print(f"Tersimpan: {out}")
    except OSError:
        pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    cmd = (sys.argv[1] if len(sys.argv) > 1 else "PROBE").upper()
    if cmd == "PROBE":
        _probe()
    elif cmd == "TEST":
        res = run_lab()
        for k, v in res["tests"].items():
            print(f"{k:22s} {v.get('verdict'):16s} IC {v.get('ic')} CI {v.get('ci')} placebo {v.get('placebo_p95')} "
                  f"periode {v.get('eras')} tinggi−rendah {v.get('spread_hi_lo')}% n={v.get('n')}")
        print(f"Tersimpan: {LAB_FILE}")
    elif cmd == "SNAPSHOT":
        coins = [c.upper() for c in sys.argv[2:]] or ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "ADA", "AVAX"]
        for c in coins:
            h = coin_flow(f"{c}/USDT")
            print(f"{c}: {len(h)} hari tersimpan")
    else:
        print(__doc__)