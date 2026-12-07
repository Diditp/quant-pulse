"""
idx_flow.py
===========

QuantPulse — Histori Net Foreign Flow saham IDX dari Ringkasan Saham BEI (gratis).

Sumber: https://www.idx.co.id/primary/TradingSummary/GetStockSummary?length=9999&start=0&date=YYYYMMDD
        → satu request = SEMUA saham untuk satu hari (ForeignBuy/ForeignSell dalam lembar, Close, Value).

* Klien HTTP & circuit breaker dipakai bersama catalyst_engine (curl_cffi impersonasi Chrome).
* Cache disk per bulan: .qp_cache/idx_flow/YYYY-MM.csv.gz + index tanggal yang sudah diambil
  (termasuk hari libur/kosong) → histori bertahun-tahun hanya diunduh sekali.
* Data hari ini baru diambil setelah 17:30 WIB (data final setelah bursa tutup).

Fitur (kausal: data hari t dirilis setelah close t; entry model = open t+1):
    ff_5      net foreign (Rp) 5 hari ÷ nilai transaksi 5 hari
    ff_20     idem 20 hari
    ff_streak hari net buy (+) / net sell (−) berturut-turut, dibatasi ±10

Kontrak publik:
    hist = load_flow_history(start, end, progress=None)     # DataFrame long: date, code, net_value, value
    feats = flow_features(hist, "BBCA")                     # DataFrame index tanggal: ff_5, ff_20, ff_streak
"""

from __future__ import annotations

import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
import catalyst_engine as ce

logger = logging.getLogger("quantpulse.idx_flow")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

FLOW_DIR = bt.CACHE_DIR / "idx_flow"
INDEX_FILE = FLOW_DIR / "_dates.json"
URL = f"{ce.IDX_BASE}/primary/TradingSummary/GetStockSummary?length=9999&start=0&date={{d}}"
WIB = timezone(timedelta(hours=7))
COLUMNS = ["date", "code", "close", "value", "fbuy", "fsell"]

FLOW_FEATURES: Tuple[Tuple[str, str], ...] = (
    ("ff_5", "Foreign net 5 hari (÷ nilai transaksi)"),
    ("ff_20", "Foreign net 20 hari (÷ nilai transaksi)"),
    ("ff_streak", "Streak net buy/sell asing"),
)

_lock = threading.Lock()


# =============================================================================
# FETCH SATU HARI
# =============================================================================

def _num(v) -> float:
    try:
        return float(str(v).replace(",", "")) if v not in (None, "") else float("nan")
    except Exception:
        return float("nan")


def parse_summary(data, day: date) -> pd.DataFrame:
    rows = data.get("data") if isinstance(data, dict) else data if isinstance(data, list) else None
    out = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        low = {str(k).lower(): v for k, v in r.items()}
        code = str(low.get("stockcode") or low.get("code") or "").strip().upper()
        if not code:
            continue
        close = _num(low.get("close"))
        vol = _num(low.get("volume"))
        value = _num(low.get("value"))
        if not np.isfinite(value) and np.isfinite(close) and np.isfinite(vol):
            value = close * vol
        out.append((day.isoformat(), code, close, value, _num(low.get("foreignbuy")), _num(low.get("foreignsell"))))
    return pd.DataFrame(out, columns=COLUMNS)


def fetch_day(day: date) -> pd.DataFrame:
    """Raise ce.IdxUnavailable bila gagal. DataFrame kosong = hari libur / belum ada data."""
    return parse_summary(ce._get_json(URL.format(d=day.strftime("%Y%m%d"))), day)   # via idx_client (rate limit)


# =============================================================================
# CACHE
# =============================================================================

def _read_index() -> Dict[str, int]:
    try:
        return json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _month_path(ym: str):
    return FLOW_DIR / f"{ym}.csv.gz"


def _read_month(ym: str) -> pd.DataFrame:
    p = _month_path(ym)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    try:
        return pd.read_csv(p, dtype={"code": str, "date": str})
    except Exception as exc:
        logger.warning("Cache %s rusak, diunduh ulang: %s", p.name, exc)
        return pd.DataFrame(columns=COLUMNS)


def _persist(new: Dict[str, pd.DataFrame], index: Dict[str, int]) -> None:
    """Gabungkan hari-hari baru ke file bulanan + simpan index (atomik per file)."""
    with _lock:
        FLOW_DIR.mkdir(parents=True, exist_ok=True)
        by_month: Dict[str, List[pd.DataFrame]] = {}
        for d, df in new.items():
            if not df.empty:
                by_month.setdefault(d[:7], []).append(df)
        for ym, parts in by_month.items():
            cur = _read_month(ym)
            frames = ([cur] if not cur.empty else []) + parts
            merged = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "code"], keep="last")
            tmp = _month_path(ym).with_suffix(".tmp")
            merged.sort_values(["date", "code"]).to_csv(tmp, index=False, compression="gzip")
            tmp.replace(_month_path(ym))
        allidx = _read_index()
        allidx.update(index)
        tmp = INDEX_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(allidx), encoding="utf-8")
        tmp.replace(INDEX_FILE)


def _last_final_day() -> date:
    now = datetime.now(WIB)
    d = now.date()
    if now.hour < 17 or (now.hour == 17 and now.minute < 30):
        d -= timedelta(days=1)
    return d


# =============================================================================
# LOADER HISTORI
# =============================================================================

def load_flow_history(start: date, end: Optional[date] = None,
                      progress: Optional[Callable[[int, int, str], None]] = None,
                      fetcher: Optional[Callable[[date], pd.DataFrame]] = None,
                      max_workers: int = 1, flush_every: int = 40) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Histori foreign flow semua saham [start, end]. Hanya hari kerja yang belum ada di cache yang diunduh.
    Return (DataFrame long: date[Timestamp], code, net_value, value), info{fetched, missing, error, coverage}.
    Tidak raise.
    """
    end = min(end or _last_final_day(), _last_final_day())
    fetcher = fetcher or fetch_day
    index = _read_index()
    days = [d.date() for d in pd.bdate_range(start, end)]
    todo = [d for d in days if d.isoformat() not in index]
    info: Dict[str, object] = {"fetched": 0, "missing": 0, "error": None, "requested": len(todo)}

    if todo:
        new: Dict[str, pd.DataFrame] = {}
        new_idx: Dict[str, int] = {}
        stop = threading.Event()

        def _one(d: date):
            if stop.is_set():
                return d, None, "dihentikan"
            try:
                return d, fetcher(d), None
            except Exception as exc:
                stop.set()   # BEI menolak → jangan lanjut membanjiri request
                return d, None, str(exc)

        done = 0
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-flow") as pool:
            for d, df, err in pool.map(_one, todo):
                done += 1
                if err:
                    if info["error"] is None and err != "dihentikan":
                        info["error"] = err
                    info["missing"] = int(info["missing"]) + 1
                else:
                    new[d.isoformat()] = df
                    new_idx[d.isoformat()] = int(len(df))
                    info["fetched"] = int(info["fetched"]) + 1
                if len(new) >= flush_every:
                    _persist(new, new_idx)
                    new, new_idx = {}, {}
                if progress:
                    progress(done, len(todo), d.isoformat())
        if new or new_idx:
            _persist(new, new_idx)

    months = sorted({d.strftime("%Y-%m") for d in days})
    parts = [_read_month(ym) for ym in months]
    hist = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    if hist.empty:
        info["coverage"] = 0.0
        return pd.DataFrame(columns=["date", "code", "net_value", "value"]), info
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist[(hist["date"] >= pd.Timestamp(start)) & (hist["date"] <= pd.Timestamp(end))]
    px = hist["close"].where(hist["close"] > 0)
    hist["net_value"] = (hist["fbuy"].fillna(0) - hist["fsell"].fillna(0)) * px
    hist["buy_value"] = hist["fbuy"].fillna(0) * px
    hist["sell_value"] = hist["fsell"].fillna(0) * px
    idx_now = _read_index()
    trading_days = sum(1 for d in days if idx_now.get(d.isoformat(), 0) > 0)
    empty_days = sum(1 for d in days if idx_now.get(d.isoformat(), -1) == 0)
    info["coverage"] = round(trading_days / max(1, len(days)), 3)
    info["empty_days"] = empty_days
    if empty_days > 0.15 * max(1, len(days)):
        info["warning"] = (f"{empty_days} hari kerja tanpa data (libur bursa normalnya ±6%). Kemungkinan BEI "
                           "mengirim respons kosong — hapus folder .qp_cache/idx_flow untuk mengunduh ulang.")
    return hist[["date", "code", "net_value", "value", "buy_value", "sell_value"]].reset_index(drop=True), info


# =============================================================================
# FITUR
# =============================================================================

def _signed_streak(x: np.ndarray, cap: int = 10) -> np.ndarray:
    out = np.zeros(len(x))
    run = 0
    for i, v in enumerate(x):
        if not np.isfinite(v) or v == 0:
            run = 0
        elif v > 0:
            run = run + 1 if run > 0 else 1
        else:
            run = run - 1 if run < 0 else -1
        out[i] = max(-cap, min(cap, run))
    return out


def flow_features(hist: pd.DataFrame, code: str) -> pd.DataFrame:
    """Fitur foreign flow satu emiten. Index = tanggal (Timestamp, tz-naive)."""
    sub = hist[hist["code"] == code.upper().replace(".JK", "")].sort_values("date")
    if sub.empty:
        return pd.DataFrame(columns=[f for f, _ in FLOW_FEATURES])
    s = sub.set_index("date")
    net, val = s["net_value"].astype(float), s["value"].astype(float).where(s["value"] > 0)
    f = pd.DataFrame(index=s.index)
    f["ff_5"] = net.rolling(5, min_periods=4).sum() / val.rolling(5, min_periods=4).sum()
    f["ff_20"] = net.rolling(20, min_periods=15).sum() / val.rolling(20, min_periods=15).sum()
    f["ff_streak"] = _signed_streak(net.to_numpy())
    return f.replace([np.inf, -np.inf], np.nan)


# -----------------------------------------------------------------------------
# AKUMULASI / DISTRIBUSI ASING (tag 🌏) — pra-registrasi 2026-12-07, BELUM teruji
# -----------------------------------------------------------------------------
# 7 hari bursa terakhir (yang ada transaksi): asing beli bersih ≥ 5 hari DAN total beli bersih ≥ 5% nilai transaksi
# 7 hari → "akumulasi". Jual bersih ≥ 5 hari DAN total ≤ −5% → "distribusi". Angka dikunci sebelum diuji.
# Catatan: gabungan SEMUA akun asing (tidak bisa dibedakan per broker, mis. AK/BK).
FA_DAYS, FA_MIN_DAYS, FA_MIN_SHARE = 7, 5, 0.05


def foreign_accumulation(hist: pd.DataFrame, code: str, asof: Optional[pd.Timestamp] = None) -> Optional[Dict[str, object]]:
    """{state: 'akumulasi'|'distribusi'|None, pos, neg, net, value, share, days:[...]} atau None bila data < 7 hari."""
    if hist is None or hist.empty:
        return None
    sub = hist[hist["code"] == code.upper().replace(".JK", "")]
    if asof is not None:
        sub = sub[sub["date"] <= asof]
    sub = sub[sub["value"] > 0].sort_values("date").tail(FA_DAYS)
    if len(sub) < FA_DAYS:
        return None
    net = sub["net_value"].astype(float)
    val = float(sub["value"].sum())
    pos, neg, tot = int((net > 0).sum()), int((net < 0).sum()), float(net.sum())
    share = tot / val if val > 0 else 0.0
    state = ("akumulasi" if pos >= FA_MIN_DAYS and share >= FA_MIN_SHARE else
             "distribusi" if neg >= FA_MIN_DAYS and share <= -FA_MIN_SHARE else None)
    days = [{"date": d.date().isoformat(), "buy": float(b) if "buy_value" in sub else None,
             "sell": float(sl) if "sell_value" in sub else None, "net": float(n)}
            for d, b, sl, n in zip(sub["date"], sub.get("buy_value", net * np.nan), sub.get("sell_value", net * np.nan), net)]
    return {"state": state, "pos": pos, "neg": neg, "net": tot, "value": val, "share": share, "days": days[::-1]}


def foreign_text(fa: Optional[Dict[str, object]]) -> str:
    """Kalimat ringkas untuk kartu/bukti, mis. 'Asing beli bersih 6/7 hari · +Rp12,3 M (8% transaksi)'."""
    if not fa:
        return ""
    net = float(fa["net"])
    amt = f"{'+' if net >= 0 else '−'}Rp{abs(net) / 1e9:,.1f} M".replace(",", "X").replace(".", ",").replace("X", ".")
    return (f"Asing beli bersih {fa['pos']}/{FA_DAYS} hari, jual bersih {fa['neg']}/{FA_DAYS} hari · total {amt} "
            f"({float(fa['share']) * 100:+.0f}% transaksi 7 hari)")


def flow_features_for(tickers: Sequence[str], hist: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    return {t: flow_features(hist, t) for t in tickers}


__all__ = ["FLOW_FEATURES", "load_flow_history", "flow_features", "flow_features_for", "fetch_day", "parse_summary",
           "foreign_accumulation", "foreign_text", "FA_DAYS"]


if __name__ == "__main__":
    import sys
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    code = sys.argv[2] if len(sys.argv) > 2 else "BBCA"
    end = _last_final_day()
    h, inf = load_flow_history(end - timedelta(days=days), end,
                               progress=lambda i, n, d: print(f"  {i}/{n} {d}", end="\r"))
    print()
    print("info:", inf)
    f = flow_features(h, code)
    sub = h[h["code"] == code].tail(10)
    print(sub.to_string(index=False))
    print(f.tail(5).to_string())
