"""
fundamental_engine.py
=====================

QuantPulse — Data fundamental Saham IDX untuk tab Fundamental (penyaring value investing).

Sumber: Yahoo Finance (`yfinance.Ticker(t).info`) — gratis, tetapi:
* angka adalah SNAPSHOT terbaru (tidak ada histori per tanggal) → TIDAK bisa diuji seperti Skor v2;
* kelengkapan & ketepatan untuk emiten IDX tidak selalu baik → cek ulang ke laporan keuangan resmi;
* emiten yang melapor dalam USD (mis. tambang batubara/nikel) bisa punya P/E dan PBV yang salah hitung
  karena harga dalam IDR → ditandai "Lap. USD";
* DER bank tidak bermakna (simpanan nasabah tercatat sebagai liabilitas) → dikosongkan untuk sektor keuangan.

Cache disk harian: .qp_cache/fundamentals.json (fundamental berubah per kuartal).

Kontrak publik:
    df, info = load_fundamentals(tickers, progress=None, max_age_h=24)
    mask = apply_filter(df, FilterSpec(...))
    PRESETS -> {nama: FilterSpec}
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

logger = logging.getLogger("quantpulse.fundamental")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
CACHE_FILE = CACHE_DIR / "fundamentals.json"
_lock = threading.Lock()

COLUMNS = ["ticker", "name", "sector", "industry", "price", "mcap_t", "pe", "pbv", "roe", "roa", "der",
           "div_yield", "net_margin", "rev_growth", "eps_growth", "fin_ccy", "flags", "fetched",
           "target_mean", "n_analysts", "rec_key"]

FIN_SECTORS = ("financial services", "financial")


# =============================================================================
# FETCH
# =============================================================================

def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pick_plausible(price: Optional[float], per_share: Optional[float], rate: Optional[float],
                    lo: float, hi: float) -> Optional[float]:
    """Rasio harga / nilai per saham; coba nilai apa adanya (IDR) dan × kurs (USD→IDR), ambil yang wajar."""
    if not (price and per_share and per_share > 0):
        return None
    cands = [price / per_share]
    if rate:
        cands.insert(0, price / (per_share * rate))
    ok = [c for c in cands if lo <= c <= hi]
    return ok[0] if len(ok) == 1 else None


def _fetch_info(ticker: str) -> Dict[str, Any]:
    """Ambil .info dari yfinance (dipisah agar mudah di-mock)."""
    import yfinance as yf
    return yf.Ticker(ticker).info or {}


def normalize_info(ticker: str, info: Dict[str, Any], fx: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Ubah .info mentah menjadi baris standar (satuan konsisten: %, x, triliun Rupiah).

    `fx` = {"USD": 16500, ...} kurs ke IDR. Untuk emiten yang melapor non-IDR, P/E & PBV dihitung ulang
    = harga / (EPS × kurs) dan harga / (nilai buku × kurs); tanpa kurs keduanya dikosongkan.
    """
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice")) or _num(info.get("previousClose"))
    sector = str(info.get("sector") or "—")
    fin_ccy = str(info.get("financialCurrency") or info.get("currency") or "IDR").upper()
    is_fin = sector.lower() in FIN_SECTORS

    pe = _num(info.get("trailingPE"))
    eps = _num(info.get("trailingEps"))
    pbv = _num(info.get("priceToBook"))
    if fin_ccy != "IDR":
        # Yahoo tidak konsisten: EPS emiten lap. USD kadang sudah dalam IDR, nilai buku dalam USD.
        # Hitung dua versi (apa adanya & dikali kurs) lalu pilih yang masuk akal (beda ±16.000× → hanya satu lolos).
        rate = (fx or {}).get(fin_ccy)
        bv = _num(info.get("bookValue"))
        pe = _pick_plausible(price, eps, rate, 1.0, 300.0)
        pbv = _pick_plausible(price, bv, rate, 0.05, 50.0)
    roe = _num(info.get("returnOnEquity"))
    roa = _num(info.get("returnOnAssets"))
    der = _num(info.get("debtToEquity"))
    # Dividen (desimal). Prioritas: trailingAnnualDividendYield (desimal) → dividendRate/harga →
    # dividendYield (yfinance ≥0.2.54 = persen). Lap. non-IDR: hanya dividendYield (rate bisa dalam USD).
    dy = None
    if fin_ccy == "IDR":
        dy = _num(info.get("trailingAnnualDividendYield"))
        rate_div = _num(info.get("dividendRate"))
        if dy is None and rate_div is not None and price:
            dy = rate_div / price
    if dy is None:
        raw = _num(info.get("dividendYield"))
        dy = raw / 100 if raw is not None else None
    if dy is not None and not (0 <= dy <= 0.5):                 # >50% = hampir pasti salah satuan
        dy = None
    mcap = _num(info.get("marketCap"))

    flags: List[str] = []
    if fin_ccy != "IDR":
        flags.append(f"Lap. {fin_ccy}")
    if eps is not None and eps < 0:
        flags.append("Rugi")
        pe = None
    if pe is not None and (pe <= 0 or pe > 500):
        pe = None
    if pbv is not None and (pbv <= 0 or pbv > 100):
        pbv = None
    row = {
        "ticker": ticker,
        "name": str(info.get("shortName") or info.get("longName") or ticker)[:40],
        "sector": sector,
        "industry": str(info.get("industry") or "—"),
        "price": price,
        "mcap_t": round(mcap / 1e12, 2) if mcap else None,
        "pe": round(pe, 1) if pe is not None else None,
        "pbv": round(pbv, 2) if pbv is not None else None,
        "roe": round(roe * 100, 1) if roe is not None else None,
        "roa": round(roa * 100, 1) if roa is not None else None,
        "der": None if (is_fin or der is None) else round(der / 100, 2),
        "div_yield": round(dy * 100, 2) if dy is not None else None,
        "net_margin": round(_num(info.get("profitMargins")) * 100, 1) if _num(info.get("profitMargins")) is not None else None,
        "rev_growth": round(_num(info.get("revenueGrowth")) * 100, 1) if _num(info.get("revenueGrowth")) is not None else None,
        "eps_growth": round(_num(info.get("earningsGrowth")) * 100, 1) if _num(info.get("earningsGrowth")) is not None else None,
        "fin_ccy": fin_ccy,
        # Konsensus analis (Yahoo) — dalam mata uang harga (IDR untuk saham IDX)
        "target_mean": _num(info.get("targetMeanPrice")),
        "n_analysts": int(_num(info.get("numberOfAnalystOpinions")) or 0) or None,
        "rec_key": str(info.get("recommendationKey") or "") or None,
        "flags": " · ".join(flags),
        "fetched": datetime.now(timezone.utc).isoformat(timespec="minutes"),
    }
    missing = sum(row[k] is None for k in ("pe", "pbv", "roe", "div_yield"))
    if missing >= 3:
        row["flags"] = " · ".join(flags + ["Data minim"])
    if is_fin:
        row["flags"] = " · ".join([f for f in row["flags"].split(" · ") if f] + ["Bank/keuangan"])
    return row


# =============================================================================
# CACHE + LOADER
# =============================================================================

def _read_cache() -> Dict[str, Dict[str, Any]]:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_cache(data: Dict[str, Dict[str, Any]]) -> None:
    try:
        with _lock:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = CACHE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(CACHE_FILE)
    except Exception as exc:
        logger.warning("Cache fundamental gagal ditulis: %s", exc)


def _age_h(row: Dict[str, Any]) -> float:
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(row["fetched"])).total_seconds() / 3600
    except Exception:
        return 1e9


def load_fundamentals(tickers: Sequence[str], progress: Optional[Callable[[int, int, str], None]] = None,
                      max_age_h: float = 24, max_workers: int = 3, force: bool = False,
                      fetcher: Optional[Callable[[str], Dict[str, Any]]] = None
                      ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fundamental untuk daftar ticker IDX (cache harian). Tidak raise; yang gagal memakai cache lama."""
    fetcher = fetcher or _fetch_info
    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t and t.strip()))
    cache = _read_cache()
    todo = [t for t in tickers if force or t not in cache or _age_h(cache[t]) > max_age_h
            or "target_mean" not in cache[t]]          # baris cache versi lama (tanpa data analis)
    errors: Dict[str, str] = {}
    fx: Dict[str, float] = {}
    fx_lock = threading.Lock()

    def _rate(ccy: str) -> Optional[float]:
        with fx_lock:
            if ccy not in fx:
                try:
                    i = fetcher(f"{ccy}IDR=X")
                    fx[ccy] = _num(i.get("regularMarketPrice")) or _num(i.get("previousClose")) or 0.0
                except Exception as exc:
                    logger.warning("Kurs %s/IDR gagal: %s", ccy, exc)
                    fx[ccy] = 0.0
            return fx[ccy] or None

    def _one(t: str):
        try:
            info = fetcher(t)
            if not info or (info.get("regularMarketPrice") is None and info.get("currentPrice") is None
                            and info.get("trailingPE") is None and info.get("priceToBook") is None):
                raise ValueError("data kosong dari Yahoo")
            ccy = str(info.get("financialCurrency") or "IDR").upper()
            rates = {ccy: _rate(ccy)} if ccy != "IDR" else None
            return t, normalize_info(t, info, rates), None
        except Exception as exc:
            return t, None, f"{type(exc).__name__}: {str(exc)[:100]}"

    if todo:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-fund") as pool:
            for i, (t, row, err) in enumerate(pool.map(_one, todo), start=1):
                if row:
                    cache[t] = row
                else:
                    errors[t] = err or "gagal"
                if progress:
                    progress(i, len(todo), t)
                if i % 3 == 0:
                    time.sleep(0.2)          # sopan ke Yahoo (rate limit)
        _write_cache(cache)

    rows = [cache[t] for t in tickers if t in cache]
    df = pd.DataFrame(rows, columns=COLUMNS)
    stale = [t for t in errors if t in cache]
    info_out = {"n": len(df), "requested": len(tickers), "fetched": len(todo) - len(errors), "errors": errors,
                "stale": stale, "as_of": max((r["fetched"] for r in rows), default=None)}
    return df, info_out


# =============================================================================
# FILTER
# =============================================================================

@dataclass
class FilterSpec:
    max_pe: Optional[float] = None
    max_pbv: Optional[float] = None
    min_roe: Optional[float] = None
    max_der: Optional[float] = None
    min_div: Optional[float] = None
    min_eps_growth: Optional[float] = None
    coe: Optional[float] = None          # biaya modal % → syarat PBV ≤ ROE ÷ coe (harga wajar vs profitabilitas)
    exclude_usd: bool = False
    exclude_loss: bool = True


PRESETS: Dict[str, FilterSpec] = {
    "Patokan Value": FilterSpec(max_pe=12, min_roe=12, max_der=1.0, coe=12),
    "Value klasik": FilterSpec(max_pe=12, max_pbv=1.5, min_roe=10, max_der=1.0),
    "Dividen tinggi": FilterSpec(min_div=5, min_roe=8, max_der=1.5),
    "Kualitas wajar": FilterSpec(max_pe=20, min_roe=15, max_der=0.8),
    "Deep value (PBV<1)": FilterSpec(max_pbv=1.0, min_roe=5),
    "Tanpa filter": FilterSpec(exclude_loss=False),
}
PRESET_NOTES: Dict[str, str] = {
    "Patokan Value": "ROE ≥ 12%, PBV ≤ ROE ÷ 12, P/E ≤ 12, DER ≤ 1, tidak rugi",
    "Value klasik": "P/E ≤ 12, PBV ≤ 1,5, ROE ≥ 10%, DER ≤ 1",
    "Dividen tinggi": "Dividen ≥ 5%, ROE ≥ 8%, DER ≤ 1,5",
    "Kualitas wajar": "P/E ≤ 20, ROE ≥ 15%, DER ≤ 0,8",
    "Deep value (PBV<1)": "PBV ≤ 1, ROE ≥ 5%",
    "Tanpa filter": "semua emiten",
}


def apply_filter(df: pd.DataFrame, spec: FilterSpec) -> pd.Series:
    """True = lolos. Nilai kosong pada kriteria yang dipakai = tidak lolos (kecuali DER bank)."""
    if df.empty:
        return pd.Series(dtype=bool)
    m = pd.Series(True, index=df.index)

    def le(col: str, v: Optional[float]) -> None:
        nonlocal m
        if v is not None:
            m &= df[col].notna() & (df[col] <= v)

    def ge(col: str, v: Optional[float]) -> None:
        nonlocal m
        if v is not None:
            m &= df[col].notna() & (df[col] >= v)

    le("pe", spec.max_pe)
    le("pbv", spec.max_pbv)
    ge("roe", spec.min_roe)
    ge("div_yield", spec.min_div)
    ge("eps_growth", spec.min_eps_growth)
    if spec.coe:                                       # PBV wajar ≈ ROE / biaya modal
        m &= df["pbv"].notna() & df["roe"].notna() & (df["roe"] > 0) & (df["pbv"] <= df["roe"] / spec.coe)
    if spec.max_der is not None:                       # bank: DER dikosongkan → tidak digugurkan
        is_fin = df["flags"].fillna("").str.contains("Bank/keuangan")
        m &= is_fin | (df["der"].notna() & (df["der"] <= spec.max_der))
    flags = df["flags"].fillna("")
    if spec.exclude_usd:
        m &= ~flags.str.contains("Lap. ")
    if spec.exclude_loss:
        m &= ~flags.str.contains("Rugi")
    return m


__all__ = ["load_fundamentals", "normalize_info", "apply_filter", "FilterSpec", "PRESETS", "PRESET_NOTES", "COLUMNS"]


if __name__ == "__main__":
    import sys
    tk = sys.argv[1:] or ["BBCA.JK", "TLKM.JK", "ADRO.JK"]
    d, inf = load_fundamentals(tk, force=True)
    print(d.drop(columns=["fetched", "industry"]).to_string(index=False))
    print(inf)
    for _, r in d[d["fin_ccy"] != "IDR"].iterrows():          # diagnosa emiten lap. non-IDR
        raw = _fetch_info(r["ticker"])
        fxr = _fetch_info(f"{r['fin_ccy']}IDR=X")
        print(f"[cek {r['ticker']}] versi kode: pick_plausible · price={raw.get('currentPrice')} "
              f"trailingEps={raw.get('trailingEps')} bookValue={raw.get('bookValue')} "
              f"trailingPE={raw.get('trailingPE')} priceToBook={raw.get('priceToBook')} "
              f"kurs={fxr.get('regularMarketPrice') or fxr.get('previousClose')}")
