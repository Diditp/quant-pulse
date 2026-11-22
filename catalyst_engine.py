"""
catalyst_engine.py
==================

QuantPulse — Katalis aksi korporasi Saham IDX + Event Study.

1. Data: pengumuman Keterbukaan Informasi BEI (idx.co.id) per kode emiten.
   * Klien HTTP: curl_cffi (impersonasi Chrome, sudah terpasang bersama yfinance) → fallback requests.
   * Circuit breaker: bila BEI menolak akses (proteksi bot/timeout) berulang, berhenti mencoba 10 menit.
   * Cache disk per emiten (.qp_cache/idx_ann/KODE.json) → histori hanya diunduh sekali, lalu inkremental.
2. Klasifikasi judul pengumuman dengan kata kunci → jenis katalis (buyback, right issue, private placement,
   insider/pemegang ≥5%, dividen, stock split, tender offer, akuisisi/merger, UMA/suspensi).
   Keterbatasan: arah transaksi insider (beli/jual) ada di lampiran PDF, bukan di judul → belum dibedakan.
3. Event study (riset): return setelah pengumuman dibanding rata-rata saham lain di universe pada jendela
   yang sama (abnormal return). Entry = OPEN hari bursa SETELAH tanggal pengumuman (yang realistis bisa
   dieksekusi). Horizon 1/5/20/60 hari; verdict memakai horizon 20 hari.
       POSITIF / NEGATIF  : CI 90% tidak memotong 0, ≥30 event, dan arah sama di paruh awal & akhir data
       TIDAK SIGNIFIKAN   : selain itu
       SAMPEL KURANG      : < 30 event

Katalis TIDAK mengubah skor screener. Hanya ditampilkan sebagai badge/daftar, plus efek historisnya bila
event study sudah dijalankan.

Kontrak publik:
    snap = get_catalysts("BBCA.JK", days=30)        # CatalystSnapshot (tidak raise)
    rep  = run_event_study(tickers, since="2019-01-01", progress=None)   # EventStudyReport
    load_study() -> dict | None
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
from macro_sentiment_fetcher import AssetClass, normalize_ticker

logger = logging.getLogger("quantpulse.catalyst")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

ANN_DIR = bt.CACHE_DIR / "idx_ann"
STUDY_FILE = bt.CACHE_DIR / "catalyst_study.json"
STUDY_VERSION = 1
IDX_BASE = "https://www.idx.co.id"   # sama dengan idx_client.IDX_BASE
REQUEST_TIMEOUT = 15
PAGE_SIZE = 100
POLITE_DELAY = 0.0            # (lama) jeda kini diatur global oleh idx_client.MIN_INTERVAL

HORIZONS: Tuple[int, ...] = (1, 5, 20, 60)
PRIMARY_HORIZON = 20
DEDUPE_DAYS = 30
MIN_EVENTS = 30


# =============================================================================
# JENIS KATALIS
# =============================================================================

@dataclass(frozen=True)
class CatalystType:
    key: str
    icon: str
    label: str
    patterns: Tuple[str, ...]
    note: str = ""


# Urutan = prioritas (judul hanya diberi SATU jenis: yang pertama cocok)
CATALYST_TYPES: Tuple[CatalystType, ...] = (
    CatalystType("UMA", "⚠️", "UMA / Suspensi",
                 (r"unusual market activity", r"\buma\b", r"suspensi", r"penghentian sementara perdagangan"),
                 "Peringatan bursa — risiko, bukan sinyal arah."),
    CatalystType("TENDER", "🎯", "Tender offer",
                 (r"penawaran tender", r"tender offer"), "Harga biasanya terkunci di harga tender."),
    CatalystType("TREASURY_SALE", "↩️", "Pengalihan saham buyback",
                 (r"pengalihan (kembali )?saham (hasil )?(buy ?back|pembelian kembali)",
                  r"pengalihan.*(buy ?back|pembelian kembali|saham treasur)", r"penjualan (kembali )?saham treasur"),
                 "Saham hasil buyback dijual/dialihkan kembali — menambah suplai, kebalikan buyback."),
    CatalystType("BUYBACK", "🔁", "Buyback",
                 (r"pembelian kembali", r"buy ?back"), "Termasuk laporan pelaksanaan (di-dedupe 30 hari)."),
    CatalystType("PRIVATE", "🤝", "Private placement",
                 (r"tanpa (memberikan )?hak memesan", r"\bpmthmetd\b", r"private placement", r"non[- ]?hmetd"),
                 "Penambahan modal tanpa HMETD."),
    CatalystType("RIGHTS", "➕", "Right issue",
                 (r"\bhmetd\b", r"hak memesan efek terlebih dahulu", r"penawaran umum terbatas", r"right(s)? issue",
                  r"\bput\s+[ivx]+\b"), "Potensi dilusi."),
    CatalystType("SPLIT", "✂️", "Stock split / reverse",
                 (r"pemecahan nilai nominal", r"stock split", r"penggabungan nilai nominal", r"reverse (stock )?split"), ""),
    CatalystType("MNA", "🏢", "Akuisisi / merger",
                 (r"akuisisi", r"pengambilalihan", r"penggabungan usaha", r"\bmerger\b", r"peleburan",
                  r"transaksi material"), ""),
    CatalystType("INSIDER", "👤", "Insider / pemegang ≥5%",
                 (r"laporan kepemilikan", r"perubahan kepemilikan", r"kepemilikan saham.*(direksi|komisaris)",
                  r"pemegang saham (utama|pengendali)"),
                 "Arah beli/jual ada di lampiran PDF — belum dibedakan."),
    CatalystType("DIVIDEND", "💰", "Dividen",
                 (r"dividen", r"dividend"), "Termasuk jadwal & interim."),
)
TYPE_BY_KEY: Dict[str, CatalystType] = {c.key: c for c in CATALYST_TYPES}
_COMPILED = [(c, [re.compile(p, re.IGNORECASE) for p in c.patterns]) for c in CATALYST_TYPES]
# Pengumuman yang menyebut kata kunci tapi bukan katalis baru (mis. ralat/undangan RUPS umum)
_EXCLUDE = re.compile(r"\b(ralat|koreksi atas)\b", re.IGNORECASE)


def classify_title(title: str) -> Optional[str]:
    """Kembalikan key jenis katalis untuk judul pengumuman, atau None."""
    t = " ".join(str(title or "").split())
    if not t or _EXCLUDE.search(t):
        return None
    for ctype, pats in _COMPILED:
        if any(p.search(t) for p in pats):
            return ctype.key
    return None


# =============================================================================
# HTTP + CIRCUIT BREAKER
# =============================================================================

class FeedStatus(str, Enum):
    LIVE = "LIVE"
    CACHED = "CACHED"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"


# Klien BEI bersama (rate limit global, warm-up cookie, retry 429) — lihat idx_client.py
from idx_client import IdxUnavailable, breaker_state, get_json as _get_json  # noqa: E402,F401
import idx_client  # noqa: E402


# =============================================================================
# PARSING
# =============================================================================

def _ci_get(d: Dict[str, Any], *keys: str) -> Any:
    low = {str(k).lower(): v for k, v in d.items()}
    for k in keys:
        v = low.get(k.lower())
        if v not in (None, ""):
            return v
    return None


def _parse_items(data: Any, code: str) -> List[Dict[str, Any]]:
    """Format respons BEI berubah-ubah → parser toleran. Return list {date, title, url, no}."""
    rows: List[Any] = []
    if isinstance(data, dict):
        for k in ("Replies", "Results", "Items", "data", "Data"):
            if isinstance(data.get(k), list):
                rows = data[k]
                break
    elif isinstance(data, list):
        rows = data
    out = []
    for it in rows:
        if not isinstance(it, dict):
            continue
        ann = it.get("pengumuman") if isinstance(it.get("pengumuman"), dict) else it
        title = _ci_get(ann, "JudulPengumuman", "Judul", "Title", "PerihalPengumuman")
        perihal = _ci_get(ann, "PerihalPengumuman", "Perihal", "Subject")
        when = _ci_get(ann, "TglPengumuman", "Tanggal", "PublishDate", "Date", "CreatedDate")
        emiten = str(_ci_get(ann, "Kode_Emiten", "KodeEmiten", "Code", "EmitenCode") or "").strip().upper()
        if emiten and code and emiten.split(",")[0].strip() != code:
            continue
        if not title or not when:
            continue
        try:
            ts = pd.Timestamp(when)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("Asia/Jakarta").tz_localize(None)
        except Exception:
            continue
        url = None
        atts = it.get("attachments") or it.get("Attachments") or []
        if isinstance(atts, list) and atts and isinstance(atts[0], dict):
            url = _ci_get(atts[0], "FullSavePath", "Url", "Link")
        if url and str(url).startswith("/"):
            url = IDX_BASE + str(url)
        full = " ".join(str(title).split())
        if perihal and str(perihal).strip() and str(perihal).strip().lower() not in full.lower():
            full = f"{full} — {' '.join(str(perihal).split())}"
        out.append({"date": ts.isoformat(timespec="minutes"), "title": full[:400], "url": url,
                    "no": _ci_get(ann, "NoPengumuman", "Id", "Id2")})
    return out


def _fetch_window(code: str, start: date, end: date, depth: int = 0) -> List[Dict[str, Any]]:
    """Ambil pengumuman satu jendela tanggal; bila penuh (= PAGE_SIZE), pecah dua secara rekursif."""
    url = (f"{IDX_BASE}/primary/ListedCompany/GetAnnouncement?kodeEmiten={code}&emitenType=*&indexFrom=0"
           f"&pageSize={PAGE_SIZE}&dateFrom={start:%Y%m%d}&dateTo={end:%Y%m%d}&lang=id&keyword=")
    items = _parse_items(_get_json(url, referer=f"{IDX_BASE}/id/perusahaan-tercatat/keterbukaan-informasi/"), code)
    if len(items) >= PAGE_SIZE and (end - start).days > 1 and depth < 8:
        mid = start + (end - start) / 2
        return (_fetch_window(code, start, mid, depth + 1)
                + _fetch_window(code, mid + timedelta(days=1), end, depth + 1))
    return items


def _windows(start: date, end: date, days: int = 365) -> List[Tuple[date, date]]:
    out, cur = [], start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=days - 1))
        out.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return out


# =============================================================================
# CACHE DISK + LOADER
# =============================================================================

_file_lock = threading.Lock()


def _code(ticker: str) -> Optional[str]:
    info = normalize_ticker(ticker)
    if info.asset_class != AssetClass.IDX:
        return None
    return info.raw.upper().replace(".JK", "").strip()


def _cache_path(code: str):
    return ANN_DIR / f"{code}.json"


def _read_cache(code: str) -> Dict[str, Any]:
    try:
        return json.loads(_cache_path(code).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_cache(code: str, payload: Dict[str, Any]) -> None:
    try:
        with _file_lock:
            ANN_DIR.mkdir(parents=True, exist_ok=True)
            tmp = _cache_path(code).with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(_cache_path(code))
    except Exception as exc:
        logger.warning("Gagal menulis cache %s: %s", code, exc)


def load_announcements(code: str, since: date, today: Optional[date] = None,
                       fetcher: Optional[Callable[[str, date, date], List[Dict[str, Any]]]] = None
                       ) -> Tuple[List[Dict[str, Any]], FeedStatus, Optional[str]]:
    """Pengumuman sejak `since` (cache disk + unduh bagian yang belum ada). Tidak raise."""
    today = today or datetime.now(timezone(timedelta(hours=7))).date()
    fetcher = fetcher or _fetch_window
    cache = _read_cache(code)
    items: Dict[str, Dict[str, Any]] = {f"{x['date']}|{x['title']}": x for x in cache.get("items", [])}
    c_from = date.fromisoformat(cache["from"]) if cache.get("from") else None
    c_to = date.fromisoformat(cache["to"]) if cache.get("to") else None

    need: List[Tuple[date, date]] = []
    if c_from is None or c_to is None:
        need = _windows(since, today)
    else:
        if since < c_from:
            need += _windows(since, c_from - timedelta(days=1))
        need += _windows(max(since, c_to - timedelta(days=3)), today)   # 3 hari overlap utk pengumuman susulan

    error = None
    fetched_any = False
    new_from, new_to = c_from, c_to
    for a, b in need:
        try:
            for x in fetcher(code, a, b):
                items[f"{x['date']}|{x['title']}"] = x
            fetched_any = True
            new_from = a if new_from is None or a < new_from else new_from
            if new_to is None or b > new_to:
                new_to = b
        except Exception as exc:
            error = str(exc)
            break   # jendela berikutnya hampir pasti gagal juga
    if fetched_any:
        _write_cache(code, {"from": str(new_from), "to": str(new_to),
                            "items": sorted(items.values(), key=lambda x: x["date"])})
    rows = [x for x in items.values() if x["date"][:10] >= since.isoformat()]
    rows.sort(key=lambda x: x["date"], reverse=True)
    if error is None:
        status = FeedStatus.LIVE
    else:
        status = FeedStatus.CACHED if rows or c_to else FeedStatus.UNAVAILABLE
    return rows, status, error


# =============================================================================
# SNAPSHOT LIVE (badge screener & deep-dive)
# =============================================================================

@dataclass
class CatalystEvent:
    when: str
    type_key: str
    icon: str
    label: str
    title: str
    url: Optional[str]
    effect: Optional[Dict[str, Any]] = None     # hasil event study (horizon utama) bila ada


@dataclass
class CatalystSnapshot:
    ticker: str
    status: FeedStatus
    events: List[CatalystEvent] = field(default_factory=list)
    error: Optional[str] = None
    days: int = 30

    @property
    def icons(self) -> str:
        seen: List[str] = []
        for e in self.events:
            if e.icon not in seen:
                seen.append(e.icon)
        return " ".join(seen)


_snap_cache: Dict[Tuple[str, int], Tuple[float, "CatalystSnapshot"]] = {}
_snap_lock = threading.Lock()
SNAP_TTL_OK = 6 * 3600
SNAP_TTL_FAIL = 600


def clear_cache() -> None:
    with _snap_lock:
        _snap_cache.clear()
    idx_client.reset()


def get_catalysts(ticker: str, days: int = 30) -> CatalystSnapshot:
    """Katalis `days` hari terakhir (cache 6 jam; 10 menit bila BEI gagal diakses). Tidak raise."""
    key = (ticker, days)
    now = time.monotonic()
    with _snap_lock:
        hit = _snap_cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
    snap = _get_catalysts(ticker, days)
    ttl = SNAP_TTL_OK if snap.status in (FeedStatus.LIVE, FeedStatus.NOT_APPLICABLE) else SNAP_TTL_FAIL
    with _snap_lock:
        _snap_cache[key] = (now + ttl, snap)
    return snap


def _get_catalysts(ticker: str, days: int = 30) -> CatalystSnapshot:
    code = _code(ticker)
    if code is None:
        return CatalystSnapshot(ticker, FeedStatus.NOT_APPLICABLE, days=days)
    today = datetime.now(timezone(timedelta(hours=7))).date()
    try:
        rows, status, err = load_announcements(code, today - timedelta(days=days), today)
    except Exception as exc:  # pragma: no cover - jaring pengaman
        return CatalystSnapshot(ticker, FeedStatus.UNAVAILABLE, error=str(exc), days=days)
    study = load_study() or {}
    events = []
    for x in rows:
        k = classify_title(x["title"])
        if not k:
            continue
        ct = TYPE_BY_KEY[k]
        eff = (study.get("types", {}).get(k, {}).get("horizons", {}).get(str(PRIMARY_HORIZON)))
        events.append(CatalystEvent(x["date"], k, ct.icon, ct.label, x["title"], x.get("url"), eff))
    return CatalystSnapshot(ticker, status, events, err, days)


def get_catalysts_bulk(tickers: Sequence[str], days: int = 30, max_workers: int = 4) -> Dict[str, CatalystSnapshot]:
    idx = [t for t in tickers if _code(t)]
    out: Dict[str, CatalystSnapshot] = {}
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-cat") as pool:
        for t, snap in zip(idx, pool.map(lambda x: get_catalysts(x, days), idx)):  # request tetap berurutan (idx_client)
            out[t] = snap
    return out


# =============================================================================
# EVENT STUDY
# =============================================================================

@dataclass
class EventStudyReport:
    summary: pd.DataFrame           # per jenis × horizon
    events: pd.DataFrame            # semua event (setelah dedupe) + AR per horizon
    errors: Dict[str, str]
    n_tickers: int
    since: str
    elapsed_s: float
    notes: List[str] = field(default_factory=list)
    saved: bool = False


def _wide_prices(frames: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    opens, closes = {}, {}
    for t, df in frames.items():
        di = pd.DatetimeIndex(df.index)
        if di.tz is not None:
            di = di.tz_localize(None)
        di = di.normalize()
        o = pd.Series(df["Open"].to_numpy(float), index=di)
        c = pd.Series(df["Close"].to_numpy(float), index=di)
        opens[t] = o[~o.index.duplicated(keep="last")]
        closes[t] = c[~c.index.duplicated(keep="last")]
    O = pd.DataFrame(opens).sort_index()
    C = pd.DataFrame(closes).sort_index()
    return O.where(O > 0), C.where(C > 0)


def dedupe_events(ev: pd.DataFrame, days: int = DEDUPE_DAYS) -> pd.DataFrame:
    """Satu event per (ticker, jenis) dalam `days` hari → laporan pelaksanaan berulang tidak dihitung ganda."""
    if ev.empty:
        return ev
    ev = ev.sort_values(["ticker", "type", "date"])
    keep = []
    last: Dict[Tuple[str, str], pd.Timestamp] = {}
    for i, r in ev.iterrows():
        k = (r["ticker"], r["type"])
        if k in last and (r["date"] - last[k]).days < days:
            keep.append(False)
            continue
        last[k] = r["date"]
        keep.append(True)
    return ev[keep].reset_index(drop=True)


def compute_event_returns(ev: pd.DataFrame, O: pd.DataFrame, C: pd.DataFrame,
                          horizons: Sequence[int] = HORIZONS) -> pd.DataFrame:
    """AR = return saham − rata-rata return saham lain (equal-weight) di jendela yang sama, dalam %."""
    dates = O.index
    Ov, Cv = O.to_numpy(), C.to_numpy()
    col = {t: j for j, t in enumerate(O.columns)}
    out = ev.copy()
    for h in horizons:
        out[f"ar_{h}"] = np.nan
        out[f"ret_{h}"] = np.nan
    out["pre_20"] = np.nan
    for i, r in ev.iterrows():
        j = col.get(r["ticker"])
        if j is None:
            continue
        e = int(dates.searchsorted(r["date"].normalize(), side="right"))   # hari bursa SETELAH pengumuman
        if e >= len(dates) or not np.isfinite(Ov[e, j]):
            continue
        entry_all = Ov[e]
        for h in horizons:
            x = e + h - 1
            if x >= len(dates):
                continue
            rets = np.log(Cv[x] / entry_all)
            if not np.isfinite(rets[j]):
                continue
            others = np.delete(rets, j)
            others = others[np.isfinite(others)]
            if len(others) < 3:
                continue
            out.at[i, f"ret_{h}"] = float(np.expm1(rets[j]) * 100)
            out.at[i, f"ar_{h}"] = float((np.expm1(rets[j]) - np.expm1(others).mean()) * 100)
        p0, p1 = e - 21, e - 1
        if p0 >= 0 and np.isfinite(Cv[p0, j]) and np.isfinite(Cv[p1, j]):
            rr = Cv[p1] / Cv[p0] - 1
            oth = np.delete(rr, j)
            oth = oth[np.isfinite(oth)]
            if len(oth) >= 3:
                out.at[i, "pre_20"] = float((rr[j] - oth.mean()) * 100)
    return out


def cluster_bootstrap_ci(x: np.ndarray, clusters: np.ndarray, iters: int = 2000, level: float = 0.90,
                         seed: int = 42) -> Tuple[float, float]:
    """CI rata-rata dengan me-resample KLASTER (bukan event) → event yang saling terkait tidak dihitung independen."""
    x = np.asarray(x, float)
    codes, inv = np.unique(np.asarray(clusters), return_inverse=True)
    k = len(codes)
    if len(x) < 5 or k < 5:
        return float("nan"), float("nan")
    sums = np.bincount(inv, weights=x, minlength=k)
    cnts = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, k, size=(iters, k))
    means = sums[pick].sum(axis=1) / np.maximum(cnts[pick].sum(axis=1), 1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def robust_ci(s: pd.DataFrame, col: str) -> Tuple[float, float]:
    """Ambil CI terlebar dari klaster per saham dan per bulan kalender."""
    x = s[col].to_numpy(float)
    cands = [cluster_bootstrap_ci(x, s["ticker"].to_numpy()),
             cluster_bootstrap_ci(x, s["date"].dt.to_period("M").astype(str).to_numpy())]
    cands = [c for c in cands if np.isfinite(c[0])]
    if not cands:
        return bt.bootstrap_ci(x) if len(x) >= 5 else (float("nan"), float("nan"))
    return min(c[0] for c in cands), max(c[1] for c in cands)


def _verdict(n: int, lo: float, hi: float, h1: float, h2: float) -> str:
    if n < MIN_EVENTS or not np.isfinite(lo):
        return "SAMPEL KURANG"
    if lo > 0 and h1 > 0 and h2 > 0:
        return "POSITIF"
    if hi < 0 and h1 < 0 and h2 < 0:
        return "NEGATIF"
    return "TIDAK SIGNIFIKAN"


def summarize_events(evr: pd.DataFrame, horizons: Sequence[int] = HORIZONS) -> pd.DataFrame:
    rows = []
    for ct in CATALYST_TYPES:
        sub = evr[evr["type"] == ct.key]
        for h in horizons:
            s = sub[["date", "ticker", f"ar_{h}", f"ret_{h}"]].dropna()
            x = s[f"ar_{h}"].to_numpy()
            n = len(x)
            lo, hi = robust_ci(s, f"ar_{h}") if n >= 5 else (float("nan"), float("nan"))
            if n >= 2:
                mid = s["date"].sort_values().iloc[n // 2]
                h1 = float(s.loc[s["date"] < mid, f"ar_{h}"].mean()) if (s["date"] < mid).any() else float("nan")
                h2 = float(s.loc[s["date"] >= mid, f"ar_{h}"].mean())
            else:
                h1 = h2 = float("nan")
            rows.append({
                "type": ct.key, "icon": ct.icon, "label": ct.label, "horizon": h, "n": n,
                "n_tickers": int(s["ticker"].nunique()),
                "mean_ar": round(float(x.mean()), 3) if n else None,
                "median_ar": round(float(np.median(x)), 3) if n else None,
                "hit": round(float((x > 0).mean()), 3) if n else None,
                "ci_lo": round(lo, 3) if np.isfinite(lo) else None, "ci_hi": round(hi, 3) if np.isfinite(hi) else None,
                "half_1": round(h1, 3) if np.isfinite(h1) else None, "half_2": round(h2, 3) if np.isfinite(h2) else None,
                "mean_ret": round(float(s[f"ret_{h}"].mean()), 3) if n else None,
                "pre_20": round(float(sub["pre_20"].mean()), 3) if sub["pre_20"].notna().any() else None,
                "verdict": _verdict(n, lo, hi, h1, h2),
            })
    return pd.DataFrame(rows)


def analyze_events(raw_events: pd.DataFrame, frames: Dict[str, pd.DataFrame],
                   horizons: Sequence[int] = HORIZONS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """raw_events: kolom ticker, date (Timestamp), type, title. Return (events+AR, summary)."""
    if raw_events.empty or not frames:
        return pd.DataFrame(), pd.DataFrame()
    O, C = _wide_prices(frames)
    ev = dedupe_events(raw_events[raw_events["ticker"].isin(O.columns)].copy())
    evr = compute_event_returns(ev, O, C, horizons)
    return evr, summarize_events(evr, horizons)


def run_event_study(tickers: Sequence[str], since: str = "2019-01-01",
                    progress: Optional[Callable[[int, int, str], None]] = None,
                    price_loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None,
                    ann_fetcher: Optional[Callable[[str, date, date], List[Dict[str, Any]]]] = None,
                    save: bool = True, max_workers: int = 3) -> EventStudyReport:
    """Unduh pengumuman + harga harian, klasifikasi, hitung abnormal return. Tidak raise."""
    started = time.time()
    price_loader = price_loader or bt.load_history
    tickers = [t for t in dict.fromkeys(tickers) if _code(t)]
    since_d = date.fromisoformat(since)
    errors: Dict[str, str] = {}
    frames: Dict[str, pd.DataFrame] = {}
    events: List[Dict[str, Any]] = []
    notes: List[str] = []

    def _one(t: str):
        code = _code(t)
        try:
            df, _src = price_loader(t, "1d")
        except Exception as exc:
            return t, None, [], f"harga: {type(exc).__name__}: {str(exc)[:120]}"
        rows, status, err = load_announcements(code, since_d, fetcher=ann_fetcher)
        msg = None
        if status == FeedStatus.UNAVAILABLE:
            msg = f"pengumuman: {err}"
        elif err:
            msg = f"pengumuman sebagian (cache): {err}"
        return t, df, rows, msg

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-evs") as pool:
        futures = [pool.submit(_one, t) for t in tickers]
        for i, fut in enumerate(futures, start=1):
            t, df, rows, msg = fut.result()
            if msg:
                errors[t] = msg
            if df is not None and len(df) > 60:
                frames[t] = df
            for x in rows:
                k = classify_title(x["title"])
                if k:
                    events.append({"ticker": t, "date": pd.Timestamp(x["date"]), "type": k, "title": x["title"]})
            if progress:
                progress(i, len(tickers), t)

    raw = pd.DataFrame(events)
    if raw.empty:
        notes.append("Tidak ada pengumuman katalis yang terbaca — kemungkinan akses BEI diblokir.")
        return EventStudyReport(pd.DataFrame(), pd.DataFrame(), errors, len(frames), since,
                                round(time.time() - started, 2), notes)
    evr, summ = analyze_events(raw, frames)
    first_price = min((pd.DatetimeIndex(f.index).min() for f in frames.values()), default=None)
    if first_price is not None:
        fp = pd.Timestamp(first_price)
        fp = fp.tz_localize(None) if fp.tzinfo else fp
        if fp > pd.Timestamp(since):
            notes.append(f"Histori harga mulai {fp.date()} — event sebelum itu tidak dihitung.")
    notes.append(f"{len(CATALYST_TYPES)} jenis × {len(HORIZONS)} horizon diuji: secara kebetulan ±10% hasil bisa tampak "
                 f"signifikan. Pakai horizon {PRIMARY_HORIZON} hari sebagai acuan utama.")
    rep = EventStudyReport(summ, evr, errors, len(frames), since, round(time.time() - started, 2), notes)
    if save and not summ.empty:
        rep.saved = save_study(summ, len(frames), since)
    return rep


def save_study(summary: pd.DataFrame, n_tickers: int, since: str) -> bool:
    try:
        types: Dict[str, Any] = {}
        for k, g in summary.groupby("type"):
            types[k] = {"horizons": {str(int(r["horizon"])): {kk: (None if (isinstance(v, float) and math.isnan(v)) else v)
                                                              for kk, v in r.items() if kk not in ("type", "icon", "label")}
                                     for _, r in g.iterrows()}}
        payload = {"version": STUDY_VERSION, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "n_tickers": n_tickers, "since": since, "types": types}
        bt.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STUDY_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                       encoding="utf-8")
        tmp.replace(STUDY_FILE)
        with _snap_lock:
            _snap_cache.clear()
        return True
    except Exception as exc:
        logger.warning("Gagal menyimpan event study: %s", exc)
        return False


def load_study() -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(STUDY_FILE.read_text(encoding="utf-8"))
        return data if data.get("version") == STUDY_VERSION else None
    except Exception:
        return None


__all__ = ["CATALYST_TYPES", "TYPE_BY_KEY", "CatalystType", "CatalystEvent", "CatalystSnapshot", "FeedStatus",
           "classify_title", "get_catalysts", "clear_cache", "get_catalysts_bulk", "load_announcements", "breaker_state",
           "EventStudyReport", "run_event_study", "analyze_events", "dedupe_events", "compute_event_returns",
           "summarize_events", "load_study", "PRIMARY_HORIZON", "HORIZONS"]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1].upper() == "STUDY":
        uni = bt.EXTENDED_UNIVERSE["IDX"]
        print(f"Event study katalis · {len(uni)} saham IDX sejak 2019 …")
        r = run_event_study(uni, progress=lambda i, n, t: print(f"  {i}/{n} {t}", end="\r"))
        print()
        if not r.summary.empty:
            print(r.summary[r.summary["horizon"] == PRIMARY_HORIZON].to_string(index=False))
        for n_ in r.notes:
            print("•", n_)
        if r.errors:
            print("Error:", r.errors)
    else:
        t = sys.argv[1] if len(sys.argv) > 1 else "BBCA.JK"
        days = int(sys.argv[2]) if len(sys.argv) > 2 else 90
        snap = get_catalysts(t, days)
        print(f"{t}: status {snap.status.value} · {len(snap.events)} katalis dalam {days} hari · error: {snap.error}")
        for e in snap.events:
            print(f"  {e.when[:10]} {e.icon} {e.label:24s} {e.title[:110]}")
