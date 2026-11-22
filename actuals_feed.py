"""
QuantPulse · actuals_feed.py
============================
Pelengkap ANGKA AKTUAL untuk kalender ekonomi.

Feed utama (nfs.faireconomy.media / ForexFactory JSON) hanya memuat jadwal, forecast & previous —
tidak ada angka aktual. Modul ini mengambil halaman kalender Investing.com (hari ini), membaca data
JSON bawaan halaman (__NEXT_DATA__), menyimpannya ke disk (menumpuk dari waktu ke waktu), lalu
mencocokkan ke event ForexFactory: mata uang sama, jam rilis ±10 menit, nama event mirip
(+ bonus bila forecast/previous sama).

Tidak pernah melempar exception ke pemanggil; kegagalan dikembalikan sebagai catatan teks.
CLI:  python actuals_feed.py            → ambil & tampilkan hasil pencocokan dengan feed minggu ini
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("quantpulse.actuals")

SOURCE_NAME = "Investing.com"
SOURCE_URL = "https://www.investing.com/economic-calendar/"
CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
STORE_FILE = CACHE_DIR / "actuals_store.json"
REFRESH_SECONDS = 600          # ambil ulang paling cepat tiap 10 menit
FAST_REFRESH_SECONDS = 60      # ±20 menit setelah rilis yang angkanya belum masuk: tiap 1 menit
FAST_WINDOW_MIN = 20
KEEP_DAYS = 14                 # simpan angka aktual 2 minggu terakhir
TIME_TOLERANCE_MIN = 10        # selisih jam rilis yang masih dianggap event sama
MIN_MATCH_SCORE = 0.5

_lock = threading.Lock()
_NEXT_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)

# Nama ForexFactory → nama Investing (setelah normalisasi)
_ALIASES: Dict[str, str] = {
    "non farm employment change": "nonfarm payrolls",
    "nonfarm employment change": "nonfarm payrolls",
    "adp non farm employment change": "adp nonfarm employment change",
    "unemployment claims": "initial jobless claims",
    "federal funds rate": "fed interest rate decision",
    "main refinancing rate": "ecb interest rate decision",
    "official bank rate": "boe interest rate decision",
    "boj policy rate": "boj interest rate decision",
    "overnight rate": "boc interest rate decision",
    "cash rate": "rba interest rate decision",
    "official cash rate": "rbnz interest rate decision",
    "snb policy rate": "snb interest rate decision",
}
_PERIOD = {"mom", "yoy", "qoq"}
_DROP = {"prelim", "preliminary", "flash", "final", "revised", "s", "p", "global", "hcob", "the", "of", "and"}


# =============================================================================
# NORMALISASI & PENCOCOKAN
# =============================================================================

def _norm(name: str) -> str:
    s = name.lower()
    s = s.replace("m/m", " mom ").replace("y/y", " yoy ").replace("q/q", " qoq ")
    s = s.replace("non-farm", "nonfarm").replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _tokens(name: str) -> Set[str]:
    s = _norm(name)
    base = " ".join(w for w in s.split() if w not in _PERIOD)
    for k, v in _ALIASES.items():
        if base == k or base.endswith(" " + k):
            s = s.replace(k, v)
    return {w for w in s.split() if w not in _DROP}


def _num(raw: Any) -> Optional[float]:
    s = str(raw or "").strip().replace(",", "")
    m = re.match(r"^([-+]?\d*\.?\d+)\s*([KMBT%]?)", s, re.I)
    if not m:
        return None
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}.get(m.group(2).upper(), 1.0)
    return float(m.group(1)) * mult


def _same(a: Any, b: Any) -> bool:
    x, y = _num(a), _num(b)
    return x is not None and y is not None and abs(x - y) <= 1e-9 + 1e-6 * max(abs(x), abs(y))


def match_score(ff: Dict[str, Any], inv: Dict[str, Any]) -> float:
    """0 = bukan event yang sama; makin tinggi makin yakin."""
    a, b = _tokens(str(ff.get("title", ""))), _tokens(str(inv.get("name", "")))
    if not a or not b:
        return 0.0
    pa, pb = a & _PERIOD, b & _PERIOD
    if pa and pb and pa != pb:          # MoM vs YoY = event berbeda
        return 0.0
    a2, b2 = a - _PERIOD, b - _PERIOD
    score = len(a2 & b2) / max(len(a2 | b2), 1)
    if _same(ff.get("forecast"), inv.get("forecast")):
        score += 0.3
    if _same(ff.get("previous"), inv.get("previous")):
        score += 0.15
    if pa and not pb and inv.get("period_tag"):
        score -= 0.2
    return score


# =============================================================================
# AMBIL & SIMPAN
# =============================================================================

def parse_investing_html(html: str) -> List[Dict[str, Any]]:
    m = _NEXT_RE.search(html or "")
    if not m:
        raise ValueError("data kalender tidak ditemukan di halaman (struktur berubah?)")
    data = json.loads(m.group(1))
    by_date = (data.get("props", {}).get("pageProps", {}).get("state", {})
               .get("economicCalendarStore", {}).get("calendarEventsByDate", {}))
    out: List[Dict[str, Any]] = []
    for rows in by_date.values():
        for e in rows or []:
            if e.get("type") not in (None, "event") or not e.get("time"):
                continue
            suffix = str(e.get("suffix") or "").strip()
            out.append({
                "time": str(e["time"]), "currency": str(e.get("currency") or "").upper(),
                "name": f"{e.get('event', '')} {suffix}".strip(), "actual": str(e.get("actual") or ""),
                "forecast": str(e.get("forecast") or ""), "previous": str(e.get("previous") or ""),
                "period_tag": suffix.strip("()").lower(),
            })
    return out


def _fetch_page() -> str:
    from curl_cffi import requests as creq   # terpasang bersama yfinance
    r = creq.get(SOURCE_URL, impersonate="chrome", timeout=25)
    if r.status_code != 200:
        raise ConnectionError(f"HTTP {r.status_code}")
    return r.text


def _load_store() -> Dict[str, Any]:
    try:
        return json.loads(STORE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"fetched_at": 0, "items": {}}


def _save_store(store: Dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STORE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STORE_FILE)
    except OSError as exc:
        logger.warning("Gagal menyimpan angka aktual: %s", exc)


def refresh_store(force: bool = False, min_interval: float = REFRESH_SECONDS) -> Tuple[Dict[str, Any], str]:
    """Ambil halaman bila sudah lewat `min_interval` detik. Return (store, catatan error atau '')."""
    with _lock:
        store = _load_store()
        if not force and time.time() - float(store.get("fetched_at") or 0) < min_interval:
            return store, ""
        note = ""
        try:
            rows = parse_investing_html(_fetch_page())
            items = store.setdefault("items", {})
            for r in rows:
                if r["actual"] or f"{r['currency']}|{r['time']}|{r['name']}" not in items:
                    items[f"{r['currency']}|{r['time']}|{r['name']}"] = r
            cutoff = (datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)).isoformat()
            store["items"] = {k: v for k, v in items.items() if _iso(v["time"]).isoformat() >= cutoff}
        except Exception as exc:  # noqa: BLE001 — sumber pelengkap; jangan sampai menggagalkan kalender
            note = f"Angka aktual ({SOURCE_NAME}) gagal diambil: {type(exc).__name__}: {str(exc)[:120]}"
            logger.info(note)
        store["fetched_at"] = time.time()   # gagal pun ditunda, agar tidak membebani sumber
        _save_store(store)
        return store, note


def _iso(s: str) -> datetime:
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def merge_actuals(records: Sequence[Dict[str, Any]], now: Optional[datetime] = None,
                  store: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], int, str]:
    """Isi `actual` record ForexFactory yang sudah lewat tapi masih kosong.

    Return (records baru, jumlah terisi, catatan). Record asli tidak diubah.
    """
    now = now or datetime.now(timezone.utc)
    out = [dict(r) for r in records]
    need = []
    for r in out:
        try:
            t = _iso(r.get("date", ""))
        except (ValueError, TypeError):
            continue
        if not str(r.get("actual") or "").strip() and t <= now and now - t <= timedelta(days=KEEP_DAYS):
            need.append((r, t))
    if not need:
        return out, 0, ""
    note = ""
    if store is None:
        just_released = any(now - t <= timedelta(minutes=FAST_WINDOW_MIN) for _, t in need)
        store, note = refresh_store(min_interval=FAST_REFRESH_SECONDS if just_released else REFRESH_SECONDS)
    cands: List[Tuple[datetime, Dict[str, Any]]] = []
    for v in (store.get("items") or {}).values():
        if v.get("actual"):
            try:
                cands.append((_iso(v["time"]), v))
            except (ValueError, TypeError, KeyError):
                pass
    used: Set[int] = set()
    filled = 0
    for r, t in need:
        ccy = str(r.get("country", "")).upper()
        best, best_s = None, MIN_MATCH_SCORE
        for idx, (ct, c) in enumerate(cands):
            if idx in used or c["currency"] != ccy or abs((ct - t).total_seconds()) > TIME_TOLERANCE_MIN * 60:
                continue
            s = match_score(r, c)
            if s > best_s:
                best, best_s = idx, s
        if best is not None:
            used.add(best)
            r["actual"] = cands[best][1]["actual"]
            r["actual_source"] = SOURCE_NAME
            filled += 1
    return out, filled, note


if __name__ == "__main__":
    from forex_news_engine import load_calendar_records
    recs, *_ = load_calendar_records()
    st, err = refresh_store(force=True)
    print(f"Simpanan: {len(st.get('items', {}))} event · error: {err or '-'}")
    merged, n, _ = merge_actuals(recs, store=st)
    print(f"Terisi {n} angka aktual")
    for r in merged:
        if r.get("actual_source"):
            print(f"  {r['date'][:16]} {r['country']} {r['title']:<40} F {r.get('forecast',''):>8}  A {r['actual']}")
