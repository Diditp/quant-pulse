"""
market_news.py
==============

QuantPulse — Berita pasar terbaru (Saham IDX & Crypto) dari Google News RSS (gratis, tanpa API key).

* Kategori pasar: IHSG/BEI, Indeks global (MSCI/FTSE), Regulator & BI, Asing & Rupiah, Komoditas, Crypto.
* Per ticker: "<KODE> saham" (IDX) / nama koin (Crypto) untuk Deep-Dive.
* Penanda "⚠️ Penting" = judul memuat kata kunci yang biasanya menggerakkan pasar (MSCI, rebalancing, suspensi,
  BI-Rate, OJK, free float, akuisisi, …). Ini HANYA penyaring kata kunci — berita tidak memengaruhi skor dan
  dampaknya ke harga belum diuji.
* Cache memori 15 menit + salinan disk `.qp_cache/news/` sebagai cadangan saat feed tidak bisa diakses.

Kontrak publik:
    feed = get_market_news(days=7)            # NewsFeed (tidak raise)
    feed = get_ticker_news("BBRI.JK", days=14)
CLI:  python market_news.py           (uji akses + contoh judul)
      python market_news.py BBRI.JK
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("quantpulse.news")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache"))) / "news"
TTL_S = 15 * 60
TIMEOUT = 15
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/126.0 Safari/537.36")
GN_URL = "https://news.google.com/rss/search?q={q}&hl=id&gl=ID&ceid=ID:id"

MARKET_QUERIES: Dict[str, str] = {
    "IHSG & BEI": 'IHSG OR "Bursa Efek Indonesia" OR "pasar saham Indonesia"',
    "Indeks global": 'MSCI Indonesia OR "FTSE Russell" Indonesia OR "rebalancing indeks" OR "indeks MSCI"',
    "Regulator & BI": '"OJK" pasar modal OR "BI-Rate" OR "Bank Indonesia" suku bunga OR "Kemenkeu" pajak saham',
    "Asing & Rupiah": '"investor asing" saham OR "net sell asing" OR "net buy asing" OR rupiah dolar',
    "Komoditas": '"harga batu bara" OR "harga nikel" OR "harga CPO" OR "harga emas" saham',
    "Crypto": 'bitcoin OR ethereum OR "aset kripto" OR crypto',
}

# Kata kunci (huruf kecil) → alasan singkat. Dicek pada judul.
IMPORTANT_KEYWORDS: Dict[str, str] = {
    "msci": "indeks MSCI", "ftse": "indeks FTSE", "rebalanc": "rebalancing indeks", "standalone": "status indeks",
    "frontier market": "status indeks", "emerging market": "status indeks", "free float": "free float",
    "suspensi": "suspensi", "suspend": "suspensi", "delisting": "delisting", "unusual market": "UMA",
    "uma": "UMA", "short selling": "short selling", "auto reject": "auto reject", "trading halt": "trading halt",
    "bi-rate": "suku bunga BI", "bi rate": "suku bunga BI", "suku bunga": "suku bunga", "the fed": "The Fed",
    "fomc": "The Fed", "ojk": "OJK", "pajak": "pajak", "tarif": "tarif", "gagal bayar": "gagal bayar",
    "default": "gagal bayar", "pailit": "pailit", "pkpu": "PKPU", "akuisisi": "akuisisi", "merger": "merger",
    "right issue": "right issue", "rights issue": "right issue", "hmetd": "right issue", "buyback": "buyback",
    "tender offer": "tender offer", "stock split": "stock split", "ipo": "IPO", "net sell": "aliran asing",
    "net buy": "aliran asing", "etf": "ETF", "halving": "halving", "sec": "regulator AS", "hack": "peretasan",
    "diretas": "peretasan", "bangkrut": "pailit", "kpk": "hukum", "korupsi": "hukum", "kejagung": "hukum",
}


@dataclass
class NewsItem:
    title: str
    source: str
    url: str
    published: Optional[str]            # ISO UTC
    category: str
    important: bool = False
    reasons: List[str] = field(default_factory=list)


@dataclass
class NewsFeed:
    items: List[NewsItem]
    status: str                          # LIVE / CACHE / UNAVAILABLE
    errors: Dict[str, str] = field(default_factory=dict)
    fetched: Optional[str] = None


_mem: Dict[str, Tuple[float, NewsFeed]] = {}
_lock = threading.Lock()


# =============================================================================
# HTTP + PARSE
# =============================================================================

def _get(url: str) -> str:
    """requests biasa; bila ditolak/timeout → curl_cffi (impersonasi Chrome). Raise ConnectionError."""
    first: Optional[Exception] = None
    try:
        import requests
        r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/rss+xml,*/*"}, timeout=TIMEOUT)
        if r.status_code == 200:
            return r.text
        first = ValueError(f"HTTP {r.status_code}")
    except Exception as exc:
        first = exc
    try:
        from curl_cffi import requests as creq
        r = creq.get(url, impersonate="chrome", timeout=TIMEOUT)
        if r.status_code == 200:
            return r.text
        raise ValueError(f"HTTP {r.status_code}")
    except Exception as exc2:
        raise ConnectionError(f"{type(first).__name__}: {str(first)[:70]} | curl_cffi: {str(exc2)[:60]}")


_KW_PATTERNS = [(re.compile(r"\b" + re.escape(kw) + (r"\b" if len(kw) <= 4 else ""), re.I), why)
                for kw, why in IMPORTANT_KEYWORDS.items()]


def tag_importance(title: str) -> List[str]:
    """Alasan 'penting' dari kata kunci di judul (kata pendek harus utuh: 'ipo' ≠ 'dipotong')."""
    return sorted({why for pat, why in _KW_PATTERNS if pat.search(title)})


def parse_rss(xml_text: str, category: str) -> List[NewsItem]:
    """Parse RSS Google News (judul "Judul - Sumber"). Toleran terhadap feed lain berformat RSS 2.0."""
    root = ET.fromstring(xml_text)
    out: List[NewsItem] = []
    for it in root.iter("item"):
        title = html.unescape((it.findtext("title") or "").strip())
        if not title:
            continue
        src_el = it.find("source")
        source = (src_el.text or "").strip() if src_el is not None and src_el.text else ""
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].strip()
        elif not source and " - " in title:
            title, source = title.rsplit(" - ", 1)
        pub = it.findtext("pubDate")
        iso = None
        if pub:
            try:
                iso = parsedate_to_datetime(pub).astimezone(timezone.utc).isoformat(timespec="minutes")
            except Exception:
                iso = None
        why = tag_importance(title)
        out.append(NewsItem(title, source or "—", (it.findtext("link") or "").strip(), iso, category,
                            bool(why), why))
    return out


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()[:90]


def _dedupe_sort(items: Sequence[NewsItem], days: int, limit: int) -> List[NewsItem]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    seen: Dict[str, NewsItem] = {}
    for n in items:
        if n.published:
            try:
                if datetime.fromisoformat(n.published) < cutoff:
                    continue
            except Exception:
                pass
        k = _norm(n.title)
        if k and k not in seen:
            seen[k] = n
    return sorted(seen.values(), key=lambda n: n.published or "", reverse=True)[:limit]


# =============================================================================
# CACHE DISK
# =============================================================================

def _disk_path(key: str) -> Path:
    return CACHE_DIR / f"{hashlib.md5(key.encode()).hexdigest()[:16]}.json"


def _save_disk(key: str, feed: NewsFeed) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _disk_path(key).write_text(json.dumps({"fetched": feed.fetched, "items": [asdict(i) for i in feed.items]},
                                              ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.warning("Cache berita gagal ditulis: %s", exc)


def _load_disk(key: str) -> Optional[NewsFeed]:
    try:
        d = json.loads(_disk_path(key).read_text(encoding="utf-8"))
        return NewsFeed([NewsItem(**i) for i in d.get("items", [])], "CACHE", fetched=d.get("fetched"))
    except Exception:
        return None


# =============================================================================
# PUBLIK
# =============================================================================

def _fetch_queries(key: str, queries: Dict[str, str], days: int, limit: int, force: bool = False) -> NewsFeed:
    now = time.time()
    with _lock:
        hit = _mem.get(key)
        if hit and hit[0] > now and not force:
            return hit[1]
    items: List[NewsItem] = []
    errors: Dict[str, str] = {}
    for cat, q in queries.items():
        url = GN_URL.format(q=urllib.parse.quote(f"{q} when:{days}d"))
        try:
            items.extend(parse_rss(_get(url), cat))
        except Exception as exc:
            errors[cat] = f"{type(exc).__name__}: {str(exc)[:120]}"
    if items:
        feed = NewsFeed(_dedupe_sort(items, days, limit), "LIVE", errors,
                        datetime.now(timezone.utc).isoformat(timespec="minutes"))
        _save_disk(key, feed)
        ttl = TTL_S
    else:
        feed = _load_disk(key) or NewsFeed([], "UNAVAILABLE")
        feed.errors = errors
        ttl = 120                                     # coba lagi lebih cepat bila gagal
    with _lock:
        _mem[key] = (now + ttl, feed)
    return feed


def get_market_news(days: int = 7, limit: int = 60, force: bool = False) -> NewsFeed:
    """Berita pasar Indonesia + crypto (semua kategori). Tidak raise."""
    return _fetch_queries(f"market|{days}|{limit}", MARKET_QUERIES, days, limit, force)


def ticker_query(ticker: str) -> Tuple[str, str]:
    """(kategori, query Google News) untuk satu ticker."""
    t = ticker.strip().upper()
    if t.endswith(".JK"):
        code = t[:-3]
        return code, f'"{code}" saham'
    base = re.split(r"[/\-:]", t)[0]
    names = {"BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana", "BNB": "BNB", "XRP": "XRP ripple",
             "DOGE": "dogecoin", "ADA": "cardano", "AVAX": "avalanche crypto", "LINK": "chainlink",
             "DOT": "polkadot", "TON": "toncoin", "SUI": "sui crypto"}
    return base, names.get(base, f"{base} crypto")


def get_ticker_news(ticker: str, days: int = 14, limit: int = 12, force: bool = False) -> NewsFeed:
    cat, q = ticker_query(ticker)
    return _fetch_queries(f"ticker|{ticker.upper()}|{days}|{limit}", {cat: q}, days, limit, force)


def clear_cache() -> None:
    with _lock:
        _mem.clear()


__all__ = ["get_market_news", "get_ticker_news", "NewsFeed", "NewsItem", "MARKET_QUERIES", "tag_importance",
           "parse_rss", "clear_cache"]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        f = get_ticker_news(sys.argv[1], force=True)
    else:
        f = get_market_news(force=True)
    print(f"Status: {f.status} · {len(f.items)} berita · gagal: {f.errors or '-'}")
    for n in f.items[:25]:
        flag = "⚠️ " if n.important else "   "
        print(f"{flag}{(n.published or '')[:16]} [{n.category}] {n.title[:110]} — {n.source}")
