"""
ipo_engine.py
=============

QuantPulse — IPO saham IDX: daftar IPO (e-IPO), checklist otomatis, dan statistik riwayat IPO.

Sumber
  * e-ipo.co.id (sistem resmi BEI/KSEI): daftar IPO + halaman detail (kode, sektor, jumlah saham, % saham
    publik, underwriter, jadwal book building / penawaran / pencatatan, harga, waran, link prospektus).
  * Yahoo Finance (harga harian TIDAK disesuaikan dividen, disesuaikan split) untuk kinerja sesudah listing.

Statistik riwayat (BUKAN prediksi; belum teruji sebagai sinyal):
  * Hari 1: return close vs harga IPO; "ARA" = naik ≥ batas auto-reject (35% harga ≤ Rp200, 25% ≤ Rp5.000,
    20% di atasnya; toleransi 2 poin) DAN close = high hari itu. ARA beruntun = jumlah hari ARA berturut-turut
    sejak hari pertama.
  * Return hari ke-5 & ke-20 bursa vs harga IPO; drawdown terburuk 20 hari.
  * Dikelompokkan menurut underwriter utama (penjamin emisi pertama), ukuran dana, % saham publik, waran, harga.

Kontrak publik
  db = crawl(progress=None)                    # unduh/perbarui daftar + detail; disimpan .qp_cache/ipo/ipo_db.json
  hist = build_history(db, progress=None)     # kinerja sesudah listing (DataFrame); disimpan ke db
  similar_stats(rec, hist) / checklist(rec, hist) / group_stats(hist, "lead_uw")
  load_db()                                    # tanpa jaringan
CLI
  python ipo_engine.py            # perbarui + ringkasan
  python ipo_engine.py PROBE      # simpan contoh halaman mentah (diagnosa)
  python ipo_engine.py PDF        # unduh contoh prospektus ringkas (diagnosa, untuk parser PDF)
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date
from html import unescape
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import numpy as np
import pandas as pd

logger = logging.getLogger("quantpulse.ipo")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
IPO_DIR = CACHE_DIR / "ipo"
DB_FILE = IPO_DIR / "ipo_db.json"
PROBE_DIR = IPO_DIR / "probe"

EIPO = "https://e-ipo.co.id"
LIST_URL = EIPO + "/id/ipo/index?page={page}&per-page=12"
TIMEOUT = 25
PAUSE = float(os.getenv("QP_EIPO_INTERVAL", "1.5"))       # jeda antar-request (sopan ke server)
MAX_PAGES = 60
ACTIVE_REFRESH_S = 6 * 3600                                # IPO yang masih berjalan: detail diperbarui tiap 6 jam

ACTIVE = ("Pre-Effective", "Book Building", "Waiting For Offering", "Offering", "Allotment")
DONE = ("Closed",)
DEAD = ("Postponed", "Canceled")
STATUS_ID = {"Pre-Effective": "Pra-efektif", "Book Building": "Book building", "Waiting For Offering":
             "Menunggu penawaran", "Offering": "Penawaran umum", "Allotment": "Penjatahan", "Closed": "Selesai",
             "Postponed": "Ditunda", "Canceled": "Batal"}

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MONTHS.update({"mei": 5, "agu": 8, "agt": 8, "okt": 10, "des": 12, "nop": 11})


# =============================================================================
# PARSER (struktur HTML e-IPO, dicek dari halaman asli 5 Nov 2026)
# =============================================================================

@dataclass
class IpoRecord:
    id: int
    code: str = ""
    name: str = ""
    status: str = ""
    url: str = ""
    sector: str = ""
    subsector: str = ""
    business: str = ""
    summary: str = ""
    website: str = ""
    shares: Optional[int] = None              # lembar ditawarkan
    float_pct: Optional[float] = None         # % dari total saham dicatatkan
    admin: str = ""
    underwriters: List[str] = field(default_factory=list)
    bb_start: Optional[str] = None
    bb_end: Optional[str] = None
    bb_low: Optional[float] = None
    bb_high: Optional[float] = None
    offer_start: Optional[str] = None
    offer_end: Optional[str] = None
    final_price: Optional[float] = None
    allot_date: Optional[str] = None
    dist_date: Optional[str] = None
    listing_date: Optional[str] = None
    warrant_ratio: str = ""
    warrant_price: Optional[float] = None
    syariah: bool = False
    prospectus_url: str = ""
    prospectus_summary_url: str = ""
    fetched: float = 0.0
    perf: Dict[str, Any] = field(default_factory=dict)
    prospectus: Dict[str, Any] = field(default_factory=dict)     # hasil baca prospektus ringkas (PDF)

    @property
    def price(self) -> Optional[float]:
        """Harga final, atau batas atas book building bila belum final."""
        return self.final_price if self.final_price else self.bb_high

    @property
    def size_bn(self) -> Optional[float]:
        """Dana IPO (Rp miliar) = lembar × harga."""
        p = self.price
        return round(self.shares * p / 1e9, 1) if self.shares and p else None

    @property
    def lead_uw(self) -> str:
        return self.underwriters[0] if self.underwriters else ""

    @property
    def status_id(self) -> str:
        return STATUS_ID.get(self.status, self.status)


def _txt(x: str) -> str:
    x = re.sub(r"<br\s*/?>", "\n", x, flags=re.I)
    x = re.sub(r"<[^>]+>", " ", x)
    return re.sub(r"[ \t\r\f\v]+", " ", unescape(x)).strip()


def _date(s: str) -> Optional[str]:
    m = re.search(r"(\d{1,2})\s+([A-Za-z]{3})[A-Za-z]*\s+(\d{4})", s or "")
    if not m:
        return None
    mon = _MONTHS.get(m.group(2).lower())
    try:
        return date(int(m.group(3)), mon, int(m.group(1))).isoformat() if mon else None
    except ValueError:
        return None


def _dates(s: str) -> Tuple[Optional[str], Optional[str]]:
    parts = re.findall(r"\d{1,2}\s+[A-Za-z]{3,}\s+\d{4}", s or "")
    return (_date(parts[0]) if parts else None, _date(parts[1]) if len(parts) > 1 else None)


def _int(s: str) -> Optional[int]:
    d = re.sub(r"[^\d]", "", s or "")
    return int(d) if d else None


def _rp(s: str) -> List[float]:
    return [float(x.replace(".", "")) for x in re.findall(r"Rp\s*([\d.]+)", s or "")]


def _float(s: str) -> Optional[float]:
    m = re.search(r"[\d]+(?:[.,]\d+)?", s or "")
    return float(m.group(0).replace(",", ".")) if m else None


def parse_list(html: str) -> List[Dict[str, Any]]:
    """Kartu di halaman daftar → [{id, status, code, name, url}]."""
    out = []
    for m in re.finditer(r'<div data-key="(\d+)">(.*?)(?=<div data-key="\d+">|<div class=\'row margin-top20\'>|$)',
                         html, flags=re.S):
        block = m.group(2)
        st_ = re.search(r'<div class="pricing-title">\s*<h3>([^<]+)</h3>', block)
        nm = re.search(r'<h5 class="nobottommargin">(.*?)</h5>', block, flags=re.S)
        href = re.search(r'href="(/id/ipo/\d+/[^"]+)"', block)
        name, code = "", ""
        if nm:
            lines = [x.strip() for x in _txt(nm.group(1)).split("\n") if x.strip()]
            name = lines[0] if lines else ""
            code = next((x.strip("() ") for x in lines[1:] if x.startswith("(")), "")
        out.append({"id": int(m.group(1)), "status": (st_.group(1).strip() if st_ else ""), "code": code,
                    "name": name, "url": urljoin(EIPO, href.group(1)) if href else "",
                    "syariah": ">Syariah<" in block})
    return out


def parse_detail(html: str, ipo_id: int, url: str = "") -> IpoRecord:
    r = IpoRecord(id=ipo_id, url=url, fetched=time.time())
    t = re.search(r'<h1 class="panel-title">(.*?)</h1>', html, flags=re.S)
    r.name = _txt(t.group(1)) if t else ""
    # Kolom kiri: <h5 class="nomargin">Label</h5><p>nilai</p>
    left: Dict[str, str] = {}
    for m in re.finditer(r'<h5 class="nomargin">(.*?)</h5>\s*((?:<p>.*?</p>\s*)+)', html, flags=re.S):
        left[_txt(m.group(1)).lower()] = m.group(2)
    g = lambda k: left.get(k, "")                       # noqa: E731
    r.code = _txt(g("kode emiten")).split()[0] if _txt(g("kode emiten")) else ""
    r.sector, r.subsector = _txt(g("sektor")), _txt(g("subsektor"))
    r.business = _txt(g("bidang usaha"))
    r.summary = _txt(g("ringkasan perusahaan emiten"))[:1500]
    w = re.search(r'href="([^"]+)"', g("situs perusahaan emiten"))
    r.website = w.group(1) if w else ""
    r.shares = _int(_txt(g("jumlah saham ditawarkan")))
    r.float_pct = _float(_txt(g("% dari total saham dicatatkan")))
    r.admin = _txt(g("partisipan admin"))
    r.underwriters = [x.strip() for x in _txt(g("penjamin emisi efek")).split("\n") if x.strip()]
    # Kolom kanan: status + list-group-item (judul h5, isi p)
    s = re.search(r'<div class="panel panel\w*">\s*<h5 class="panel-heading[^"]*">\s*([^<]+?)\s*</h5>', html)
    r.status = s.group(1).strip() if s else ""
    for m in re.finditer(r'<div class="list-group-item">(.*?)</div>', html, flags=re.S):
        item = m.group(1)
        hs = [_txt(x) for x in re.findall(r"<h5[^>]*>(.*?)</h5>", item, flags=re.S)]
        ps = [_txt(x) for x in re.findall(r"<p[^>]*>(.*?)</p>", item, flags=re.S)]
        if not hs:
            continue
        head = hs[0].lower()
        joined = " ".join(ps)
        if head.startswith("saham ditawarkan") and not r.shares:
            lots = _int(joined)
            r.shares = lots * 100 if lots else None
        elif head.startswith("book building"):
            r.bb_start, r.bb_end = _dates(joined)
            rp = _rp(joined)
            if rp:
                r.bb_low, r.bb_high = min(rp), max(rp)
        elif head.startswith("penawaran umum"):
            r.offer_start, r.offer_end = _dates(joined)
            rp = _rp(joined)
            r.final_price = rp[0] if rp else None
        elif head.startswith("penjatahan"):
            r.allot_date = _dates(joined)[0]
        elif head.startswith("distribusi"):
            r.dist_date = _dates(joined)[0]
        elif head.startswith("tanggal pencatatan"):
            r.listing_date = _dates(joined)[0]
        elif head.startswith("waran"):
            r.warrant_ratio = ps[0] if ps else ""
            rp = _rp(" ".join(ps[1:]))
            r.warrant_price = rp[0] if rp else None
        elif head.startswith("prospektus"):
            links = re.findall(r'href="([^"]*get-propectus-file[^"]*)"', item)
            for ln in links:
                full = urljoin(EIPO, unescape(ln))
                if "type=summary" in full:
                    r.prospectus_summary_url = full
                else:
                    r.prospectus_url = full
    return r


# =============================================================================
# CRAWL
# =============================================================================

_lock = threading.Lock()
_last = [0.0]


def _session():
    try:
        from curl_cffi import requests as creq   # terpasang bersama yfinance; meniru browser
        return creq.Session(impersonate="chrome")
    except Exception:
        import requests
        s = requests.Session()
        s.headers["User-Agent"] = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                   "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
        return s


def _get(sess: Any, url: str) -> str:
    with _lock:                                   # berurutan + jeda: e-IPO server publik BEI
        wait = PAUSE - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            r = sess.get(url, timeout=TIMEOUT, headers={"Accept-Language": "id-ID,id;q=0.9"})
        finally:
            _last[0] = time.time()
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} {url}")
    return r.text


def load_db() -> Dict[int, IpoRecord]:
    try:
        raw = json.loads(DB_FILE.read_text(encoding="utf-8"))
        keys = set(IpoRecord.__dataclass_fields__)
        return {int(k): IpoRecord(**{f: x for f, x in v.items() if f in keys}) for k, v in raw.get("ipos", {}).items()}
    except Exception:
        return {}


def save_db(db: Dict[int, IpoRecord]) -> None:
    try:
        IPO_DIR.mkdir(parents=True, exist_ok=True)
        tmp = DB_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"saved": time.time(), "ipos": {str(k): asdict(v) for k, v in db.items()}},
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, DB_FILE)
    except Exception as exc:
        logger.warning("Gagal menyimpan ipo_db: %s", exc)


def db_age_hours() -> Optional[float]:
    try:
        return (time.time() - DB_FILE.stat().st_mtime) / 3600
    except Exception:
        return None


def crawl(progress: Optional[Callable[[int, int, str], None]] = None) -> Tuple[Dict[int, IpoRecord], List[str]]:
    """Perbarui daftar (semua halaman, ±30 dtk) & detail IPO. Detail IPO selesai/batal tidak diunduh ulang.
    Tidak raise."""
    db = load_db()
    notes: List[str] = []
    sess = _session()
    cards: List[Dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        try:
            items = parse_list(_get(sess, LIST_URL.format(page=page)))
        except Exception as exc:
            notes.append(f"Halaman daftar {page} gagal: {exc}")
            break
        if not items:
            break
        cards.extend(items)
        if progress:
            progress(page, page + 1, f"daftar halaman {page}")
    todo = []
    now = time.time()
    for c in cards:
        rec = db.get(c["id"])
        stale = rec is None or (c["status"] != rec.status) or (
            c["status"] in ACTIVE and now - rec.fetched > ACTIVE_REFRESH_S) or (
            c["status"] in DONE and not rec.listing_date)
        if stale and c["url"]:
            todo.append(c)
    for i, c in enumerate(todo, 1):
        try:
            rec = parse_detail(_get(sess, c["url"]), c["id"], c["url"])
            rec.status = rec.status or c["status"]
            rec.code = rec.code or c["code"]
            rec.syariah = bool(c.get("syariah"))
            old = db.get(c["id"])
            if old is not None:
                rec.perf = old.perf
                if old.status == rec.status:
                    rec.prospectus = old.prospectus
            db[c["id"]] = rec
        except Exception as exc:
            notes.append(f"Detail {c['code'] or c['id']} gagal: {exc}")
        if progress:
            progress(i, len(todo), f"detail {c['code'] or c['id']}")
        if i % 25 == 0:
            save_db(db)
    # Prospektus ringkas untuk IPO yang masih berjalan / segera listing
    todo_pdf = [r for r in active(db) if r.prospectus_summary_url and not r.prospectus.get("ok")
                and r.prospectus.get("tries", 0) < 3]
    for i, r in enumerate(todo_pdf, 1):
        if progress:
            progress(i, len(todo_pdf), f"prospektus {r.code}")
        r.prospectus = read_prospectus(sess, r)
        if r.prospectus.get("error"):
            notes.append(f"Prospektus {r.code}: {r.prospectus['error']}")
    save_db(db)
    if not cards:
        notes.append("Daftar e-IPO tidak bisa diakses — memakai data tersimpan.")
    return db, notes


# =============================================================================
# PROSPEKTUS RINGKAS (PDF): penggunaan dana, laba bersih, ekuitas, PER/PBV
# Pola dicek pada prospektus ringkas ANDA, BACH, EMMI, RANS (Nov 2026). PDF hasil scan (mis. PRDL) tidak terbaca.
# =============================================================================

_NUM = r"\(?-?\d{1,3}(?:\.\d{3})+(?:,\d+)?\)?|-(?=\s)"
_NUMS = rf"((?:\s*(?:{_NUM}))+)"
NI_LABEL = (r"(?:laba|\(?rugi\)?)\s*(?:\(rugi\)\s*)?(?:neto|bersih)?\s*(?:\(rugi\)\s*)?(?:periode\s*/?\s*)?"
            r"(?:tahun\s*)?berjalan(?:\s*yang dapat diatribusikan kepada pemilik entitas induk)?")
EQ_LABEL = r"(?:total|jumlah)\s+ekuitas"
USE_CLASSES: Tuple[Tuple[str, str], ...] = (
    ("Bayar utang", r"utang|hutang|pinjaman|pelunasan|fasilitas kredit"),
    ("Ekspansi / belanja modal", r"belanja modal|capital expenditure|capex|pembelian (?:alat|mesin|tanah|bangunan|aset|"
                                 r"kapal|armada|peralatan|genset)|pembangunan|ekspansi|pengembangan (?:usaha|bisnis)|"
                                 r"akuisisi|penyertaan|penyetoran modal|entitas (?:usaha )?baru|entitas anak|investasi|"
                                 r"pabrik|gudang|pembukaan (?:cabang|gerai|toko)|renovasi"),
    ("Modal kerja", r"modal kerja|belanja operasional|operational expenditure|biaya operasional"),
)


def _norm_pdf(text: str) -> str:
    t = text.replace("\u00a0", " ")
    t = re.sub(r"(\d)\.\s+(\d{3})", r"\1.\2", t)            # "1.004.155.159. 435"
    t = re.sub(r"\s*\|\s*|\n", " ", t)
    return re.sub(r"[ \t]+", " ", t)


def _to_num(s: str) -> Optional[float]:
    s = s.strip()
    if s in ("-", ""):
        return 0.0
    neg = s.startswith("(") or s.startswith("-")
    try:
        v = float(s.strip("()-").replace(".", "").replace(",", "."))
    except ValueError:
        return None
    return -v if neg else v


def _rows(t: str, label: str) -> List[Tuple[int, List[float]]]:
    out = []
    for m in re.finditer(label + _NUMS, t, flags=re.I):
        vals = [v for v in (_to_num(x) for x in re.findall(_NUM, m.group(m.lastindex))) if v is not None]
        if vals and max(abs(v) for v in vals) >= 1e5:
            out.append((m.start(), vals))
    return out


_MONTH_N = {"januari": 1, "jan": 1, "februari": 2, "feb": 2, "maret": 3, "mar": 3, "april": 4, "apr": 4, "mei": 5,
            "juni": 6, "jun": 6, "juli": 7, "jul": 7, "agustus": 8, "agu": 8, "september": 9, "sep": 9,
            "oktober": 10, "okt": 10, "november": 11, "nov": 11}


def _interim_months(t: str, pos: int) -> Optional[int]:
    seg = t[max(0, pos - 2500):pos]
    best = None
    for m in re.finditer(r"((?:(?:19|20)\d{2}\*?\s+)+(?:19|20)\d{2}\*?)", seg):
        best = m
    if not best:
        return None
    mm = re.search(r"(?i)\b(" + "|".join(sorted(_MONTH_N, key=len, reverse=True)) + r")\b",
                   seg[max(0, best.start() - 120):best.start()])
    return _MONTH_N.get(mm.group(1).lower()) if mm else None


def _years_before(t: str, pos: int) -> Tuple[List[int], bool]:
    seg = t[max(0, pos - 2500):pos]
    best = None
    for m in re.finditer(r"((?:(?:19|20)\d{2}\*?\s+)+(?:19|20)\d{2}\*?)", seg):
        best = m
    if not best:
        return [], False
    ys = [int(y) for y in re.findall(r"(?:19|20)\d{2}", best.group(1))]
    head = seg[max(0, best.start() - 120):best.start()]
    interim = bool(re.search(r"(?i)\b(januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|"
                             r"jan|feb|mar|apr|jun|jul|agu|sep|okt|nov)\b", head))
    return ys, interim


def _latest_full_idx(ys: List[int], interim: bool, n: int) -> int:
    """Kolom tahun penuh terbaru: deret tahun menurun-berurutan paling belakang (kolom interim di depannya)."""
    if not interim or len(ys) < 2:
        return 0
    run = 1
    for i in range(len(ys) - 1, 0, -1):
        if ys[i - 1] == ys[i] + 1:
            run += 1
        else:
            break
    return min(max(0, len(ys) - run), n - 1)


def parse_use_of_funds(t: str) -> List[Dict[str, Any]]:
    """Butir utama rencana penggunaan dana → [{pct, class, text}] (pct dari % atau proporsi Rp)."""
    m = re.search(r"(?:RENCANA\s+)?PENGGUNAAN\s+DANA\s+(?:YANG|HASIL)", t)
    if not m:
        return []
    seg = t[m.end(): m.end() + 9000]
    stop = re.search(r"(?i)(pernyataan utang|ikhtisar data keuangan|keterangan lebih lengkap mengenai rencana|"
                     r"rincian mengenai rencana|kejadian dan transaksi|analisis dan pembahasan|faktor risiko)", seg)
    seg = seg[: stop.start()] if stop else seg
    starts, want = [], 1
    for it in re.finditer(r"(?:^|\s)(\d{1,2})[.)]\s+(?=(?:sisanya|sekitar|sebesar|sebanyak|kurang lebih|seluruhnya|"
                          r"maksimal|rp|\d))", seg, flags=re.I):
        if int(it.group(1)) == want:
            starts.append(it.start())
            want += 1
    items = []
    for i, st_ in enumerate(starts):
        body = seg[st_: starts[i + 1] if i + 1 < len(starts) else len(seg)]
        head = body[:160]
        pct = re.search(r"(\d{1,3}(?:,\d+)?)\s*%", head)
        rp = re.search(r"Rp\.?\s*([\d.]+(?:,\d+)?)", head)
        found = []
        for name, rx in USE_CLASSES:
            mm = re.search(rx, body[:350], flags=re.I)
            if mm:
                found.append((mm.start(), name))
        items.append({"pct": float(pct.group(1).replace(",", ".")) if pct and (not rp or pct.start() < rp.start()) else None,
                      "rp": _to_num(rp.group(1)) if rp and not (pct and pct.start() < rp.start()) else None,
                      "class": min(found)[1] if found else "Lainnya",
                      "text": re.sub(r"\s*\([^)]*\)", "", body)[:200].strip()})
    if not items:
        return []
    known = sum(i["pct"] for i in items if i["pct"] is not None)
    rp_items = [i for i in items if i["pct"] is None and i["rp"]]
    rest = [i for i in items if i["pct"] is None and not i["rp"]]
    if rp_items:
        share = max(0.0, 100.0 - known) if known else 100.0
        total = sum(i["rp"] for i in rp_items)
        share_rp = share * (1 if not rest else 0.9)            # sisa tanpa angka diberi porsi kecil
        for i in rp_items:
            i["pct"] = round(share_rp * i["rp"] / total, 1)
    left = max(0.0, 100.0 - sum(i["pct"] or 0 for i in items))
    for i in rest:
        i["pct"] = round(left / len(rest), 1)
    return items


def parse_prospectus_text(raw: str) -> Dict[str, Any]:
    t = _norm_pdf(raw)
    out: Dict[str, Any] = {"chars": len(raw)}
    scale = 1e6 if re.search(r"(?i)dalam jutaan rupiah", t) else (1e3 if re.search(r"(?i)dalam ribuan rupiah", t) else 1.0)
    rows = _rows(t, NI_LABEL)
    table = [(p, v) for p, v in rows if len(v) >= 2]
    for pos, vals in (table or rows)[:1]:
        ys, interim = _years_before(t, pos)
        k = _latest_full_idx(ys, interim, len(vals)) if len(ys) == len(vals) else 0
        out.update({"ni": vals[k] * scale, "ni_year": ys[k] if len(ys) == len(vals) else None,
                    "ni_interim": vals[0] * scale if k > 0 else None,
                    "ni_interim_months": _interim_months(t, pos) if k > 0 else None,
                    "ni_prev": vals[k + 1] * scale if len(vals) > k + 1 else None})
    eq = _rows(t, EQ_LABEL)
    if eq:
        out["equity"] = eq[0][1][0] * scale
    m = re.search(r"\bPER\b\s*(?:sebesar\s*)?(\d{1,4}(?:,\d+)?)\s*(?:x|kali)?(?=\s)", t)
    if m:
        out["per_stated"] = float(m.group(1).replace(",", "."))
    m = re.search(r"\bPBV\b\s*(?:sebesar\s*)?(\d{1,3}(?:,\d+)?)\s*(?:x|kali)?(?=\s)", t)
    if m:
        out["pbv_stated"] = float(m.group(1).replace(",", "."))
    m = re.search(r"(?i)rata\s*-?\s*rata\s+(\d{1,4},\d{1,2})\s+(\d{1,4},\d{1,2})", t)
    if m:
        out["peer_per"], out["peer_pbv"] = float(m.group(1).replace(",", ".")), float(m.group(2).replace(",", "."))
    out["use_of_funds"] = parse_use_of_funds(t)
    return out


def pdf_text(data: bytes) -> str:
    """Teks PDF dengan pypdf (pip install pypdf). '' bila tidak bisa dibaca."""
    try:
        import io
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("paket pypdf belum terpasang — jalankan: python -m pip install pypdf") from exc
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((pg.extract_text() or "") for pg in reader.pages)


def read_prospectus(sess: Any, rec: IpoRecord) -> Dict[str, Any]:
    """Unduh (cache) & baca prospektus ringkas. Tidak raise."""
    tries = int(rec.prospectus.get("tries", 0)) + 1
    try:
        pdf_dir = IPO_DIR / "pdf"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        path = pdf_dir / f"{rec.id}_{rec.code or 'x'}_ringkas.pdf"
        if path.exists() and path.stat().st_size > 1000:
            data = path.read_bytes()
        else:
            data = sess.get(rec.prospectus_summary_url, timeout=90).content or b""
            if data[:4] != b"%PDF":
                return {"ok": False, "tries": tries, "error": "file prospektus bukan PDF"}
            path.write_bytes(data)
        text = pdf_text(data)
        if len(text.strip()) < 500:
            return {"ok": True, "scanned": True, "tries": tries}
        res = parse_prospectus_text(text)
        res.update({"ok": True, "scanned": False, "tries": tries})
        return res
    except Exception as exc:
        return {"ok": False, "tries": tries, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def valuation(rec: IpoRecord) -> Dict[str, Any]:
    """PER/PBV pada harga IPO (atas dasar saham SETELAH IPO). Memakai batas atas book building bila harga belum final."""
    p = rec.prospectus or {}
    price = rec.price
    out: Dict[str, Any] = {"per_stated": p.get("per_stated"), "pbv_stated": p.get("pbv_stated"),
                           "peer_per": p.get("peer_per"), "peer_pbv": p.get("peer_pbv"), "ni": p.get("ni"),
                           "ni_year": p.get("ni_year"), "ni_interim": p.get("ni_interim"), "equity": p.get("equity")}
    if not (price and rec.shares and rec.float_pct):
        return out
    total = rec.shares / (rec.float_pct / 100)
    mcap = price * total
    out["mcap_bn"] = round(mcap / 1e9, 0)
    ni, eq = p.get("ni"), p.get("equity")
    if ni:
        out["per"] = round(mcap / ni, 1) if ni > 0 else None
        out["loss"] = ni <= 0
    ni_i, mo = p.get("ni_interim"), p.get("ni_interim_months")
    if ni_i and mo and ni_i > 0:
        out["per_interim"] = round(mcap / (ni_i * 12 / mo), 1)              # laba interim disetahunkan
        out["interim_months"] = mo
    if eq:
        out["pbv"] = round(mcap / (eq + rec.shares * price), 2)
    return out


def use_summary(rec: IpoRecord) -> Dict[str, float]:
    agg: Dict[str, float] = {}
    for it in (rec.prospectus or {}).get("use_of_funds", []) or []:
        agg[it["class"]] = round(agg.get(it["class"], 0.0) + float(it.get("pct") or 0), 1)
    return agg


def probe() -> Path:
    """Diagnosa: simpan halaman daftar & 3 detail mentah ke PROBE_DIR."""
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    sess = _session()
    html = _get(sess, LIST_URL.format(page=1))
    (PROBE_DIR / "list_1.html").write_text(html, encoding="utf-8")
    for c in parse_list(html)[:3]:
        (PROBE_DIR / f"detail_{c['id']}.html").write_text(_get(sess, c["url"]), encoding="utf-8")
    print(f"Tersimpan di: {PROBE_DIR}")
    return PROBE_DIR


# =============================================================================
# KINERJA SESUDAH LISTING (Yahoo)
# =============================================================================

def ara_band(ref: float) -> float:
    return 0.35 if ref <= 200 else (0.25 if ref <= 5000 else 0.20)


def _is_ara(ref: float, high: float, close: float) -> bool:
    return ref > 0 and close >= ref * (1 + ara_band(ref) - 0.02) and close >= high * 0.999


def listing_perf(code: str, listing: str, offer: float, history: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Kinerja dari harga IPO. history = OHLC + 'Stock Splits' (opsional, untuk uji). Tidak raise."""
    try:
        if history is None:
            import yfinance as yf
            start = pd.Timestamp(listing) - pd.Timedelta(days=3)
            history = yf.Ticker(f"{code}.JK").history(start=start.strftime("%Y-%m-%d"), auto_adjust=False,
                                                      actions=True)
        df = history.copy()
        if df is None or df.empty:
            return {"ok": False, "why": "harga tidak tersedia"}
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df = df[df.index >= pd.Timestamp(listing) - pd.Timedelta(days=1)]
        df = df[df["Close"] > 0]
        if df.empty or (df.index[0] - pd.Timestamp(listing)).days > 7:
            return {"ok": False, "why": "bar pertama jauh dari tanggal pencatatan"}
        splits = df.get("Stock Splits")
        factor = float(np.prod(splits[splits > 0])) if splits is not None and (splits > 0).any() else 1.0
        ref = offer / factor                                    # harga IPO dalam skala harga Yahoo
        c, h = df["Close"].to_numpy(float), df["High"].to_numpy(float)
        streak, prev = 0, ref
        for i in range(len(c)):
            if _is_ara(prev, h[i], c[i]):
                streak += 1
                prev = c[i]
            else:
                break
        n = len(c)

        def ret(k: int) -> Optional[float]:
            return round((c[k] / ref - 1) * 100, 1) if n > k else None

        lo20 = float(np.min(df["Low"].to_numpy(float)[:20])) if n else np.nan
        return {"ok": True, "day1": ret(0), "ara_day1": bool(streak >= 1), "ara_streak": streak,
                "d5": ret(4), "d20": ret(19), "dd20": round((lo20 / ref - 1) * 100, 1) if n else None,
                "bars": int(n), "split_factor": factor, "complete": n >= 20}
    except Exception as exc:
        return {"ok": False, "why": f"{type(exc).__name__}: {str(exc)[:80]}"}


def build_history(db: Dict[int, IpoRecord], progress: Optional[Callable[[int, int, str], None]] = None,
                  max_workers: int = 4) -> pd.DataFrame:
    """Lengkapi kinerja sesudah listing untuk IPO selesai (yang sudah ≥20 bar disimpan permanen)."""
    today = date.today().isoformat()
    todo = [r for r in db.values() if r.status in DONE and r.listing_date and r.listing_date <= today
            and r.final_price and r.code and not (r.perf.get("ok") and r.perf.get("complete"))]

    def _one(r: IpoRecord):
        return r.id, listing_perf(r.code, r.listing_date, float(r.final_price))

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-ipo") as pool:
        for i, (rid, perf) in enumerate(pool.map(_one, todo), 1):
            db[rid].perf = perf
            if progress:
                progress(i, len(todo), db[rid].code)
    if todo:
        save_db(db)
    return history_frame(db)


def _size_bucket(x: Optional[float]) -> str:
    if x is None:
        return "?"
    return "< Rp100 M" if x < 100 else ("Rp100–500 M" if x < 500 else "≥ Rp500 M")


def _float_bucket(x: Optional[float]) -> str:
    if x is None:
        return "?"
    return "< 20%" if x < 20 else ("20–30%" if x < 30 else "≥ 30%")


def _price_bucket(p: Optional[float]) -> str:
    if p is None:
        return "?"
    return "≤ Rp200 (ARA 35%)" if p <= 200 else ("Rp200–5.000 (ARA 25%)" if p <= 5000 else "> Rp5.000 (ARA 20%)")


def history_frame(db: Dict[int, IpoRecord]) -> pd.DataFrame:
    rows = []
    for r in db.values():
        p = r.perf
        if r.status not in DONE or not p.get("ok"):
            continue
        rows.append({"id": r.id, "code": r.code, "name": r.name, "listing": r.listing_date, "price": r.final_price,
                     "sector": r.sector, "lead_uw": r.lead_uw, "n_uw": len(r.underwriters), "size_bn": r.size_bn,
                     "size_bucket": _size_bucket(r.size_bn), "float_pct": r.float_pct,
                     "float_bucket": _float_bucket(r.float_pct), "price_bucket": _price_bucket(r.final_price),
                     "warrant": bool(r.warrant_ratio), "top_of_range": bool(r.bb_high and r.final_price
                                                                             and r.final_price >= r.bb_high),
                     "day1": p.get("day1"), "ara_day1": p.get("ara_day1"), "ara_streak": p.get("ara_streak"),
                     "d5": p.get("d5"), "d20": p.get("d20"), "dd20": p.get("dd20"),
                     "d1_to_d20": _after_day1(p.get("day1"), p.get("d20"))})
    df = pd.DataFrame(rows)
    return df.sort_values("listing", ascending=False).reset_index(drop=True) if not df.empty else df


def _after_day1(day1: Any, d20: Any) -> Optional[float]:
    """Return hari ke-20 bagi yang BELI di harga penutupan hari 1 (tidak dapat jatah IPO)."""
    try:
        return round(((1 + float(d20) / 100) / (1 + float(day1) / 100) - 1) * 100, 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def summarize(df: pd.DataFrame) -> Dict[str, Any]:
    if df is None or df.empty:
        return {"n": 0}
    d20 = pd.to_numeric(df["d20"], errors="coerce").dropna()
    a20 = pd.to_numeric(df.get("d1_to_d20"), errors="coerce").dropna() if "d1_to_d20" in df else pd.Series(dtype=float)
    return {"n": int(len(df)), "ara_day1_pct": round(float(df["ara_day1"].mean()) * 100, 0),
            "ara2_pct": round(float((df["ara_streak"] >= 2).mean()) * 100, 0),
            "avg_streak": round(float(df["ara_streak"].mean()), 1),
            "day1_med": round(float(pd.to_numeric(df["day1"], errors="coerce").median()), 1),
            "d20_med": round(float(d20.median()), 1) if len(d20) else None,
            "d20_pos_pct": round(float((d20 > 0).mean()) * 100, 0) if len(d20) else None,
            "d20_n": int(len(d20)),
            "a20_med": round(float(a20.median()), 1) if len(a20) else None,
            "a20_pos_pct": round(float((a20 > 0).mean()) * 100, 0) if len(a20) else None}


def group_stats(df: pd.DataFrame, by: str, min_n: int = 3) -> pd.DataFrame:
    if df is None or df.empty or by not in df:
        return pd.DataFrame()
    rows = []
    for k, g in df.groupby(by):
        s = summarize(g)
        if s["n"] >= min_n:
            rows.append({"group": k, **s})
    out = pd.DataFrame(rows)
    return out.sort_values("n", ascending=False).reset_index(drop=True) if not out.empty else out


SIMILAR_DIMS: Tuple[Tuple[str, str], ...] = (
    ("lead_uw", "Underwriter utama sama"),
    ("size_bucket", "Ukuran dana serupa"),
    ("price_bucket", "Kelompok harga sama"),
    ("float_bucket", "% saham publik serupa"),
    ("warrant", "Waran / tanpa waran sama"),
    ("sector", "Sektor sama"),
)


def similar_stats(rec: IpoRecord, hist: pd.DataFrame) -> List[Dict[str, Any]]:
    """Statistik riwayat untuk IPO yang mirip dengan rec di tiap dimensi."""
    if hist is None or hist.empty:
        return []
    key = {"lead_uw": rec.lead_uw, "size_bucket": _size_bucket(rec.size_bn), "price_bucket": _price_bucket(rec.price),
           "float_bucket": _float_bucket(rec.float_pct), "warrant": bool(rec.warrant_ratio), "sector": rec.sector}
    out = [{"dim": "Semua IPO", "value": "—", **summarize(hist)}]
    for dim, label in SIMILAR_DIMS:
        sub = hist[hist[dim] == key[dim]]
        sub = sub[sub["id"] != rec.id]
        val = key[dim]
        val = ("ada waran" if val else "tanpa waran") if dim == "warrant" else val
        out.append({"dim": label, "value": val, **summarize(sub)})
    return out


def checklist(rec: IpoRecord, hist: pd.DataFrame) -> List[Dict[str, str]]:
    """Butir pemeriksaan otomatis. flag: good / warn / bad / info. Bukan rekomendasi."""
    items: List[Dict[str, str]] = []
    base = summarize(hist) if hist is not None and not hist.empty else {"n": 0}

    def add(label: str, value: str, note: str, flag: str = "info") -> None:
        items.append({"label": label, "value": value, "note": note, "flag": flag})

    size = rec.size_bn
    if size is not None:
        add("Ukuran dana IPO", f"Rp{size:,.0f} miliar",
            "Dana kecil = saham publik sedikit → harga mudah bergerak liar (bisa ARA, bisa juga ARB beruntun)."
            if size < 100 else "Dana besar = lebih likuid, gerak awal biasanya lebih tenang.",
            "warn" if size < 100 else "info")
    if rec.float_pct is not None:
        add("Saham publik (free float)", f"{rec.float_pct:g}%",
            "Di bawah 20% → barang beredar sedikit, rawan digoreng." if rec.float_pct < 20 else
            "Porsi publik wajar.", "warn" if rec.float_pct < 20 else "info")
    if rec.bb_high and rec.final_price:
        pos = "batas atas" if rec.final_price >= rec.bb_high else (
            "batas bawah" if rec.final_price <= (rec.bb_low or 0) else "tengah rentang")
        add("Harga final vs rentang book building", f"Rp{rec.final_price:,.0f} ({pos})",
            "Final di batas atas = permintaan saat book building kuat." if pos == "batas atas" else
            "Final di bawah batas atas = permintaan tidak terlalu kuat.", "good" if pos == "batas atas" else "warn")
    if rec.warrant_ratio:
        add("Waran", f"{rec.warrant_ratio} (exercise Rp{rec.warrant_price or 0:,.0f})",
            "Waran = 'pemanis' agar IPO laku; bisa menambah tekanan jual saat waran dikonversi.", "info")
    if rec.lead_uw and hist is not None and not hist.empty:
        g = hist[(hist["lead_uw"] == rec.lead_uw) & (hist["id"] != rec.id)]
        s = summarize(g)
        if s["n"] >= 3:
            flag = "good" if (s.get("d20_med") or 0) > 0 and s["ara_day1_pct"] >= base.get("ara_day1_pct", 0) else (
                "bad" if (s.get("d20_med") or 0) < -10 else "warn")
            add("Rekam jejak underwriter utama", rec.lead_uw,
                f"{s['n']} IPO sebelumnya: ARA hari 1 {s['ara_day1_pct']:.0f}% (semua IPO {base.get('ara_day1_pct', 0):.0f}%), "
                f"median hari ke-20 {s.get('d20_med') if s.get('d20_med') is not None else '—'}% dari harga IPO.", flag)
        else:
            add("Rekam jejak underwriter utama", rec.lead_uw or "—",
                f"Baru {s['n']} IPO tercatat — belum cukup untuk dinilai.", "info")
    if len(rec.underwriters) > 1:
        add("Jumlah underwriter", str(len(rec.underwriters)), "Konsorsium beberapa sekuritas.", "info")
    pros = rec.prospectus or {}
    if not pros.get("ok"):
        add("Penggunaan dana & valuasi", "lihat prospektus ringkas",
            "Prospektus belum terbaca otomatis" + (f" ({pros['error']})" if pros.get("error") else "")
            + ". Cek: dana untuk ekspansi atau bayar utang; laba bersih; PER/PBV vs emiten sejenis.", "info")
        return items
    if pros.get("scanned"):
        add("Penggunaan dana & valuasi", "baca manual",
            "Prospektus ringkas berupa gambar (scan) — tidak bisa dibaca otomatis.", "info")
        return items
    use = use_summary(rec)
    if use:
        txt = " · ".join(f"{k} {v:.0f}%" for k, v in sorted(use.items(), key=lambda x: -x[1]))
        debt, capex = use.get("Bayar utang", 0), use.get("Ekspansi / belanja modal", 0)
        flag, note = "info", "Campuran."
        if debt >= 50:
            flag, note = "warn", "Sebagian besar dana untuk membayar utang — perusahaan tidak bertambah besar dari IPO ini."
        elif capex >= 50:
            flag, note = "good", "Sebagian besar dana untuk ekspansi/belanja modal (menambah kapasitas usaha)."
        elif use.get("Modal kerja", 0) >= 60:
            flag, note = "info", "Sebagian besar untuk modal kerja (operasional sehari-hari)."
        add("Penggunaan dana", txt, note + " Angka dari teks prospektus, periksa ulang.", flag)
    else:
        add("Penggunaan dana", "tidak terbaca", "Format prospektus tidak dikenali — baca bagian Rencana Penggunaan Dana.",
            "info")
    v = valuation(rec)
    if v.get("loss"):
        add("Laba bersih", "rugi", f"Tahun penuh terakhir ({v.get('ni_year') or '?'}) masih rugi — valuasi berbasis harapan.",
            "bad")
    elif v.get("ni"):
        inter = (f" · interim terbaru Rp{v['ni_interim'] / 1e9:,.1f} M"
                 + (f" ({v['interim_months']} bulan)" if v.get("interim_months") else "") if v.get("ni_interim") else "")
        add("Laba bersih", f"Rp{v['ni'] / 1e9:,.1f} miliar ({v.get('ni_year') or 'terakhir'})",
            "Laba setahun penuh terakhir dari ikhtisar keuangan" + inter + ".", "info")
    per, pbv = v.get("per") or v.get("per_stated"), v.get("pbv") or v.get("pbv_stated")
    if per or pbv:
        val = " · ".join(x for x in (f"PER {per:.1f}x" if per else "", f"PBV {pbv:.2f}x" if pbv else "") if x)
        peer = v.get("peer_per")
        note = ("Dihitung dari kapitalisasi pada harga IPO (jumlah saham SETELAH IPO) ÷ laba setahun penuh terakhir, "
                "dan ÷ (ekuitas + dana IPO)." if v.get("per") or v.get("pbv") else "Angka dari prospektus.")
        if v.get("per_interim"):
            note += f" Dengan laba interim {v['interim_months']} bulan disetahunkan: PER ≈ {v['per_interim']:.1f}x."
        if v.get("per") and v.get("per_stated"):
            note += f" Prospektus menyebut PER {v['per_stated']:g}x (basis saham sebelum IPO)."
        best_per = min(x for x in (per, v.get("per_interim")) if x) if per else None
        flag = "info"
        if best_per and peer:
            note += f" Emiten sejenis di prospektus: PER rata-rata {peer:g}x."
            flag = "good" if best_per <= peer else ("warn" if best_per <= peer * 1.5 else "bad")
        elif best_per:
            flag = "warn" if best_per > 25 else "info"
            if best_per > 25:
                note += " PER di atas 25x tergolong mahal untuk kebanyakan sektor."
        add("Valuasi pada harga IPO", val, note, flag)
    return items


def size_guide(rec: IpoRecord, hist: pd.DataFrame) -> Tuple[str, str]:
    """Panduan ukuran partisipasi dari aturan sederhana atas statistik riwayat. BELUM teruji."""
    if hist is None or hist.empty:
        return "Belum ada data", "Statistik riwayat belum dihitung."
    g = hist[(hist["lead_uw"] == rec.lead_uw) & (hist["id"] != rec.id)]
    s = summarize(g) if len(g) >= 3 else summarize(hist)
    src = "underwriter utama" if len(g) >= 3 else "semua IPO"
    d20, ara = s.get("d20_med"), s.get("ara_day1_pct", 0)
    if d20 is not None and d20 < -10:
        return "Lewati / sangat kecil", f"Riwayat {src}: median hari ke-20 {d20:+.0f}% dari harga IPO."
    if d20 is not None and d20 > 0 and ara >= 50:
        return "Ikut, tetap kecil", (f"Riwayat {src}: ARA hari 1 {ara:.0f}%, median hari ke-20 {d20:+.0f}%. "
                                     "Penjatahan IPO ramai biasanya kecil; jangan pakai dana besar.")
    return "Ikut sedikit", (f"Riwayat {src}: ARA hari 1 {ara:.0f}%, median hari ke-20 "
                            f"{d20:+.0f}%." if d20 is not None else f"Riwayat {src} belum lengkap.")


def active(db: Dict[int, IpoRecord]) -> List[IpoRecord]:
    today = date.today().isoformat()
    out = [r for r in db.values() if r.status in ACTIVE or (r.status in DONE and r.listing_date and r.listing_date >= today)]
    return sorted(out, key=lambda r: (r.bb_start or r.offer_start or "9999"), reverse=True)


__all__ = ["IpoRecord", "crawl", "load_db", "build_history", "history_frame", "summarize", "group_stats",
           "similar_stats", "checklist", "size_guide", "active", "parse_list", "parse_detail", "listing_perf",
           "STATUS_ID", "db_age_hours"]


def probe_pdf(n_closed: int = 4) -> Path:
    """Diagnosa: unduh prospektus RINGKAS (PDF) IPO berjalan + beberapa IPO selesai terbaru ke ipo/pdf_probe/."""
    out = IPO_DIR / "pdf_probe"
    out.mkdir(parents=True, exist_ok=True)
    db = load_db()
    if not db:
        print("Belum ada data IPO — jalankan dulu: python ipo_engine.py")
        return out
    closed = sorted([r for r in db.values() if r.status in DONE and r.listing_date], key=lambda r: r.listing_date,
                    reverse=True)[:n_closed]
    sess = _session()
    for r in active(db) + closed:
        if not r.prospectus_summary_url:
            continue
        try:
            with _lock:
                time.sleep(PAUSE)
                resp = sess.get(r.prospectus_summary_url, timeout=60)
            data = resp.content or b""
            ok = data[:4] == b"%PDF"
            (out / f"{r.code or r.id}_ringkas{'.pdf' if ok else '.bin'}").write_bytes(data)
            print(f"{resp.status_code}  {r.code:8s} {len(data) / 1024:8.0f} KB  {'PDF' if ok else resp.headers.get('content-type', '?')}")
        except Exception as exc:
            print(f"ERR {r.code}: {type(exc).__name__}: {str(exc)[:100]}")
    print(f"Tersimpan di: {out}")
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].upper() == "PROBE":
        probe()
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1].upper() == "PDF":
        probe_pdf()
        sys.exit(0)
    t0 = time.time()
    db, notes = crawl(progress=lambda i, n, t: print(f"\r  {t:40s} {i}/{n}", end=""))
    print(f"\n{len(db)} IPO tersimpan ({time.time() - t0:.0f} dtk).")
    hist = build_history(db, progress=lambda i, n, t: print(f"\r  harga {t:8s} {i}/{n}", end=""))
    print(f"\nRiwayat lengkap: {len(hist)} IPO · {summarize(hist)}")
    for r in active(db):
        print(f"  {r.code:8s} {r.status_id:20s} {r.price} · Rp{r.size_bn} M · {r.lead_uw} · {size_guide(r, hist)[0]}")
    for n in notes:
        print("•", n)
    pd.set_option("display.width", 200)
    print(group_stats(hist, "lead_uw").head(15).to_string(index=False))
