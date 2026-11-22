"""
cb_engine.py
============

QuantPulse — Panel Bank Sentral: suku bunga kebijakan, rapat berikutnya, konsensus, dan
probabilitas pasar (khusus The Fed).

Sumber (gratis, tiap bank dibungkus fallback → cache lokal; tidak pernah raise ke UI):
    Fed   FRED DFEDTARL/DFEDTARU (target range) + DFF (EFFR)
    ECB   FRED ECBDFR (deposit facility rate)
    BoE   Bank of England IADB (IUDBEDR)
    BoC   Bank of Canada Valet (V39079)
    RBA   RBA tabel F1.1 (FIRMMCRTD)
    SNB   data.snb.ch (snbgwdzid, LZ)
    BoJ / RBNZ  nilai "previous" event suku bunga di kalender ForexFactory (+ cache)
    BI    halaman BI-Rate bi.go.id (+ cache + input manual di UI)

Konsensus ekonom: kalender ForexFactory (forecast vs previous) untuk event suku bunga minggu ini/depan.

Probabilitas Fed: dari harga 30-Day Fed Funds futures (CBOT ZQ, via yfinance), metode mirip CME FedWatch:
    rata-rata implied bulan M = 100 − harga; rate setelah rapat dihitung dari rata-rata bulan itu dan
    rate sebelum rapat; selisih terhadap target saat ini → peluang tiap kisaran target (kelipatan 25 bp).
    BI tidak punya pasar futures → TIDAK ada probabilitas; hanya faktor pendorong.

Jadwal FOMC dari daftar internal (FOMC_DECISION_DATES) + kalender ForexFactory bila ada. Verifikasi di
federalreserve.gov bila ragu.

Kontrak publik:
    snap = get_central_bank_snapshot(ff_records=None)    # CBSnapshot
    save_manual_bi(rate, next_meeting)                   # override BI dari UI
    diagnose()                                           # cek sumber dari terminal
"""

from __future__ import annotations

import calendar
import csv
import io
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger("quantpulse.cb")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
CACHE_FILE = CACHE_DIR / "cb_rates.json"
TIMEOUT = 20
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0.0.0 Safari/537.36")

# Tanggal KEPUTUSAN FOMC (hari kedua rapat). Sumber: jadwal resmi The Fed — verifikasi bila ragu.
FOMC_DECISION_DATES: Tuple[str, ...] = (
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
)
FED_MONTH_CODES = "FGHJKMNQUVXZ"
STEP = 0.25


@dataclass(frozen=True)
class Bank:
    key: str
    name: str
    currency: str
    flag: str
    ff_patterns: Tuple[str, ...]
    rate_label: str


BANKS: Tuple[Bank, ...] = (
    Bank("FED", "The Fed", "USD", "🇺🇸", (r"federal funds rate",), "Fed Funds target"),
    Bank("ECB", "ECB", "EUR", "🇪🇺", (r"main refinancing rate", r"deposit facility rate", r"deposit rate"),
         "Deposit facility"),
    Bank("BOE", "Bank of England", "GBP", "🇬🇧", (r"official bank rate", r"bank rate"), "Bank Rate"),
    Bank("BOJ", "Bank of Japan", "JPY", "🇯🇵", (r"boj policy rate", r"policy rate"), "Policy rate"),
    Bank("BOC", "Bank of Canada", "CAD", "🇨🇦", (r"overnight rate",), "Overnight target"),
    Bank("RBA", "RBA", "AUD", "🇦🇺", (r"cash rate",), "Cash rate"),
    Bank("RBNZ", "RBNZ", "NZD", "🇳🇿", (r"official cash rate",), "OCR"),
    Bank("SNB", "SNB", "CHF", "🇨🇭", (r"snb policy rate", r"policy rate"), "Policy rate"),
    Bank("BI", "Bank Indonesia", "IDR", "🇮🇩", (), "BI-Rate"),
)
BANK_BY_KEY = {b.key: b for b in BANKS}


# =============================================================================
# MODEL DATA
# =============================================================================

@dataclass
class RateInfo:
    bank: Bank
    rate: Optional[float] = None               # nilai utama (Fed: batas atas)
    rate_text: str = "—"
    as_of: Optional[str] = None
    source: str = ""
    status: str = "UNAVAILABLE"                # LIVE / CACHED / MANUAL / UNAVAILABLE
    last_change: Optional[Tuple[str, float]] = None    # (tanggal, perubahan bp)
    next_meeting: Optional[str] = None         # ISO
    next_meeting_src: str = ""
    consensus: Optional[Dict[str, Any]] = None  # {previous, forecast, change_bp, label}
    note: str = ""


@dataclass
class FedMeetingProb:
    date: str
    probs: Dict[str, float]          # label kisaran target -> peluang
    p_cut: float
    p_hold: float
    p_hike: float
    implied_mid: float


@dataclass
class CBSnapshot:
    rates: List[RateInfo]
    fed_probs: List[FedMeetingProb]
    fed_note: str
    bi_drivers: List[Dict[str, str]]
    errors: Dict[str, str] = field(default_factory=dict)
    created: str = ""


# =============================================================================
# HTTP + CACHE
# =============================================================================

def _get(url: str, accept: str = "*/*") -> str:
    """requests biasa; bila ditolak (403/429) atau timeout → ulangi dengan curl_cffi (impersonasi Chrome)."""
    import requests
    first_err: Optional[Exception] = None
    try:
        r = requests.get(url, headers={"User-Agent": UA, "Accept": accept}, timeout=TIMEOUT)
        if r.status_code not in (403, 429):
            r.raise_for_status()
            return r.text
        first_err = requests.HTTPError(f"{r.status_code} untuk {url[:70]}")
    except requests.RequestException as exc:
        first_err = exc
    try:
        from curl_cffi import requests as creq
        r = creq.get(url, headers={"Accept": accept}, impersonate="chrome", timeout=TIMEOUT)
        if r.status_code == 200:
            return r.text
        raise ValueError(f"HTTP {r.status_code}")
    except Exception as exc2:
        raise ConnectionError(f"{type(first_err).__name__}: {str(first_err)[:80]} | curl_cffi: {str(exc2)[:60]}")


def _read_cache() -> Dict[str, Any]:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_cache(data: Dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(CACHE_FILE)
    except Exception as exc:
        logger.warning("Cache bank sentral gagal ditulis: %s", exc)


def save_manual_bi(rate: Optional[float], next_meeting: Optional[str]) -> None:
    """Override BI dari UI (dipakai bila halaman BI tidak bisa dibaca)."""
    c = _read_cache()
    c.setdefault("BI", {})["manual"] = {"rate": rate, "next": next_meeting,
                                        "saved": datetime.now().isoformat(timespec="minutes")}
    _write_cache(c)


# =============================================================================
# SUMBER PER BANK  → list[(tanggal ISO, rate)] terurut naik
# =============================================================================

Series = List[Tuple[str, float]]


def _fred(series_id: str) -> Series:
    txt = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", "text/csv")
    out: Series = []
    for row in list(csv.reader(io.StringIO(txt)))[1:]:
        if len(row) >= 2 and row[1] not in (".", ""):
            try:
                out.append((row[0][:10], float(row[1])))
            except ValueError:
                pass
    if not out:
        raise ValueError(f"FRED {series_id} kosong")
    return out


def _nyfed() -> Tuple[Series, Series, float]:
    """NY Fed Markets API: EFFR harian + target range (targetRateFrom/To). Return (lower, upper, effr_terakhir)."""
    start = (date.today() - timedelta(days=3 * 365)).isoformat()
    data = json.loads(_get("https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
                           f"?startDate={start}&endDate={date.today().isoformat()}", "application/json"))
    rows = sorted((r for r in data.get("refRates", []) if r.get("effectiveDate")), key=lambda r: r["effectiveDate"])
    lo = [(r["effectiveDate"], float(r["targetRateFrom"])) for r in rows if r.get("targetRateFrom") is not None]
    up = [(r["effectiveDate"], float(r["targetRateTo"])) for r in rows if r.get("targetRateTo") is not None]
    eff = [float(r["percentRate"]) for r in rows if r.get("percentRate") is not None]
    if not lo or not up or not eff:
        raise ValueError("NY Fed: data EFFR/target kosong")
    return lo, up, eff[-1]


def _fed_rates() -> Tuple[Series, Series, Optional[float], str]:
    """Target range Fed: NY Fed dulu, FRED sebagai cadangan."""
    try:
        lo, up, effr = _nyfed()
        return lo, up, effr, "NY Fed"
    except Exception as exc:
        logger.info("NY Fed gagal: %s", exc)
    lo, up = _fred("DFEDTARL"), _fred("DFEDTARU")
    try:
        effr = _fred("DFF")[-1][1]
    except Exception:
        effr = None
    return lo, up, effr, "FRED"


def _ecb() -> Series:
    """ECB Data Portal: deposit facility rate (FM.B.U2.EUR.4F.KR.DFR.LEV); cadangan FRED ECBDFR."""
    try:
        txt = _get("https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV"
                   "?format=csvdata&startPeriod=2020-01-01", "text/csv")
        rows = list(csv.DictReader(io.StringIO(txt)))
        out = [(r["TIME_PERIOD"][:10], float(r["OBS_VALUE"])) for r in rows
               if r.get("TIME_PERIOD") and r.get("OBS_VALUE") not in (None, "", "NaN")]
        if out:
            return sorted(out)
        raise ValueError("ECB portal kosong")
    except Exception as exc:
        logger.info("ECB portal gagal: %s", exc)
        return _fred("ECBDFR")


def _boe() -> Series:
    url = ("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes"
           "&Datefrom=01/Jan/2018&Dateto=now&SeriesCodes=IUDBEDR&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N")
    out: Series = []
    for row in csv.reader(io.StringIO(_get(url, "text/csv"))):
        if len(row) >= 2:
            try:
                d = datetime.strptime(row[0].strip(), "%d %b %Y").date().isoformat()
                out.append((d, float(row[1])))
            except ValueError:
                continue
    if not out:
        raise ValueError("BoE IADB kosong")
    return sorted(out)


def _boc() -> Series:
    data = json.loads(_get("https://www.bankofcanada.ca/valet/observations/V39079/json?start_date=2018-01-01",
                           "application/json"))
    out = [(o["d"], float(o["V39079"]["v"])) for o in data.get("observations", []) if o.get("V39079", {}).get("v")]
    if not out:
        raise ValueError("BoC Valet kosong")
    return out


def _rba_csv(txt: str) -> Series:
    """RBA F1.1 CSV. Kolom dicari lewat Series ID berawalan FIRMMCRT, atau judul 'Cash Rate Target'."""
    rows = list(csv.reader(io.StringIO(txt.lstrip("\ufeff"))))
    col = None
    for row in rows:                                   # 1) Series ID (FIRMMCRTD / varian baru)
        hit = next((i for i, v in enumerate(row) if i > 0 and v.strip().upper().startswith("FIRMMCRT")), None)
        if hit is not None:
            col = hit
            break
    if col is None:                                    # 2) judul kolom
        for row in rows:
            hit = next((i for i, v in enumerate(row) if i > 0 and "cash rate target" in v.lower()
                        and "change" not in v.lower()), None)
            if hit is not None:
                col = hit
                break
    if col is None:
        raise ValueError("RBA F1.1: kolom cash rate tidak ditemukan (awal respons: "
                         + re.sub(r"\s+", " ", txt[:80]) + ")")
    out: Series = []
    for row in rows:
        if len(row) > col and row[col].strip():
            for fmt in ("%d-%b-%Y", "%d/%m/%Y", "%Y-%m-%d", "%d %b %Y"):
                try:
                    out.append((datetime.strptime(row[0].strip(), fmt).date().isoformat(), float(row[col])))
                    break
                except ValueError:
                    continue
    if not out:
        raise ValueError("RBA F1.1 kosong")
    return sorted(out)


def _rba_html(html: str) -> Series:
    """Cadangan: tabel halaman Cash Rate RBA (tanggal efektif · perubahan · cash rate target %)."""
    out: Series = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        cells = [re.sub(r"<[^>]+>|&nbsp;", " ", c).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S | re.I)]
        if len(cells) < 3:
            continue
        try:
            d = datetime.strptime(re.sub(r"\s+", " ", cells[0]), "%d %b %Y").date().isoformat()
            rate = float(re.sub(r"[^0-9.\-]", "", cells[-1].split("to")[-1]) or "x")
        except ValueError:
            continue
        out.append((d, rate))
    if not out:
        raise ValueError("RBA halaman cash rate kosong")
    return sorted(out)


def _rba() -> Series:
    try:
        return _rba_csv(_get("https://www.rba.gov.au/statistics/tables/csv/f1.1-data.csv", "text/csv"))
    except Exception as exc:
        logger.info("RBA F1.1 gagal (%s) → halaman cash rate", exc)
        try:
            return _rba_html(_get("https://www.rba.gov.au/statistics/cash-rate/", "text/html"))
        except Exception as exc2:
            raise ValueError(f"{str(exc)[:150]} | halaman: {str(exc2)[:60]}")


def _snb() -> Series:
    out: Series = []
    for line in _get("https://data.snb.ch/api/cube/snbgwdzid/data/csv/en", "text/csv").splitlines():
        parts = [p.strip().strip('"') for p in line.split(";")]
        if len(parts) >= 3 and parts[1] == "LZ" and parts[2]:
            try:
                out.append((parts[0][:10], float(parts[2])))
            except ValueError:
                pass
    if not out:
        raise ValueError("SNB data kosong")
    return sorted(out)


_ID_MONTHS = {"januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6, "juli": 7,
              "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12}


def parse_bi_html(html: str) -> Series:
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)
    out: Series = []
    pat = re.compile(r"(\d{1,2})\s+(" + "|".join(_ID_MONTHS) + r")\s+(\d{4})\s+(\d{1,2}[.,]\d{1,2})\s*%", re.I)
    for d, m, y, v in pat.findall(text):
        try:
            out.append((date(int(y), _ID_MONTHS[m.lower()], int(d)).isoformat(), float(v.replace(",", "."))))
        except ValueError:
            continue
    if not out:
        raise ValueError("halaman BI-Rate tidak berisi tabel yang dikenali")
    return sorted(set(out))


def _bi() -> Series:
    return parse_bi_html(_get("https://www.bi.go.id/id/statistik/indikator/bi-rate.aspx", "text/html"))


FETCHERS: Dict[str, Callable[[], Series]] = {
    "ECB": _ecb,
    "BOE": _boe,
    "BOC": _boc,
    "RBA": _rba,
    "SNB": _snb,
    "BI": _bi,
}
SOURCE_LABEL = {"FED": "NY Fed", "ECB": "ECB", "BOE": "Bank of England", "BOC": "Bank of Canada",
                "RBA": "RBA", "SNB": "SNB", "BI": "bi.go.id", "BOJ": "ForexFactory", "RBNZ": "ForexFactory"}


def _last_change(series: Series) -> Optional[Tuple[str, float]]:
    for i in range(len(series) - 1, 0, -1):
        if abs(series[i][1] - series[i - 1][1]) > 1e-9:
            return series[i][0], round((series[i][1] - series[i - 1][1]) * 100)
    return None


def _compress(series: Series) -> Series:
    """Simpan hanya titik perubahan + nilai terakhir (cache kecil)."""
    out: Series = []
    for d, v in series:
        if not out or abs(out[-1][1] - v) > 1e-9:
            out.append((d, v))
    if series and (not out or out[-1][0] != series[-1][0]):
        out.append(series[-1])
    return out


# =============================================================================
# FOREXFACTORY: konsensus & rapat berikutnya
# =============================================================================

def _ff_events(records: Sequence[Dict[str, Any]], bank: Bank) -> List[Dict[str, Any]]:
    if not bank.ff_patterns:
        return []
    from forex_news_engine import parse_value
    out = []
    pats = [re.compile(p, re.I) for p in bank.ff_patterns]
    for r in records or []:
        if str(r.get("country", "")).upper() != bank.currency:
            continue
        title = str(r.get("title", ""))
        if bank.key == "RBA" and "official" in title.lower():
            continue
        if not any(p.search(title) for p in pats):
            continue
        try:
            when = datetime.fromisoformat(str(r.get("date")).replace("Z", "+00:00"))
        except Exception:
            continue
        prev, _ = parse_value(r.get("previous"))
        fc, _ = parse_value(r.get("forecast"))
        out.append({"title": title, "when": when, "previous": prev, "forecast": fc})
    return sorted(out, key=lambda e: e["when"])


def _consensus(ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if ev.get("forecast") is None or ev.get("previous") is None:
        return None
    bp = round((ev["forecast"] - ev["previous"]) * 100)
    label = "Turun" if bp < 0 else ("Naik" if bp > 0 else "Tahan")
    return {"previous": ev["previous"], "forecast": ev["forecast"], "change_bp": bp,
            "label": f"{label} {abs(bp)} bp" if bp else "Tahan", "title": ev["title"]}


# =============================================================================
# FED: probabilitas dari Fed Funds futures
# =============================================================================

def _zq_ticker(y: int, m: int) -> str:
    return f"ZQ{FED_MONTH_CODES[m - 1]}{y % 100:02d}.CBT"


def _zq_price(y: int, m: int) -> Optional[float]:
    try:
        import yfinance as yf
        h = yf.Ticker(_zq_ticker(y, m)).history(period="10d", interval="1d")
        if h is not None and not h.empty:
            p = float(h["Close"].dropna().iloc[-1])
            return p if 80 < p < 101 else None
    except Exception as exc:
        logger.info("ZQ %s-%s gagal: %s", y, m, exc)
    return None


def _month_add(y: int, m: int, k: int) -> Tuple[int, int]:
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def fed_probabilities(lower: float, upper: float, effr: float, meetings: Sequence[date],
                      prices: Dict[Tuple[int, int], float], today: Optional[date] = None
                      ) -> List[FedMeetingProb]:
    """
    Metode mirip CME FedWatch. prices: {(tahun, bulan): harga ZQ}. Rate efektif setelah keputusan
    berlaku hari berikutnya. Bulan dengan sisa < 7 hari setelah rapat memakai futures bulan berikutnya.
    """
    today = today or date.today()
    mid_now = (lower + upper) / 2
    spread = effr - mid_now                       # EFFR biasanya sedikit di bawah titik tengah
    out: List[FedMeetingProb] = []
    meetings = sorted(d for d in meetings if d >= today)
    if not meetings:
        return out
    y, m = today.year, today.month
    r_level = effr
    meet_by_month = {(d.year, d.month): d for d in meetings}
    past_this_month = any(date.fromisoformat(x).year == y and date.fromisoformat(x).month == m
                          and date.fromisoformat(x) < today for x in FOMC_DECISION_DATES)
    last = (meetings[-1].year, meetings[-1].month)
    while (y, m) <= last:
        avg = None if (y, m) not in prices else 100.0 - prices[(y, m)]
        d = meet_by_month.get((y, m))
        if d is None:
            # rata-rata bulan berjalan yang sudah melewati rapat mencampur rate lama & baru → pakai EFFR
            if avg is not None and not ((y, m) == (today.year, today.month) and past_this_month):
                r_level = avg
        else:
            n = calendar.monthrange(y, m)[1]
            before = d.day                         # hari dengan rate lama (keputusan berlaku d+1)
            after = n - before
            ny, nm = _month_add(y, m, 1)
            r_end = None
            if after < 7 and (ny, nm) in prices and (ny, nm) not in meet_by_month:
                r_end = 100.0 - prices[(ny, nm)]
            elif avg is not None and after > 0:
                r_end = (n * avg - before * r_level) / after
            if r_end is None:
                break
            mid_after = r_end - spread
            k = (mid_after - mid_now) / STEP
            lo = math.floor(k)
            p_hi = k - lo
            probs: Dict[str, float] = {}
            for steps, p in ((lo, 1 - p_hi), (lo + 1, p_hi)):
                if p > 0.005:
                    label = f"{lower + steps * STEP:.2f}–{upper + steps * STEP:.2f}"
                    probs[label] = probs.get(label, 0.0) + p
            p_cut = sum(p for s, p in ((lo, 1 - p_hi), (lo + 1, p_hi)) if s < 0)
            p_hike = sum(p for s, p in ((lo, 1 - p_hi), (lo + 1, p_hi)) if s > 0)
            out.append(FedMeetingProb(d.isoformat(), probs, round(p_cut, 3), round(1 - p_cut - p_hike, 3),
                                      round(p_hike, 3), round(mid_after, 3)))
            r_level = r_end
        y, m = _month_add(y, m, 1)
    return out


# =============================================================================
# SNAPSHOT
# =============================================================================

def _fill_from_series(info: RateInfo, series: Series, source: str, status: str) -> None:
    info.rate = series[-1][1]
    info.rate_text = f"{series[-1][1]:.2f}%"
    info.as_of = series[-1][0]
    info.source = source
    info.status = status
    info.last_change = _last_change(series)


def _rate_with_cache(key: str, info: RateInfo, cache: Dict[str, Any], errors: Dict[str, str],
                     fetcher: Optional[Callable[[], Series]]) -> None:
    if fetcher is not None:
        try:
            s = fetcher()
            _fill_from_series(info, s, SOURCE_LABEL.get(key, ""), "LIVE")
            cache.setdefault(key, {})["series"] = _compress(s)[-40:]
            return
        except Exception as exc:
            errors[key] = f"{type(exc).__name__}: {str(exc)[:120]}"
    s = (cache.get(key) or {}).get("series")
    if s:
        _fill_from_series(info, [tuple(x) for x in s], SOURCE_LABEL.get(key, "") + " (cache)", "CACHED")


def get_central_bank_snapshot(ff_records: Optional[Sequence[Dict[str, Any]]] = None,
                              price_fn: Optional[Callable[[int, int], Optional[float]]] = None,
                              today: Optional[date] = None) -> CBSnapshot:
    """Ambil semua data bank sentral. Tidak raise; sumber yang gagal → cache / '—'."""
    today = today or datetime.now(timezone.utc).date()
    price_fn = price_fn or _zq_price
    errors: Dict[str, str] = {}
    cache = _read_cache()
    if ff_records is None:
        try:
            from forex_news_engine import load_calendar_records
            ff_records = load_calendar_records()[0]
        except Exception as exc:
            errors["FF"] = f"{type(exc).__name__}: {exc}"
            ff_records = []
    now = datetime.now(timezone.utc)
    rates: List[RateInfo] = []
    fed_range = None

    for bank in BANKS:
        info = RateInfo(bank)
        if bank.key == "FED":
            try:
                lo_s, up_s, effr_live, fsrc = _fed_rates()
                info.rate, info.as_of = up_s[-1][1], up_s[-1][0]
                info.rate_text = f"{lo_s[-1][1]:.2f}–{up_s[-1][1]:.2f}%"
                info.source, info.status = fsrc, "LIVE"
                info.last_change = _last_change(up_s)
                fed_range = (lo_s[-1][1], up_s[-1][1])
                cache["FED"] = {"lower": lo_s[-1][1], "upper": up_s[-1][1], "as_of": up_s[-1][0],
                                "last_change": info.last_change, "effr": effr_live}
            except Exception as exc:
                errors["FED"] = f"{type(exc).__name__}: {str(exc)[:120]}"
                c = cache.get("FED")
                if c:
                    fed_range = (c["lower"], c["upper"])
                    info.rate, info.as_of = c["upper"], c.get("as_of")
                    info.rate_text = f"{c['lower']:.2f}–{c['upper']:.2f}%"
                    info.source, info.status = "NY Fed (cache)", "CACHED"
                    info.last_change = tuple(c["last_change"]) if c.get("last_change") else None
        else:
            _rate_with_cache(bank.key, info, cache, errors, FETCHERS.get(bank.key))

        evs = _ff_events(ff_records, bank)
        upcoming = [e for e in evs if e["when"] >= now - timedelta(hours=6)]
        if upcoming:
            info.next_meeting = upcoming[0]["when"].isoformat()
            info.next_meeting_src = "ForexFactory"
            info.consensus = _consensus(upcoming[0])
        # BoJ / RBNZ: suku bunga dari "previous" di kalender, disimpan agar tetap tampil setelahnya
        if info.rate is None and evs and evs[-1].get("previous") is not None:
            v = evs[-1]["previous"]
            info.rate, info.rate_text = v, f"{v:.2f}%"
            info.as_of, info.source, info.status = evs[-1]["when"].date().isoformat(), "ForexFactory", "LIVE"
            cache.setdefault(bank.key, {})["series"] = [(info.as_of, v)]
        if bank.key == "FED" and not info.next_meeting:
            nxt = next((d for d in FOMC_DECISION_DATES if d >= today.isoformat()), None)
            if nxt:
                info.next_meeting, info.next_meeting_src = nxt, "jadwal FOMC"
        if bank.key == "BI":
            man = (cache.get("BI") or {}).get("manual") or {}
            if man.get("rate") is not None and (info.status != "LIVE"):
                info.rate, info.rate_text = float(man["rate"]), f"{float(man['rate']):.2f}%"
                info.source, info.status, info.as_of = "input manual", "MANUAL", man.get("saved", "")[:10]
            if man.get("next"):
                info.next_meeting, info.next_meeting_src = man["next"], "input manual"
            info.note = "Tidak ada pasar futures BI-Rate → tidak ada probabilitas pasar."
        rates.append(info)

    # ---- Probabilitas Fed ----
    fed_probs: List[FedMeetingProb] = []
    fed_note = ""
    if fed_range:
        effr = (cache.get("FED") or {}).get("effr")
        if effr is None:
            effr = (fed_range[0] + fed_range[1]) / 2 - 0.05
        meetings = sorted({date.fromisoformat(d) for d in FOMC_DECISION_DATES}
                          | {date.fromisoformat(r.next_meeting[:10]) for r in rates
                             if r.bank.key == "FED" and r.next_meeting})
        meetings = [d for d in meetings if today <= d <= today + timedelta(days=120)]
        prices: Dict[Tuple[int, int], float] = {}
        for k in range(0, 6):
            y, m = _month_add(today.year, today.month, k)
            p = price_fn(y, m)
            if p is not None:
                prices[(y, m)] = p
        if prices and meetings:
            fed_probs = fed_probabilities(fed_range[0], fed_range[1], effr, meetings, prices, today)
        fed_note = (f"Dari harga Fed Funds futures ({len(prices)} kontrak), metode mirip CME FedWatch."
                    if fed_probs else "Harga Fed Funds futures tidak tersedia — probabilitas tidak bisa dihitung.")
    else:
        fed_note = "Target Fed Funds tidak tersedia."

    _write_cache(cache)
    snap = CBSnapshot(rates, fed_probs, fed_note, bi_drivers(rates, fed_probs), errors,
                      datetime.now().isoformat(timespec="minutes"))
    return snap


# =============================================================================
# BI: faktor pendorong (bukan probabilitas)
# =============================================================================

def bi_drivers(rates: List[RateInfo], fed_probs: List[FedMeetingProb]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    bi = next((r for r in rates if r.bank.key == "BI"), None)
    fed = next((r for r in rates if r.bank.key == "FED"), None)
    if bi and bi.rate is not None and fed and fed.rate is not None:
        spread = bi.rate - fed.rate
        out.append({"faktor": "Selisih BI-Rate − Fed (batas atas)", "nilai": f"{spread:+.2f} pp",
                    "arah": ("ruang turun lebih lebar" if spread > 1.5 else
                             "ruang turun sempit (Rupiah rentan)" if spread < 0.75 else "netral")})
    if fed_probs:
        p = fed_probs[0]
        lean = "Fed condong turun" if p.p_cut > 0.5 else ("Fed condong naik" if p.p_hike > 0.5 else "Fed condong tahan")
        out.append({"faktor": f"Ekspektasi Fed rapat {p.date}", "nilai": f"turun {p.p_cut:.0%} · tahan {p.p_hold:.0%}",
                    "arah": f"{lean} → " + ("memberi ruang BI turun" if p.p_cut > 0.5 else "BI cenderung menahan")})
    try:
        import yfinance as yf
        h = yf.Ticker("IDR=X").history(period="3mo", interval="1d")["Close"].dropna()
        if len(h) > 22:
            chg = (h.iloc[-1] / h.iloc[-22] - 1) * 100
            out.append({"faktor": "USD/IDR 1 bulan", "nilai": f"{h.iloc[-1]:,.0f} ({chg:+.1f}%)",
                        "arah": ("Rupiah melemah → BI cenderung menahan/naik" if chg > 1.5 else
                                 "Rupiah menguat → ruang BI turun" if chg < -1.0 else "Rupiah relatif stabil")})
    except Exception:
        pass
    out.append({"faktor": "Sasaran inflasi BI", "nilai": "2,5 ± 1%",
                "arah": "bandingkan dengan inflasi IHK terbaru (BPS) — di bawah sasaran = ruang turun"})
    return out


# =============================================================================
# DIAGNOSA
# =============================================================================

def diagnose() -> Dict[str, str]:
    res: Dict[str, str] = {}
    for key, fn in [("FED (NY Fed→FRED)", lambda: _fed_rates()[1])] + [(k, v) for k, v in FETCHERS.items()]:
        try:
            s = fn()
            res[key] = f"OK {s[-1][1]:.2f}% per {s[-1][0]}"
        except Exception as exc:
            res[key] = f"GAGAL {type(exc).__name__}: {str(exc)[:90]}"
    t = date.today()
    for k in range(3):
        y, m = _month_add(t.year, t.month, k)
        p = _zq_price(y, m)
        res[f"Fed futures {_zq_ticker(y, m)}"] = f"OK {p:.3f}" if p else "GAGAL / tidak ada data"
    return res


__all__ = ["BANKS", "RateInfo", "FedMeetingProb", "CBSnapshot", "get_central_bank_snapshot", "fed_probabilities",
           "save_manual_bi", "parse_bi_html", "diagnose", "FOMC_DECISION_DATES"]


if __name__ == "__main__":
    for k, v in diagnose().items():
        print(f"{k:28s} {v}")
    snap = get_central_bank_snapshot()
    print()
    for r in snap.rates:
        cons = r.consensus["label"] if r.consensus else "—"
        print(f"{r.bank.flag} {r.bank.name:16s} {r.rate_text:14s} {r.status:8s} rapat {str(r.next_meeting)[:10]:10s} "
              f"konsensus {cons}")
    print(snap.fed_note)
    for p in snap.fed_probs:
        print(f"  FOMC {p.date}: turun {p.p_cut:.0%} · tahan {p.p_hold:.0%} · naik {p.p_hike:.0%}  {p.probs}")
