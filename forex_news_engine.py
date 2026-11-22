"""
forex_news_engine.py
====================

QuantPulse — Forex News Radar Engine.

Tanggung jawab modul:
    1. Mengambil High-Impact Economic Calendar (FOMC, NFP, CPI, PPI, Rate Decision, dst.)
       dari feed publik ForexFactory/FairEconomy (minggu ini + minggu depan), dengan
       cache memori + cache disk sebagai fallback ketika feed tidak dapat diakses.
    2. Mengklasifikasikan setiap event (kategori, polaritas, ukuran "surprise" tipikal)
       dan menghitung bias dampaknya terhadap mata uang:
           - ACTUAL_VS_FORECAST   : bila angka aktual tersedia (surprise nyata)
           - FORECAST_VS_PREVIOUS : konsensus sebelum rilis (ekspektasi pasar)
           - EVENT_RISK           : event tanpa angka (statement, press conference, speech)
    3. Agregasi per mata uang -> Currency Outlook (STRONG / WEAK / NEUTRAL + probabilitas).
    4. Penentu arah pair otomatis:
           net = skor(BASE) − skor(QUOTE)
           USD Strong -> USD/XXX = BUY,  XXX/USD = SELL
           USD Weak   -> USD/XXX = SELL, XXX/USD = BUY
    5. Risk Management Warning: no-trade zone sekitar rilis, event bank sentral,
       cluster event, kualitas data, dan aturan manajemen risiko dasar.

Kontrak publik:
    radar = build_news_radar()                 # -> NewsRadar (tidak pernah raise)
    sig   = pair_news_signal("EURUSD=X", radar) # -> PairSignal | None

Catatan metodologi: feed publik tidak selalu menyertakan angka aktual. Tanpa angka aktual,
prediksi berbasis konsensus (forecast vs previous) yang sebagian besar sudah di-price-in
pasar, sehingga bobotnya didiskon (CONSENSUS_DISCOUNT).
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from macro_sentiment_fetcher import FetchError, _http_get_json, normalize_ticker, ttl_cache

logger = logging.getLogger("quantpulse.news")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())


# =============================================================================
# KONFIGURASI
# =============================================================================

FEED_URLS: Dict[str, str] = {
    "this_week": "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "next_week": "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
}
FEED_TTL_SECONDS = 1800  # feed publik dibatasi rate-nya; jangan polling terlalu sering

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
CACHE_FILE = CACHE_DIR / "ff_calendar.json"

MAJOR_CURRENCIES: Tuple[str, ...] = ("USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD")

DEFAULT_PAIRS: Tuple[str, ...] = (
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD",
    "EURJPY", "GBPJPY", "EURGBP", "XAUUSD",
)

DISPLAY_TIMEZONES: Dict[str, timezone] = {
    "WIB (UTC+7)": timezone(timedelta(hours=7)),
    "WITA (UTC+8)": timezone(timedelta(hours=8)),
    "WIT (UTC+9)": timezone(timedelta(hours=9)),
    "UTC": timezone.utc,
    "New York (UTC-4)": timezone(timedelta(hours=-4)),
}

CONSENSUS_DISCOUNT = 0.6      # bias konsensus (belum rilis) didiskon karena sudah di-price-in
PAST_NO_ACTUAL_WEIGHT = 0.5   # event lewat tanpa angka aktual
STRONG_THRESHOLD = 0.15       # |skor| mata uang untuk label STRONG / WEAK
PAIR_THRESHOLD = 0.15         # |net| pair untuk BUY / SELL
NO_TRADE_MINUTES = 30         # no-trade zone ± menit sekitar rilis
SURPRISE_SCALE = 1.5          # bias = tanh(z / SURPRISE_SCALE)

# Key events: ditandai ⭐, memicu warning < 24 jam, dan lolos filter "Key events saja"
KEY_EVENT_TAGS = frozenset({"FOMC", "RATE", "CB_EVENT", "NFP", "CPI", "PPI"})
# Tag yang selalu disertakan walau feed melabelinya Medium (ForexFactory sering memberi PPI label Medium)
ALWAYS_INCLUDE_TAGS = frozenset({"PPI"})


# =============================================================================
# MODEL DATA
# =============================================================================

class FeedStatus(str, Enum):
    LIVE = "LIVE"
    CACHED = "CACHED"            # feed gagal, memakai salinan terakhir di disk
    UNAVAILABLE = "UNAVAILABLE"  # tidak ada data sama sekali


class EventCategory(str, Enum):
    CENTRAL_BANK = "CENTRAL BANK"
    INFLATION = "INFLATION"
    EMPLOYMENT = "EMPLOYMENT"
    GROWTH = "GROWTH"
    OTHER = "OTHER"


class ImpactBasis(str, Enum):
    ACTUAL_VS_FORECAST = "ACTUAL vs FORECAST"
    FORECAST_VS_PREVIOUS = "FORECAST vs PREVIOUS"
    EVENT_RISK = "EVENT RISK"


class EventStatus(str, Enum):
    UPCOMING = "UPCOMING"
    RELEASED = "RELEASED"
    PAST = "PAST"


@dataclass
class EconomicEvent:
    event_id: str
    title: str
    currency: str
    time_utc: datetime
    impact: str
    forecast_raw: str = ""
    previous_raw: str = ""
    actual_raw: str = ""
    category: EventCategory = EventCategory.OTHER
    key_tag: str = ""             # FOMC / RATE / CB_EVENT / NFP / CPI / JOBS / GDP / PMI / ...
    polarity: int = 1             # +1: angka lebih tinggi = bullish mata uang
    importance: float = 0.4

    @property
    def is_key_event(self) -> bool:
        return self.key_tag in KEY_EVENT_TAGS


@dataclass
class EventImpact:
    event: EconomicEvent
    status: EventStatus
    basis: ImpactBasis
    forecast: Optional[float]
    previous: Optional[float]
    actual: Optional[float]
    delta: Optional[float]
    z_score: float
    bias: float                    # [-1, +1] terhadap mata uang event
    strong_probability: float      # 0..100: peluang mata uang menguat akibat event
    label: str                     # BULLISH / BEARISH / NEUTRAL / EVENT RISK
    weight: float
    hours_to_event: float
    explanation: str


@dataclass
class CurrencyOutlook:
    currency: str
    score: float                   # [-1, +1]
    strong_probability: float      # 0..100
    label: str                     # STRONG / WEAK / NEUTRAL / NO DATA
    confidence: float              # 0..1
    n_events: int
    n_event_risk: int
    drivers: List[str]
    next_event_title: Optional[str] = None
    next_event_time: Optional[datetime] = None


@dataclass
class PairSignal:
    pair: str
    base: str
    quote: str
    direction: str                 # BUY / SELL / NEUTRAL
    net_score: float
    probability: float             # 0..100 keyakinan arah
    driver: str                    # mata uang penggerak utama
    rationale: str
    confidence: float
    next_event_title: Optional[str]
    next_event_time: Optional[datetime]
    risk_level: str                # CRITICAL / HIGH / NORMAL

    @property
    def display(self) -> str:
        return f"{self.base}/{self.quote}"


@dataclass
class RiskWarning:
    level: str                     # CRITICAL / HIGH / INFO
    title: str
    message: str
    currencies: List[str] = field(default_factory=list)
    event_time: Optional[datetime] = None


@dataclass
class NewsRadar:
    status: FeedStatus
    source: str
    fetched_at: datetime
    generated_at: datetime
    events: List[EventImpact]
    outlooks: Dict[str, CurrencyOutlook]
    pairs: List[PairSignal]
    warnings: List[RiskWarning]
    errors: List[str] = field(default_factory=list)
    total_records: int = 0

    @property
    def ok(self) -> bool:
        return self.status != FeedStatus.UNAVAILABLE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# KLASIFIKASI EVENT
# =============================================================================

@dataclass(frozen=True)
class _Rule:
    pattern: str
    category: EventCategory
    key_tag: str
    polarity: int
    step: float                    # surprise tipikal (unit % / poin)
    abs_step: float                # surprise tipikal untuk angka absolut (K/M)
    importance: float
    numeric: bool = True


# Urutan penting: aturan pertama yang cocok dipakai.
_RULES: Tuple[_Rule, ...] = (
    _Rule(r"fomc (statement|press conference|meeting minutes|economic projections)|fomc", EventCategory.CENTRAL_BANK,
          "FOMC", 1, 0.25, 0.0, 1.0, numeric=False),
    _Rule(r"federal funds rate", EventCategory.CENTRAL_BANK, "FOMC", 1, 0.25, 0.0, 1.0),
    _Rule(r"cash rate|official bank rate|main refinancing rate|deposit facility rate|policy rate|"
          r"overnight rate|interest rate decision|bank rate|rate decision|libor rate|ocr\b|official cash rate",
          EventCategory.CENTRAL_BANK, "RATE", 1, 0.25, 0.0, 1.0),
    _Rule(r"rate statement|monetary policy (statement|summary|report)|press conference|policy meeting minutes|"
          r"mpc .*vote|boj outlook|outlook report|meeting minutes|speaks|testifies|testimony",
          EventCategory.CENTRAL_BANK, "CB_EVENT", 1, 0.25, 0.0, 0.8, numeric=False),
    _Rule(r"non-farm employment change|nonfarm payrolls|non-farm payrolls", EventCategory.EMPLOYMENT,
          "NFP", 1, 0.1, 60_000, 0.95),
    _Rule(r"unemployment rate|claimant count|unemployment claims|jobless claims", EventCategory.EMPLOYMENT,
          "JOBS", -1, 0.1, 15_000, 0.7),
    _Rule(r"employment change|average hourly earnings|average earnings|wage|adp|jolts|job openings",
          EventCategory.EMPLOYMENT, "JOBS", 1, 0.1, 25_000, 0.7),
    # PPI: leading indicator inflasi (pipeline ke CPI). m/m step 0.2pp, y/y 0.3pp (lihat _surprise_step)
    _Rule(r"\bppi\b|producer price|\bppi input|\bppi output|import price", EventCategory.INFLATION,
          "PPI", 1, 0.2, 0.0, 0.75),
    _Rule(r"\bcpi\b|consumer price|\bpce\b|hicp|inflation|trimmed mean|price index", EventCategory.INFLATION,
          "CPI", 1, 0.1, 0.0, 0.9),
    _Rule(r"\bgdp\b", EventCategory.GROWTH, "GDP", 1, 0.2, 0.0, 0.6),
    _Rule(r"retail sales", EventCategory.GROWTH, "RETAIL", 1, 0.3, 0.0, 0.55),
    _Rule(r"\bpmi\b|\bism\b", EventCategory.GROWTH, "PMI", 1, 1.0, 0.0, 0.5),
)
_COMPILED = tuple((re.compile(r.pattern, re.I), r) for r in _RULES)
_DEFAULT_RULE = _Rule("", EventCategory.OTHER, "OTHER", 1, 0.2, 0.0, 0.4)


def signal_strength(bias: float) -> str:
    """Label kekuatan sinyal dari |bias|. Sengaja BUKAN persen: News Lab (2008–2026) menunjukkan angka
    50+50×bias tidak terkalibrasi (tampil ±79% → kenyataan ±66% dalam 1 jam; tidak bertahan setelahnya)."""
    a = abs(bias)
    return "kuat" if a >= 0.6 else "sedang" if a >= 0.3 else "lemah"


def classify_event(title: str) -> _Rule:
    for rx, rule in _COMPILED:
        if rx.search(title or ""):
            return rule
    return _DEFAULT_RULE


_NUM_RE = re.compile(r"^\s*[<>~]?\s*(-?\d+(?:[.,]\d+)?)\s*([%KMBT]?)\s*$", re.I)
_MULT = {"": 1.0, "%": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def parse_value(raw: Any) -> Tuple[Optional[float], str]:
    """'89K' -> (89000, 'K'); '4.1%' -> (4.1, '%'); '' -> (None, '')."""
    if raw is None:
        return None, ""
    s = str(raw).strip().replace(",", "")  # feed memakai koma sebagai pemisah ribuan
    if not s:
        return None, ""
    m = _NUM_RE.match(s)
    if not m:
        return None, ""
    unit = m.group(2).upper()
    try:
        return float(m.group(1)) * _MULT.get(unit, 1.0), unit
    except ValueError:
        return None, ""


def _surprise_step(rule: _Rule, title: str, unit: str, reference: Optional[float]) -> float:
    """Ukuran surprise tipikal untuk normalisasi delta menjadi z-score."""
    t = title.lower()
    if unit in ("K", "M", "B", "T") or (unit == "" and reference is not None and abs(reference) >= 50):
        rel = 0.25 * abs(reference) if reference else 0.0
        return max(rule.abs_step, rel, 1e-9)
    step = rule.step
    if rule.category == EventCategory.INFLATION and ("y/y" in t or "yoy" in t):
        step = 0.3 if rule.key_tag == "PPI" else 0.2
    if rule.category == EventCategory.GROWTH and "y/y" in t:
        step = 0.3
    return max(step, 1e-9)


# =============================================================================
# FEED LOADER (memori + disk cache)
# =============================================================================

_disk_lock = threading.Lock()


@ttl_cache(FEED_TTL_SECONDS)
def _download_feed(url: str) -> List[Dict[str, Any]]:
    """Unduh satu feed JSON. Melempar FetchError (exception tidak di-cache)."""
    data = _http_get_json(url, "faireconomy", headers={"Accept": "application/json"})
    if not isinstance(data, list):
        raise FetchError("faireconomy: format feed tidak dikenali (bukan list)")
    return data


def _write_disk_cache(records: List[Dict[str, Any]]) -> None:
    try:
        with _disk_lock:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = CACHE_FILE.with_suffix(".tmp")
            payload = {"saved_at": datetime.now(timezone.utc).isoformat(), "records": records}
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(CACHE_FILE)
    except OSError as exc:
        logger.warning("Gagal menulis cache kalender: %s", exc)


def _read_disk_cache() -> Tuple[List[Dict[str, Any]], Optional[datetime]]:
    try:
        with _disk_lock:
            payload = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        saved = datetime.fromisoformat(payload.get("saved_at")) if payload.get("saved_at") else None
        return list(payload.get("records") or []), saved
    except (OSError, ValueError, TypeError) as exc:
        logger.info("Cache kalender tidak tersedia: %s", exc)
        return [], None


def load_calendar_records() -> Tuple[List[Dict[str, Any]], FeedStatus, str, datetime, List[str]]:
    """
    Ambil record kalender (minggu ini wajib, minggu depan opsional).
    Returns: (records, status, source, fetched_at_utc, errors)
    """
    errors: List[str] = []
    records: List[Dict[str, Any]] = []
    got_primary = False

    for key, url in FEED_URLS.items():
        try:
            rows = _download_feed(url)
            records.extend(rows)
            got_primary = got_primary or key == "this_week"
        except FetchError as exc:
            if key == "this_week":
                errors.append(str(exc))
            else:
                logger.info("Feed minggu depan belum tersedia: %s", exc)

    now = datetime.now(timezone.utc)
    if got_primary and records:
        _write_disk_cache(records)
        return records, FeedStatus.LIVE, "ForexFactory (faireconomy.media)", now, errors

    cached, saved_at = _read_disk_cache()
    if cached:
        errors.append("Feed live gagal — menampilkan salinan cache terakhir.")
        return cached, FeedStatus.CACHED, "ForexFactory (cache lokal)", saved_at or now, errors

    errors.append("Kalender ekonomi tidak dapat diambil dan belum ada cache lokal.")
    return [], FeedStatus.UNAVAILABLE, "—", now, errors


def parse_events(records: Sequence[Dict[str, Any]], impacts: Sequence[str] = ("High",),
                 currencies: Optional[Sequence[str]] = None) -> List[EconomicEvent]:
    """Normalisasi record feed menjadi EconomicEvent (dedup, filter impact & mata uang)."""
    wanted_impact = {i.lower() for i in impacts}
    wanted_ccy = {c.upper() for c in currencies} if currencies else None
    seen = set()
    out: List[EconomicEvent] = []
    for rec in records:
        try:
            impact = str(rec.get("impact", "")).strip()
            title_for_rule = str(rec.get("title", ""))
            always = (impact.lower() in ("medium", "high")
                      and classify_event(title_for_rule).key_tag in ALWAYS_INCLUDE_TAGS)
            if impact.lower() not in wanted_impact and not always:
                continue
            ccy = str(rec.get("country", "")).strip().upper()
            if wanted_ccy and ccy not in wanted_ccy:
                continue
            title = str(rec.get("title", "")).strip()
            raw_date = str(rec.get("date", "")).strip()
            if not title or not raw_date:
                continue
            ts = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            ts = ts.astimezone(timezone.utc)
            event_id = f"{ccy}|{title}|{ts.isoformat()}"
            if event_id in seen:
                continue
            seen.add(event_id)
            rule = classify_event(title)
            out.append(EconomicEvent(
                event_id=event_id, title=title, currency=ccy, time_utc=ts, impact=impact,
                forecast_raw=str(rec.get("forecast", "") or ""), previous_raw=str(rec.get("previous", "") or ""),
                actual_raw=str(rec.get("actual", "") or ""), category=rule.category, key_tag=rule.key_tag,
                polarity=rule.polarity, importance=rule.importance,
            ))
        except (ValueError, TypeError) as exc:
            logger.debug("Record kalender dilewati (%s): %s", exc, rec)
    out.sort(key=lambda e: e.time_utc)
    return out


# =============================================================================
# IMPACT SCORING
# =============================================================================

def score_event(event: EconomicEvent, now: datetime) -> EventImpact:
    """Hitung bias & probabilitas dampak satu event terhadap mata uangnya."""
    rule = classify_event(event.title)
    actual, unit_a = parse_value(event.actual_raw)
    forecast, unit_f = parse_value(event.forecast_raw)
    previous, unit_p = parse_value(event.previous_raw)
    unit = unit_a or unit_f or unit_p
    hours_to = (event.time_utc - now).total_seconds() / 3600.0

    if actual is not None:
        status = EventStatus.RELEASED
    elif hours_to < 0:
        status = EventStatus.PAST
    else:
        status = EventStatus.UPCOMING

    delta: Optional[float] = None
    if actual is not None and forecast is not None:
        basis, delta, factor = ImpactBasis.ACTUAL_VS_FORECAST, actual - forecast, 1.0
        reference = forecast
    elif rule.numeric and forecast is not None and previous is not None:
        basis, delta, factor = ImpactBasis.FORECAST_VS_PREVIOUS, forecast - previous, CONSENSUS_DISCOUNT
        reference = previous
    else:
        basis, factor, reference = ImpactBasis.EVENT_RISK, 0.0, None

    if delta is not None:
        delta = round(delta, 6)  # hilangkan noise floating point (mis. 0.5999999)
        z = delta / _surprise_step(rule, event.title, unit, reference)
        bias = event.polarity * math.tanh(z / SURPRISE_SCALE) * factor
    else:
        z, bias = 0.0, 0.0

    # Bobot waktu: event lewat tanpa angka aktual sudah di-price-in; event jauh sedikit didiskon
    if status == EventStatus.PAST:
        time_w = PAST_NO_ACTUAL_WEIGHT
    elif status == EventStatus.UPCOMING and hours_to > 72:
        time_w = 0.8
    else:
        time_w = 1.0
    weight = event.importance * time_w if basis != ImpactBasis.EVENT_RISK else 0.0

    if basis == ImpactBasis.EVENT_RISK:
        label = "EVENT RISK"
        explanation = "Event tanpa angka konsensus — risiko volatilitas tinggi, arah ditentukan saat rilis."
    else:
        label = "BULLISH" if bias > 0.05 else "BEARISH" if bias < -0.05 else "NEUTRAL"
        better = "lebih tinggi" if delta and delta > 0 else "lebih rendah" if delta and delta < 0 else "sama dengan"
        ref_name = "perkiraan" if basis == ImpactBasis.ACTUAL_VS_FORECAST else "angka sebelumnya"
        lead = "Angka aktual" if basis == ImpactBasis.ACTUAL_VS_FORECAST else "Perkiraan ekonom"
        direction_note = "" if event.polarity > 0 else " (untuk data ini angka lebih tinggi = buruk bagi mata uang)"
        size = "jauh" if abs(z) >= 1.5 else "cukup" if abs(z) >= 0.5 else "sedikit"
        verdict = {"BULLISH": f"{event.currency} cenderung menguat", "BEARISH": f"{event.currency} cenderung melemah",
                   "NEUTRAL": f"dampak ke {event.currency} kecil"}[label]
        explanation = (f"{lead} {size} {better} dari {ref_name}{direction_note} → {verdict}."
                       if better != "sama dengan" else f"{lead} sama dengan {ref_name} → {verdict}.")

    return EventImpact(
        event=event, status=status, basis=basis, forecast=forecast, previous=previous, actual=actual,
        delta=delta, z_score=round(z, 3), bias=round(bias, 4),
        strong_probability=round(50 + 50 * bias, 1), label=label, weight=round(weight, 4),
        hours_to_event=round(hours_to, 2), explanation=explanation,
    )


def aggregate_currency(currency: str, impacts: Sequence[EventImpact], now: datetime) -> CurrencyOutlook:
    own = [i for i in impacts if i.event.currency == currency]
    scored = [i for i in own if i.weight > 0]
    risk_only = [i for i in own if i.basis == ImpactBasis.EVENT_RISK]
    upcoming = [i for i in own if i.event.time_utc >= now]
    nxt = min(upcoming, key=lambda i: i.event.time_utc) if upcoming else None

    if not scored:
        return CurrencyOutlook(
            currency=currency, score=0.0, strong_probability=50.0,
            label="NO DATA" if not own else "NEUTRAL", confidence=0.0, n_events=len(own),
            n_event_risk=len(risk_only), drivers=[f"{i.event.title} (event risk)" for i in risk_only[:3]],
            next_event_title=nxt.event.title if nxt else None, next_event_time=nxt.event.time_utc if nxt else None,
        )

    total_w = sum(i.weight for i in scored)
    mean_bias = sum(i.weight * i.bias for i in scored) / total_w
    confidence = min(1.0, total_w / 1.5)
    score = max(-1.0, min(1.0, mean_bias * (0.5 + 0.5 * confidence)))
    label = "STRONG" if score >= STRONG_THRESHOLD else "WEAK" if score <= -STRONG_THRESHOLD else "NEUTRAL"
    top = sorted(scored, key=lambda i: abs(i.weight * i.bias), reverse=True)[:3]
    drivers = [f"{i.event.title}: {i.label} (sinyal {signal_strength(i.bias)})" for i in top]
    return CurrencyOutlook(
        currency=currency, score=round(score, 4), strong_probability=round(50 + 50 * score, 1), label=label,
        confidence=round(confidence, 3), n_events=len(own), n_event_risk=len(risk_only), drivers=drivers,
        next_event_title=nxt.event.title if nxt else None, next_event_time=nxt.event.time_utc if nxt else None,
    )


def _split_pair(pair: str) -> Tuple[str, str]:
    info = normalize_ticker(pair)
    if info.base and info.quote:
        return info.base.upper(), info.quote.upper()
    p = pair.upper().replace("/", "").replace("=X", "")
    return p[:3], p[3:6]


def resolve_pair_direction(pair: str, outlooks: Dict[str, CurrencyOutlook]) -> PairSignal:
    """
    net = skor(BASE) − skor(QUOTE).
        USD Strong: USD/XXX -> BUY, XXX/USD -> SELL
        USD Weak  : USD/XXX -> SELL, XXX/USD -> BUY
    Mata uang tanpa event (mis. XAU) dianggap netral (skor 0).
    """
    base, quote = _split_pair(pair)
    ob, oq = outlooks.get(base), outlooks.get(quote)
    sb = ob.score if ob else 0.0
    sq = oq.score if oq else 0.0
    net = max(-1.0, min(1.0, sb - sq))

    direction = "BUY" if net >= PAIR_THRESHOLD else "SELL" if net <= -PAIR_THRESHOLD else "NEUTRAL"
    driver_ccy, driver_o = (base, ob) if abs(sb) >= abs(sq) else (quote, oq)
    driver_label = driver_o.label if driver_o else "NEUTRAL"
    driver_strength = signal_strength(driver_o.score) if driver_o else "lemah"

    if direction == "NEUTRAL":
        if ob and oq and ob.label == oq.label and ob.label in ("STRONG", "WEAK"):
            rationale = f"{base} dan {quote} sama-sama {ob.label} — dorongan saling meniadakan."
        else:
            rationale = "Tidak ada ketidakseimbangan fundamental yang cukup kuat dari kalender."
    else:
        side_text = "base" if driver_ccy == base else "quote"
        rationale = (f"Berita {driver_ccy} condong {driver_label} (sinyal {driver_strength}), {driver_ccy} = mata "
                     f"uang {side_text} → {base}/{quote} condong {'naik' if direction == 'BUY' else 'turun'}.")

    candidates = [o for o in (ob, oq) if o and o.next_event_time]
    nxt = min(candidates, key=lambda o: o.next_event_time) if candidates else None
    conf_vals = [o.confidence for o in (ob, oq) if o]
    return PairSignal(
        pair=f"{base}{quote}", base=base, quote=quote, direction=direction, net_score=round(net, 4),
        probability=round(50 + 50 * abs(net), 1), driver=driver_ccy, rationale=rationale,
        confidence=round(max(conf_vals) if conf_vals else 0.0, 3),
        next_event_title=nxt.next_event_title if nxt else None,
        next_event_time=nxt.next_event_time if nxt else None,
        risk_level="NORMAL",
    )


# =============================================================================
# RISK MANAGEMENT WARNINGS
# =============================================================================

def _fmt_hours(h: float) -> str:
    if h < 1:
        return f"{max(h * 60, 0):.0f} menit"
    if h < 48:
        return f"{h:.1f} jam"
    return f"{h / 24:.1f} hari"


def build_risk_warnings(impacts: Sequence[EventImpact], status: FeedStatus,
                        now: datetime) -> List[RiskWarning]:
    warnings: List[RiskWarning] = []
    upcoming = [i for i in impacts if 0 <= i.hours_to_event]

    # 1) No-trade zone / event dekat — event dengan mata uang & jam rilis sama digabung
    groups: Dict[Tuple[str, datetime], List[EventImpact]] = {}
    for i in upcoming:
        if i.hours_to_event <= 2 or (i.hours_to_event <= 24 and i.event.is_key_event):
            groups.setdefault((i.event.currency, i.event.time_utc), []).append(i)
    for (ccy, ts), items in sorted(groups.items(), key=lambda kv: kv[0][1]):
        titles = ", ".join(i.event.title for i in items)
        hours = items[0].hours_to_event
        if hours <= 2:
            warnings.append(RiskWarning(
                "CRITICAL", f"NO-TRADE ZONE: {ccy} {titles}",
                f"Rilis dalam {_fmt_hours(hours)}. Hindari entry baru ±{NO_TRADE_MINUTES} menit "
                f"sekitar rilis; spread dapat melebar berkali lipat dan slippage tinggi.",
                [ccy], ts))
        else:
            key_titles = ", ".join(i.event.title for i in items if i.event.is_key_event)
            warnings.append(RiskWarning(
                "HIGH", f"Key event < 24 jam: {ccy} {key_titles}",
                f"Rilis dalam {_fmt_hours(hours)}. Pertimbangkan menutup sebagian posisi "
                f"{ccy} atau memasang stop-loss sebelum rilis.",
                [ccy], ts))

    # 2) Bank sentral dalam jendela kalender
    cb = [i for i in upcoming if i.event.category == EventCategory.CENTRAL_BANK]
    if cb:
        ccys = sorted({i.event.currency for i in cb})
        warnings.append(RiskWarning(
            "HIGH", f"Keputusan/komunikasi bank sentral: {', '.join(ccys)}",
            "Rate decision & FOMC dapat memicu pergerakan multi-hari. Kurangi ukuran posisi ±50%, "
            "perlebar stop ≥1.5× ATR, atau tunggu reaksi pasar 15–30 menit sebelum entry.",
            ccys, min(i.event.time_utc for i in cb)))

    # 3) Cluster: ≥3 high-impact event mata uang yang sama di hari yang sama
    buckets: Dict[Tuple[str, str], List[EventImpact]] = {}
    for i in upcoming:
        buckets.setdefault((i.event.currency, i.event.time_utc.date().isoformat()), []).append(i)
    for (ccy, day), items in buckets.items():
        if len(items) >= 3:
            warnings.append(RiskWarning(
                "HIGH", f"Cluster {len(items)} event high-impact {ccy} ({day})",
                "Beberapa rilis berdekatan dapat menghasilkan whipsaw dua arah. Tunggu seluruh rilis "
                "selesai sebelum mengambil posisi berbasis berita.",
                [ccy], items[0].event.time_utc))

    # 4) Kualitas data
    if status == FeedStatus.CACHED:
        warnings.append(RiskWarning(
            "HIGH", "Data kalender dari cache",
            "Feed live tidak dapat diakses; jadwal & konsensus mungkin tidak terbaru. Verifikasi manual."))
    elif status == FeedStatus.UNAVAILABLE:
        warnings.append(RiskWarning(
            "CRITICAL", "Kalender ekonomi tidak tersedia",
            "Tidak ada data event. Jangan mengasumsikan tidak ada risiko berita — cek kalender manual."))

    if impacts and not any(i.basis == ImpactBasis.ACTUAL_VS_FORECAST for i in impacts):
        warnings.append(RiskWarning(
            "INFO", "Prediksi berbasis konsensus",
            "Feed tidak menyertakan angka aktual, sehingga arah dihitung dari forecast vs previous yang "
            "sebagian besar sudah di-price-in. Sinyal berubah saat angka aktual menyimpang dari forecast."))

    # 5) Aturan dasar
    warnings.append(RiskWarning(
        "INFO", "Aturan manajemen risiko",
        "Risiko maksimal 1–2% ekuitas per trade, stop-loss wajib, hindari menambah posisi saat rugi, "
        "dan kurangi leverage pada minggu dengan banyak event high-impact."))

    order = {"CRITICAL": 0, "HIGH": 1, "INFO": 2}
    warnings.sort(key=lambda w: (order.get(w.level, 3), w.event_time or datetime.max.replace(tzinfo=timezone.utc)))
    return warnings


# =============================================================================
# ORKESTRATOR
# =============================================================================

def build_news_radar(now: Optional[datetime] = None,
                     currencies: Sequence[str] = MAJOR_CURRENCIES,
                     pairs: Sequence[str] = DEFAULT_PAIRS,
                     include_medium: bool = False,
                     records: Optional[Sequence[Dict[str, Any]]] = None) -> NewsRadar:
    """
    Bangun Forex News Radar lengkap. Tidak pernah melempar exception.
    `records` opsional untuk testing/backtest (melewati feed live).
    """
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    try:
        if records is None:
            raw, status, source, fetched_at, errors = load_calendar_records()
            try:
                from actuals_feed import SOURCE_NAME, merge_actuals
                raw, n_filled, note = merge_actuals(raw, now)
                if n_filled:
                    source += f" · angka aktual: {SOURCE_NAME}"
                if note:
                    errors.append(note)
            except Exception as exc:  # noqa: BLE001 — pelengkap, kalender tetap jalan
                logger.info("Pelengkap angka aktual dilewati: %s", exc)
        else:
            raw, status, source, fetched_at, errors = list(records), FeedStatus.LIVE, "custom records", now, []

        impacts_filter = ("High", "Medium") if include_medium else ("High",)
        events = parse_events(raw, impacts_filter, currencies)
        impacts = [score_event(e, now) for e in events]
        outlooks = {c: aggregate_currency(c, impacts, now) for c in currencies}
        pair_signals = [resolve_pair_direction(p, outlooks) for p in pairs]

        warnings = build_risk_warnings(impacts, status, now)
        # Risk level pair berbasis kedekatan event: ≤2 jam CRITICAL, key event / bank sentral ≤24 jam HIGH
        for ps in pair_signals:
            near = [i for i in impacts if i.event.currency in (ps.base, ps.quote) and 0 <= i.hours_to_event]
            if any(i.hours_to_event <= 2 for i in near):
                ps.risk_level = "CRITICAL"
            elif any(i.hours_to_event <= 24 and (i.event.is_key_event or
                                                 i.event.category == EventCategory.CENTRAL_BANK) for i in near):
                ps.risk_level = "HIGH"

        return NewsRadar(status=status, source=source, fetched_at=fetched_at, generated_at=now,
                         events=impacts, outlooks=outlooks, pairs=pair_signals, warnings=warnings,
                         errors=errors, total_records=len(raw))
    except Exception as exc:  # safety net: UI tidak boleh crash
        logger.exception("Gagal membangun News Radar")
        return NewsRadar(status=FeedStatus.UNAVAILABLE, source="—", fetched_at=now, generated_at=now,
                         events=[], outlooks={}, pairs=[],
                         warnings=[RiskWarning("CRITICAL", "News Radar error", str(exc))],
                         errors=[f"{type(exc).__name__}: {exc}"])


def pair_news_signal(ticker: str, radar: NewsRadar) -> Optional[PairSignal]:
    """Sinyal berita untuk satu ticker Forex (dipakai Deep-Dive). None jika tidak berlaku."""
    if not radar or not radar.outlooks:
        return None
    base, quote = _split_pair(ticker)
    if not base or not quote:
        return None
    for ps in radar.pairs:
        if ps.base == base and ps.quote == quote:
            return ps
    return resolve_pair_direction(f"{base}{quote}", radar.outlooks)


__all__ = [
    "FeedStatus", "EventCategory", "ImpactBasis", "EventStatus",
    "EconomicEvent", "EventImpact", "CurrencyOutlook", "PairSignal", "RiskWarning", "NewsRadar",
    "MAJOR_CURRENCIES", "DEFAULT_PAIRS", "DISPLAY_TIMEZONES", "KEY_EVENT_TAGS", "ALWAYS_INCLUDE_TAGS",
    "classify_event", "parse_value", "load_calendar_records", "parse_events", "score_event",
    "aggregate_currency", "signal_strength", "resolve_pair_direction", "build_risk_warnings", "build_news_radar",
    "pair_news_signal",
]


# =============================================================================
# SELF-TEST:  python forex_news_engine.py
# =============================================================================

def probe_actual_sources(out_dir: str = ".qp_cache/actual_probe") -> List[str]:
    """Simpan halaman kalender dari kandidat sumber angka AKTUAL (feed JSON faireconomy tidak memuatnya).

    Hanya untuk diagnosa: file disimpan apa adanya, lalu parser dibuat dari isinya.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    targets = {
        "forexfactory_week.html": "https://www.forexfactory.com/calendar?week=this",
        "forexfactory_day.html": "https://www.forexfactory.com/calendar?day=today",
        "myfxbook_calendar.html": "https://www.myfxbook.com/forex-economic-calendar",
        "investing_calendar.html": "https://www.investing.com/economic-calendar/",
    }
    report = []
    try:
        from curl_cffi import requests as creq
    except Exception as exc:  # noqa: BLE001
        return [f"curl_cffi tidak tersedia: {exc}"]
    for name, url in targets.items():
        try:
            r = creq.get(url, impersonate="chrome", timeout=25)
            path = os.path.join(out_dir, name)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(r.text)
            hits = sum(r.text.lower().count(k) for k in ("actual", "aktual"))
            report.append(f"{name}: HTTP {r.status_code} · {len(r.text):,} byte · kata 'actual' {hits}× → {path}")
        except Exception as exc:  # noqa: BLE001
            report.append(f"{name}: GAGAL {type(exc).__name__}: {exc}")
    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1].upper() == "PROBE_ACTUAL":
        for _line in probe_actual_sources():
            print(_line)
        raise SystemExit(0)
    _r = build_news_radar()
    print(f"\n=== FOREX NEWS RADAR · status {_r.status.value} · {_r.source} · {_r.total_records} record ===")
    for _e in _r.errors:
        print("ERROR:", _e)
    print("\nCurrency Outlook:")
    for _c, _o in _r.outlooks.items():
        print(f"  {_c}: {_o.label:<8} score {_o.score:+.3f}  strong {_o.strong_probability:5.1f}%  "
              f"conf {_o.confidence:.2f}  events {_o.n_events}")
    print("\nPair Direction:")
    for _p in _r.pairs:
        print(f"  {_p.display:<8} {_p.direction:<7} prob {_p.probability:5.1f}%  [{_p.risk_level}]  {_p.rationale}")
    print("\nRisk Warnings:")
    for _w in _r.warnings:
        print(f"  [{_w.level}] {_w.title} — {_w.message}")
