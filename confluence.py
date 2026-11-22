"""
QuantPulse · confluence.py
==========================
Membaca SATU aset dari empat sudut pandang lalu menghitung berapa faktor yang searah — "konfluensi".

    1. Kondisi pasar   — arah pasar keseluruhan (IHSG / BTC / suasana risiko global).
    2. Makro & aliran  — komponen makro/flow per kelas aset (asing, rupiah, komoditas, funding, COT, …).
    3. Teknikal        — tren, momentum, volume, lokasi harga terhadap support/resistance.
    4. Katalis & berita— aksi korporasi, nada berita, jadwal & kejutan data ekonomi.

Setiap faktor: status (+1 mendukung · −1 menentang · 0 netral · None tidak ada data), nilai, kalimat "Artinya",
dan tanda uji: "teruji", "teruji: tidak terbukti", atau "belum teruji".

PENTING: skor konfluensi adalah alat BELAJAR dan pemetaan kondisi, belum teruji sebagai sinyal.
Satu-satunya peringkat yang lolos uji tetap Skor Kekuatan (Saham IDX & Crypto).

Modul ini tanpa Streamlit; pengambilan konteks pasar (IHSG/BTC) memakai fungsi data yang sudah ada.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger("quantpulse.confluence")

PILLARS = ("Kondisi pasar", "Makro & aliran dana", "Teknikal", "Katalis & berita")
TESTED = "teruji"
TESTED_NO = "teruji: tidak terbukti"
UNTESTED = "belum teruji"

# Komponen makro yang tidak bisa diuji (riwayat data tidak tersedia) → hanya info, tidak masuk skor
UNTESTABLE_MACRO = frozenset({"btc_dominance"})

# Sikap mata uang saat pasar "berani" (risk-on). Risk-off = kebalikannya.
RISK_ON_TILT = {"AUD": 1.0, "NZD": 1.0, "CAD": 0.5, "GBP": 0.25, "EUR": 0.0, "USD": -0.5, "JPY": -1.0,
                "CHF": -1.0, "XAU": -0.5}


@dataclass
class Factor:
    pillar: str
    name: str
    status: Optional[int]          # +1 / 0 / -1 / None (tidak ada data)
    value: str
    meaning: str
    tested: str = UNTESTED
    scored: bool = True            # False = hanya info, tidak masuk skor (tidak bisa diuji: tanpa riwayat data)

    @property
    def icon(self) -> str:
        return {1: "✔", -1: "✘", 0: "•"}.get(self.status, "–")


@dataclass
class ConfluenceReport:
    thesis: str                    # mis. "Beli (naik)" / "EUR/USD turun"
    direction: int                 # +1 naik / -1 turun (arah yang dinilai)
    asset_class: str = ""
    factors: List[Factor] = field(default_factory=list)

    def pillar(self, name: str) -> List[Factor]:
        return [f for f in self.factors if f.pillar == name]

    def counts(self, pillar: Optional[str] = None) -> Dict[str, int]:
        fs = [f for f in (self.pillar(pillar) if pillar else self.factors) if f.scored]
        return {"plus": sum(1 for f in fs if f.status == 1), "minus": sum(1 for f in fs if f.status == -1),
                "flat": sum(1 for f in fs if f.status == 0), "none": sum(1 for f in fs if f.status is None)}

    @property
    def net(self) -> int:
        c = self.counts()
        return c["plus"] - c["minus"]

    @property
    def score(self) -> int:
        """0–100: porsi faktor mendukung di antara faktor yang punya arah (netral & tanpa data diabaikan)."""
        c = self.counts()
        n = c["plus"] + c["minus"]
        return int(round(100 * c["plus"] / n)) if n else 50

    @property
    def label(self) -> str:
        s, c = self.score, self.counts()
        if c["plus"] + c["minus"] < 3:
            return "Data kurang"
        if s >= 75:
            return "Searah kuat"
        if s >= 60:
            return "Cukup searah"
        if s > 40:
            return "Campuran"
        if s > 25:
            return "Cenderung berlawanan"
        return "Berlawanan kuat"

    @property
    def short(self) -> str:
        c = self.counts()
        return f"{c['plus']}✔ {c['minus']}✘"


# =============================================================================
# HELPER
# =============================================================================

def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _fmt(v: Optional[float], digits: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v:,.{digits}f}"


def pair_sides(display: str) -> tuple[str, str]:
    d = display.replace("=X", "").replace("/", "").upper()
    return d[:3], d[3:6]


# =============================================================================
# 1. KONDISI PASAR
# =============================================================================

def market_factors(asset_class: str, display: str, direction: int, macro: Dict[str, Any],
                   market: Dict[str, Any]) -> List[Factor]:
    P = PILLARS[0]
    out: List[Factor] = []
    risk = macro.get("risk_status")
    vix = macro.get("vix")
    risk_sig = getattr(risk, "signal", None)

    if asset_class in ("IDX", "CRYPTO"):
        idx = market.get("index") or {}
        name = "IHSG" if asset_class == "IDX" else "Bitcoin"
        close, ema = _num(idx.get("close")), _num(idx.get("ema200"))
        if close is not None and ema is not None:
            up = close >= ema
            dist = (close / ema - 1) * 100
            out.append(Factor(P, f"Tren {name} (EMA200)", 1 if up else -1,
                              f"{_fmt(close, 0 if asset_class == 'IDX' else 0)} · {dist:+.1f}% vs EMA200",
                              f"{name} {'di atas' if up else 'di bawah'} rata-rata 200 hari → pasar secara umum "
                              f"{'sedang naik, arus mendukung pembeli' if up else 'sedang lemah, lebih banyak saham/koin ikut turun'}."))
        else:
            out.append(Factor(P, f"Tren {name} (EMA200)", None, "—", f"Data {name} tidak tersedia."))
        chg = _num(idx.get("chg20"))
        if chg is not None:
            st = 1 if chg > 2 else -1 if chg < -2 else 0
            out.append(Factor(P, f"Momentum {name} 20 hari", st, f"{chg:+.1f}%",
                              f"Dalam ±1 bulan terakhir {name} {'naik' if chg > 0 else 'turun'} {abs(chg):.1f}% — "
                              + ("cukup kuat." if st else "masih datar.")))
        if asset_class == "CRYPTO":
            fng = macro.get("fear_greed")
            v = _num(getattr(fng, "value", None))
            if v is not None:
                st = 1 if v < 25 else -1 if v > 75 else 0
                out.append(Factor(P, "Fear & Greed", st, f"{v:.0f}",
                                  "Ketakutan ekstrem sering jadi area beli (kontrarian), keserakahan ekstrem area hati-hati."
                                  if st else "Sentimen tidak ekstrem — tidak memberi arah."))
    if risk_sig:
        if asset_class == "FOREX":
            b, q = pair_sides(display)
            tilt = RISK_ON_TILT.get(b, 0) - RISK_ON_TILT.get(q, 0)
            sign = {"RISK-ON": 1, "RISK-OFF": -1}.get(risk_sig, 0)
            st = int(np.sign(tilt * sign)) * direction if tilt and sign else 0
            out.append(Factor(P, "Suasana risiko global", st, risk_sig,
                              f"Saat pasar {'berani (risk-on)' if sign > 0 else 'takut (risk-off)' if sign < 0 else 'netral'}, "
                              f"{b if tilt * (sign or 1) > 0 else q} biasanya lebih diminati." if sign and tilt else
                              "Suasana pasar netral atau pair ini tidak sensitif terhadap risiko."))
        else:
            st = {"RISK-ON": 1, "RISK-OFF": -1}.get(risk_sig, 0)
            out.append(Factor(P, "Suasana risiko global", st, risk_sig, scored=False, meaning=
                              "Pasar global sedang berani mengambil risiko — biasanya baik untuk saham & crypto."
                              if st > 0 else "Pasar global sedang takut — aset berisiko cenderung tertekan."
                              if st < 0 else "Pasar global netral."))
    v = _num(getattr(vix, "value", None))
    if v is not None:
        st = -1 if v > 25 else 1 if v < 15 else 0
        if asset_class == "FOREX":
            st = 0
        out.append(Factor(P, "VIX (gejolak saham AS)", st, f"{v:.1f}",
                          "Di atas 25 = pasar gelisah, pergerakan liar. Di bawah 15 = tenang." if asset_class != "FOREX"
                          else "Tingkat gejolak global — sebagai konteks ukuran posisi."))
    return out


# =============================================================================
# 2. MAKRO & ALIRAN DANA
# =============================================================================

def macro_factors(r: Any, direction: int) -> List[Factor]:
    P = PILLARS[1]
    score = r.long_score if direction > 0 else r.short_score
    if score is None:
        score = r.chosen
    if score is None:
        return []
    out: List[Factor] = []
    if not score.macro.components:
        return [Factor(P, "Data makro & aliran dana", None, "tidak tersedia",
                       "Sumber data makro/flow untuk aset ini sedang tidak bisa diambil.")]
    for c in score.macro.components:
        if c.status == "FALLBACK" or not c.included:
            out.append(Factor(P, c.label, None, "data tidak tersedia",
                              "Sumber data gagal diambil — tidak dihitung."))
            continue
        st = 1 if c.support >= 0.6 else -1 if c.support <= 0.4 else 0
        info_only = c.key in UNTESTABLE_MACRO and r.asset_class in ("IDX", "CRYPTO")
        note = {"derivatives_sentiment": " Versi uji memakai funding rate saja (riwayat rasio long/short tidak ada)."
                }.get(c.key, "")
        out.append(Factor(P, c.label, st, str(c.signal).replace("_", " ").title(),
                          (c.detail or "") + f" (dukungan {c.support * 100:.0f}% untuk arah yang dinilai)." + note,
                          scored=not info_only))
    return out


# =============================================================================
# 3. TEKNIKAL
# =============================================================================

def technical_factors(r: Any, direction: int) -> List[Factor]:
    P = PILLARS[2]
    s, lv = r.snapshot or {}, r.levels or {}
    d = direction
    out: List[Factor] = []
    close, ema, sma20, sma50 = (_num(s.get(k)) for k in ("close", "ema200", "sma20", "sma50"))
    rsi, hist, vr = _num(s.get("rsi")), _num(s.get("macd_hist")), _num(s.get("vol_ratio"))
    atr, atr_pct, atr_avg = _num(s.get("atr")), _num(s.get("atr_pct")), _num(s.get("atr_pct_avg"))
    opn = _num(s.get("open"))

    if close is not None and ema is not None:
        up = close >= ema
        out.append(Factor(P, "Tren jangka panjang (EMA200)", (1 if up else -1) * d,
                          f"{(close / ema - 1) * 100:+.1f}% vs EMA200",
                          f"Harga {'di atas' if up else 'di bawah'} rata-rata 200 bar → tren besar {'naik' if up else 'turun'}.",
                          TESTED_NO if r.asset_class == "IDX" else UNTESTED))
    if sma20 is not None and sma50 is not None:
        up = sma20 >= sma50
        out.append(Factor(P, "Tren menengah (MA20 vs MA50)", (1 if up else -1) * d,
                          f"MA20 {'>' if up else '<'} MA50",
                          f"Rata-rata 20 bar {'di atas' if up else 'di bawah'} rata-rata 50 bar → tren menengah "
                          f"{'naik' if up else 'turun'}."))
    htf = s.get("htf_trend")
    if isinstance(htf, dict) and htf.get("trend"):
        up = htf["trend"] == "UP"
        out.append(Factor(P, f"Tren timeframe besar ({htf.get('timeframe', '')})", (1 if up else -1) * d,
                          "naik" if up else "turun", "Arah di timeframe lebih besar — konfirmasi tren."))
    if rsi is not None:
        if rsi >= 70:
            st, txt = 0, "jenuh beli — momentum kuat tapi rawan koreksi"
        elif rsi <= 30:
            st, txt = 0, "jenuh jual — momentum lemah tapi rawan pantulan"
        elif rsi >= 55:
            st, txt = d, "momentum naik"
        elif rsi <= 45:
            st, txt = -d, "momentum turun"
        else:
            st, txt = 0, "momentum netral"
        out.append(Factor(P, "Momentum RSI(14)", st, f"{rsi:.0f}", f"RSI {rsi:.0f}: {txt}."))
    if hist is not None:
        up = hist > 0
        out.append(Factor(P, "MACD", (1 if up else -1) * d, "di atas sinyal" if up else "di bawah sinyal",
                          f"Dorongan harga jangka pendek sedang {'menguat' if up else 'melemah'}."))
    if vr is not None:
        green = close is not None and opn is not None and close >= opn
        if vr >= 1.5:
            st = (1 if green else -1) * d
            txt = f"volume {vr:.1f}× rata-rata dengan candle {'hijau (pembeli)' if green else 'merah (penjual)'}"
        else:
            st, txt = 0, f"volume {vr:.1f}× rata-rata — tidak ada lonjakan"
        out.append(Factor(P, "Volume", st, f"{vr:.2f}×", txt[0].upper() + txt[1:] + "."))
    sup, res = _num(lv.get("support")), _num(lv.get("resistance"))
    if close is not None and atr:
        room_up = (res - close) / atr if res and res > close else None
        room_dn = (close - sup) / atr if sup and sup < close else None
        target, guard = (room_up, room_dn) if d > 0 else (room_dn, room_up)
        if target is not None and target < 1:
            st, txt = -1, f"ruang ke {'resistance' if d > 0 else 'support'} tinggal {target:.1f}× ATR — sempit"
        elif guard is not None and guard < 1.5:
            st, txt = 1, f"dekat {'support' if d > 0 else 'resistance'} ({guard:.1f}× ATR) — titik stop dekat, risiko kecil"
        else:
            st, txt = 0, "di tengah area — tidak dekat support maupun resistance"
        out.append(Factor(P, "Lokasi harga (support/resistance)", st,
                          f"S {_fmt(sup)} · R {_fmt(res)}", txt[0].upper() + txt[1:] + "."))
    if atr_pct is not None and atr_avg:
        hi = atr_pct > atr_avg * 1.3
        out.append(Factor(P, "Volatilitas (ATR)", 0, f"{atr_pct:.2f}% (rata-rata {atr_avg:.2f}%)",
                          "Gejolak di atas biasa → stop loss lebih lebar, lot lebih kecil." if hi
                          else "Gejolak normal."))
    return out


# =============================================================================
# 4. KATALIS & BERITA
# =============================================================================

def catalyst_factors(r: Any, direction: int, catalysts: Any = None, news: Any = None,
                     radar: Any = None, tone_fn: Any = None) -> List[Factor]:
    P = PILLARS[3]
    out: List[Factor] = []
    if r.asset_class == "IDX":
        if catalysts is None or getattr(catalysts, "status", None) is not None and \
                str(getattr(catalysts.status, "value", catalysts.status)) == "UNAVAILABLE":
            out.append(Factor(P, "Aksi korporasi 30 hari", None, "tidak bisa diambil", "Data BEI tidak tersedia."))
        else:
            evs = list(getattr(catalysts, "events", []) or [])
            buyback = [e for e in evs if e.type_key == "BUYBACK"]
            if buyback:
                out.append(Factor(P, "Buyback", -1, f"{len(buyback)} pengumuman",
                                  "Uji Event Study: setelah buyback, saham rata-rata tertinggal −2,1% dari saham lain "
                                  "(176 kasus) → coret dari daftar beli.", TESTED))
            others = [e for e in evs if e.type_key != "BUYBACK"]
            if others:
                labels = ", ".join(dict.fromkeys(e.label for e in others[:4]))
                out.append(Factor(P, "Aksi korporasi lain", 0, labels,
                                  "Informasi — dampaknya beragam, lihat daftar di bawah."))
            if not evs:
                out.append(Factor(P, "Aksi korporasi 30 hari", 0, "tidak ada", "Tidak ada pengumuman penting."))
    if r.asset_class in ("IDX", "CRYPTO") and news is not None:
        items = list(getattr(news, "items", []) or [])
        if items and tone_fn:
            t = sum(tone_fn(n.title) for n in items)
            st = (1 if t >= 2 else -1 if t <= -2 else 0) * direction
            out.append(Factor(P, "Nada berita 14 hari", st, f"{len(items)} berita · nada {t:+d}",
                              "Hitungan kata positif/negatif di judul. Ramai diberitakan ≠ akan naik.", scored=False))
        elif not items:
            out.append(Factor(P, "Berita 14 hari", 0, "tidak ada", "Tidak ada berita yang menyebut aset ini.",
                              scored=False))
    if r.asset_class == "FOREX" and radar is not None:
        b, q = pair_sides(r.display)
        from datetime import datetime, timezone, timedelta
        now = datetime.now(timezone.utc)
        soon = [i for i in radar.events if i.event.currency in (b, q) and i.event.time_utc
                and now <= i.event.time_utc <= now + timedelta(hours=24) and i.event.is_key_event]
        if soon:
            e = min(soon, key=lambda i: i.event.time_utc).event
            hrs = (e.time_utc - now).total_seconds() / 3600
            out.append(Factor(P, "Event penting ≤24 jam", 0, f"{e.currency} {e.title} · {hrs:.0f} jam lagi",
                              "Arah sebelum rilis tidak bisa ditebak (uji: acak). Hindari masuk menjelang rilis.",
                              TESTED_NO))
        recent = [i for i in radar.events if i.event.currency in (b, q) and i.event.time_utc and i.event.actual_raw
                  and now - timedelta(hours=1) <= i.event.time_utc <= now and i.label in ("BULLISH", "BEARISH")]
        for i in recent[:2]:
            ccy_dir = 1 if i.label == "BULLISH" else -1
            pair_dir = ccy_dir * (1 if i.event.currency == b else -1)
            out.append(Factor(P, f"Kejutan {i.event.currency} {i.event.title}", pair_dir * direction,
                              f"{i.event.actual_raw} vs {i.event.forecast_raw or '—'}",
                              "Arah jam pertama sesudah rilis terbukti searah ±62–72%, tetapi biasanya sudah "
                              "terjadi di menit pertama — jangan kejar.", TESTED))
        if not soon and not recent:
            out.append(Factor(P, "Jadwal berita", 0, "tenang 24 jam", "Tidak ada event penting dalam 24 jam."))
    return out


# =============================================================================
# GABUNGAN
# =============================================================================

def build_confluence(r: Any, macro: Optional[Dict[str, Any]] = None, market: Optional[Dict[str, Any]] = None,
                     catalysts: Any = None, news: Any = None, radar: Any = None, tone_fn: Any = None) -> ConfluenceReport:
    """Tidak pernah melempar exception; faktor yang gagal dihitung dilewati."""
    if r.asset_class in ("IDX", "CRYPTO"):
        direction, thesis = 1, "Beli (harga naik)"
    else:
        direction = 1 if (r.direction or "LONG") == "LONG" else -1
        thesis = f"{r.display} {'naik' if direction > 0 else 'turun'}"
    rep = ConfluenceReport(thesis=thesis, direction=direction, asset_class=r.asset_class)
    for fn, args in ((market_factors, (r.asset_class, r.display, direction, macro or {}, market or {})),
                     (macro_factors, (r, direction)),
                     (technical_factors, (r, direction)),
                     (catalyst_factors, (r, direction, catalysts, news, radar, tone_fn))):
        try:
            rep.factors.extend(fn(*args))
        except Exception as exc:  # satu pilar gagal tidak menggagalkan yang lain
            logger.warning("Konfluensi %s gagal: %s", fn.__name__, exc)
    return rep


def index_context(df: Any) -> Dict[str, Any]:
    """Ringkasan tren dari DataFrame OHLCV (IHSG / BTC): close, EMA200, perubahan 20 bar."""
    try:
        c = df["Close"].dropna()
        if len(c) < 60:
            return {}
        ema = c.ewm(span=200, adjust=False).mean()
        return {"close": float(c.iloc[-1]), "ema200": float(ema.iloc[-1]),
                "chg20": float((c.iloc[-1] / c.iloc[-21] - 1) * 100) if len(c) > 21 else None}
    except Exception:  # noqa: BLE001
        return {}


__all__: Sequence[str] = ("Factor", "ConfluenceReport", "PILLARS", "build_confluence", "index_context",
                          "TESTED", "TESTED_NO", "UNTESTED")
