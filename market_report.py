"""
QuantPulse · market_report.py
=============================
Kerangka 6 langkah (seperti stock_report.py untuk Saham IDX) untuk Crypto dan Forex/emas.

CRYPTO (thesis: beli/akumulasi spot)
    1. Posisi derivatif   — funding rate, rasio long/short, risiko squeeze         (25)
    2. Aliran dana         — proxy dari volume bursa: volume naik vs turun, OBV      (20)
    3. Katalis             — berita (listing, upgrade, ETF…) & arah BTC dominance    (25)
    4. Kondisi koin        — tren EMA200 (teruji), kekuatan vs BTC, likuiditas, F&G  (20)
    5. Risiko              — squeeze, euforia, BTC lemah, berita buruk, Q1            (10)
    Timing teruji = Skor Kekuatan crypto.

FOREX & EMAS — mode Swing (arah dipilih otomatis: yang skornya lebih tinggi, beli atau jual)
    1. COT institusi       — posisi hedge fund (CFTC) base vs quote                  (25)
    2. Bank sentral        — selisih suku bunga & arah perubahan terakhir            (25)
    3. DXY & risiko global — arah dolar & suasana risk-on/off                         (20)
    4. Sentimen retail     — kontrarian (Myfxbook)                                    (20)
    5. Risiko              — rilis besar <24 jam, teknikal berlawanan, gejolak        (10)
    Seluruhnya BELUM TERUJI untuk swing (label jelas). Mode Cepat (berita) ada di app & teruji terpisah.

Fungsi murni: data dimasukkan oleh app (MetricResult dari macro_sentiment_fetcher, CBSnapshot, radar berita).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from stock_report import (Answer, Risk, Step, StockReport, _num, _pct, checks_line, coverage_guard, finalize_total,
                          no_data)

CRYPTO_ORDER = ("deriv", "flow", "catalyst", "coin", "redflag")
CRYPTO_META = {
    "deriv": ("Posisi derivatif", "funding, long/short, risiko squeeze", "Siapa yang sudah terlalu ramai di satu sisi",
              25, "good"),
    "flow": ("Aliran dana & whale", "akun top, open interest, taker, premium, stablecoin",
             "Ke mana uang besar bergerak", 20, "info"),
    "catalyst": ("Katalis", "pemicu, kapan, seberapa konkret", "Membedakan “menarik” vs “ada alasan sekarang”", 25, "warn"),
    "coin": ("Kondisi koin", "tren, kekuatan vs BTC, likuiditas", "Filter “apakah koinnya sehat”", 20, "neutral"),
    "redflag": ("Risiko & counter-signal", "apa yang bisa membuat thesis salah", "Yang dipantau setelah masuk", 10, "crit"),
}
FX_ORDER = ("cot", "cb", "macro", "retail", "redflag")
FX_META = {
    "cot": ("COT institusi", "posisi hedge fund (CFTC)", "Smart money mingguan — arah besar", 25, "good"),
    "cb": ("Bank sentral & suku bunga", "selisih bunga, arah kebijakan", "Penggerak utama tren mata uang", 25, "warn"),
    "macro": ("DXY & risiko global", "arah dolar, risk-on/off", "Angin dari pasar global", 20, "info"),
    "retail": ("Sentimen retail", "kontrarian — lawan kerumunan", "Ritel yang terlalu ramai sering salah", 20, "neutral"),
    "redflag": ("Risiko & counter-signal", "apa yang bisa membuat thesis salah", "Yang dipantau setelah masuk", 10, "crit"),
}
POS_NEWS = re.compile(r"\blist(ing|ed)\b|\betf\b|mainnet|upgrade|hard ?fork|halving|partnership|kemitraan|integrat|"
                      r"approv|launch|peluncuran|\bburn|staking|adopsi|adoption|treasury|cadangan", re.I)
NEG_NEWS = re.compile(r"hack|exploit|delist|unlock|lawsuit|gugat|sues|investigat|bangkrut|bankrupt|outflow|"
                      r"penipuan|fraud|ban\b|larang", re.I)
SEVERE_NEWS = re.compile(r"hack|exploit|delist|fraud|penipuan|bankrupt|bangkrut", re.I)
RISK_ON_CCY = {"AUD": 1, "NZD": 1, "CAD": 0.5, "GBP": 0.3, "EUR": 0.2, "USD": -0.5, "JPY": -1, "CHF": -1, "XAU": -0.7}
CB_BY_CCY = {"USD": "FED", "EUR": "ECB", "GBP": "BOE", "JPY": "BOJ", "CAD": "BOC", "AUD": "RBA", "NZD": "RBNZ",
             "CHF": "SNB"}


def _step(meta: Dict[str, Tuple], key: str, score: int, status: str, answers: List[Answer], note: str = "",
          links: Optional[List[Tuple[str, str]]] = None) -> Step:
    t, sub, why, w, tone = meta[key]
    return Step(key, score, status, answers, note, links or [], title=t, subtitle=sub, why=why, weight=w, tone=tone)


def _status(score: int) -> str:
    return "Sinyal kuat" if score >= 75 else "Butuh konfirmasi" if score >= 25 else "Negatif"


def _idn_pct(v: Any) -> str:
    return f"{float(v):.2f}".rstrip("0").rstrip(".").replace(".", ",") + "%"


def usd(v: Optional[float]) -> str:
    if v is None:
        return "—"
    a = abs(v)
    if a >= 1e9:
        return f"${v / 1e9:,.2f} M"
    if a >= 1e6:
        return f"${v / 1e6:,.1f} jt"
    return f"${v:,.2f}" if a >= 1 else f"${v:.6g}"


def fx_price(v: Optional[float], pair: str) -> str:
    if v is None:
        return "—"
    p = pair.upper()
    return f"{v:,.2f}" if p.startswith("XAU") else f"{v:.3f}" if "JPY" in p else f"{v:.5f}"


def _fallback(m: Any) -> bool:
    return m is None or bool(getattr(m, "is_fallback", False)) or str(getattr(getattr(m, "status", ""), "value",
                                                                                getattr(m, "status", ""))) in (
        "FALLBACK", "NOT_APPLICABLE")


def _scores_and_verdict(rep: StockReport, key_a: str, key_b: str, big: List[Risk],
                        labels: Tuple[str, str, str]) -> None:
    n50, n_avail = finalize_total(rep)
    a, b = rep.steps[key_a], rep.steps[key_b]
    rep.checks = [checks_line(n50, n_avail),
                  (f"{a.title} ATAU {b.title.lower()} skor 100", a.score == 100 or b.score == 100),
                  ("Tidak ada red flag besar", not big)]
    if rep.total >= 75 and all(ok for _, ok in rep.checks):
        rep.verdict, rep.verdict_kind = labels[0], "good"
    elif rep.total >= 45 and not big:
        rep.verdict, rep.verdict_kind = labels[1], "warn"
    else:
        rep.verdict, rep.verdict_kind = labels[2], "crit"
    rep.grade = ("A" if rep.total >= 75 else "B" if rep.total >= 60 else "C" if rep.total >= 45 else
                 "D" if rep.total >= 30 else "E")
    coverage_guard(rep)


def _redflag_step(meta: Dict[str, Tuple], risks: List[Risk]) -> Tuple[Step, List[Risk]]:
    big = [k for k in risks if k.level == "besar"]
    minor = [k for k in risks if k.level == "minor"]
    score = 0 if big else 100 if not minor else 50 if len(minor) == 1 else 25
    return _step(meta, "redflag", score, "Negatif" if big else "Sinyal kuat" if not minor else "Butuh konfirmasi",
                 [Answer("Red flag besar", ", ".join(k.category for k in big) or "Tidak ada", "bad" if big else "good"),
                  Answer("Risiko minor", ", ".join(k.category for k in minor) or "Tidak ada",
                         "bad" if len(minor) >= 2 else "neutral" if minor else "good")],
                 "Bukan untuk membatalkan thesis, tapi untuk tahu apa yang dipantau setelah masuk (sinyal exit)."), big


# =============================================================================
# CRYPTO
# =============================================================================

def volume_flow(df: Optional[pd.DataFrame], n: int = 20) -> Dict[str, float]:
    """Proxy aliran dana dari OHLCV harian: rasio volume hari naik/turun, tren OBV, volume vs 90 hari."""
    if df is None or len(df) < 60:
        return {}
    c = df["Close"] if "Close" in df.columns else df["close"]
    v = df["Volume"] if "Volume" in df.columns else df["volume"]
    up = (c.diff() > 0).iloc[-n:]
    vl = v.iloc[-n:]
    vu, vd = float(vl[up].sum()), float(vl[~up].sum())
    obv = (np.sign(c.diff().fillna(0)) * v).cumsum()
    return {"updown": vu / vd if vd > 0 else 2.0,
            "obv_slope": float(obv.iloc[-1] - obv.iloc[-n]) / max(1e-9, float(vl.mean()) * n),
            "vol_trend": float(vl.mean() / max(1e-9, v.iloc[-90:].mean())),
            "dollar_vol": float((v * c).iloc[-30:].mean())}


def _ret(df: Optional[pd.DataFrame], n: int) -> Optional[float]:
    if df is None or len(df) <= n:
        return None
    c = df["Close"] if "Close" in df.columns else df["close"]
    return float(c.iloc[-1] / c.iloc[-1 - n] - 1) * 100


def build_crypto_report(r: Any, sc: Optional[Dict[str, Any]], df: Optional[pd.DataFrame],
                        btc_df: Optional[pd.DataFrame], deriv: Any, fr_hist: Optional[pd.DataFrame],
                        btc_d: Any, fng: Any, news: Any, market: Dict[str, Any],
                        coin_flow: Optional[Dict[str, Any]] = None, mkt_flow: Optional[Dict[str, Any]] = None,
                        lab: Optional[Dict[str, Optional[str]]] = None, supply: Optional[Dict[str, Any]] = None,
                        unlocks: Optional[List[Dict[str, Any]]] = None, today: Optional[date] = None,
                        sl_atr: float = 1.5, hold_days: int = 20) -> StockReport:
    M = CRYPTO_META
    base = r.display.split("/")[0]
    price = _num(r.snapshot.get("close"))
    rep = StockReport(ticker=r.ticker, code=base, name=r.display, sector="Crypto", price=price,
                      ytd=_ret(df, 30), asset_class="CRYPTO", order=CRYPTO_ORDER,
                      score_sub="Derivatif & katalis paling berat · 75+ akumulasi · 45–74 watchlist · bobot belum teruji")
    risks: List[Risk] = []
    is_btc = base.upper() in ("BTC", "WBTC")

    # 1. Derivatif
    A: List[Answer] = []
    if _fallback(deriv):
        s1 = no_data(_step(M, "deriv", 0, "Butuh konfirmasi",
                           [Answer("Funding & long/short", "Data futures tidak tersedia (koin tanpa kontrak "
                                   "perpetual, atau Binance/Bybit/Gate gagal).", "missing")],
                           "Tidak dinilai (bobot dibagi ke faktor lain). Cek manual di Coinglass.",
                           [("Coinglass", f"https://www.coinglass.com/currencies/{base}")]))
    else:
        d = deriv.details
        fr = _num(d.get("funding_rate_pct"))
        lp = _num(d.get("long_pct")) or 50.0
        sq = d.get("squeeze_risk", "NONE")
        A.append(Answer("Funding rate?", (f"{fr:+.4f}% per 8 jam — " + (
            "long membayar mahal (ramai beli)" if fr >= 0.03 else "short membayar (ramai jual)" if fr < 0 else "normal"))
                        if fr is not None else "—", "bad" if fr is not None and fr >= 0.03 else
                        "good" if fr is not None and fr < 0 else "neutral"))
        if fr_hist is not None and not fr_hist.empty and {"fr_7", "fr_30"} <= set(fr_hist.columns):
            f7, f30 = _num(fr_hist["fr_7"].iloc[-1]), _num(fr_hist["fr_30"].iloc[-1])
            if f7 is not None and f30 is not None:
                A.append(Answer("Tren funding?", f"rata-rata 7 hari {f7:+.4f}% vs 30 hari {f30:+.4f}% — "
                                + ("makin ramai long" if f7 > f30 + 0.003 else "mendingin" if f7 < f30 - 0.003 else
                                   "stabil"), "bad" if f7 > f30 + 0.003 else "neutral"))
        A.append(Answer("Rasio long/short ritel?", f"{lp:.0f}% akun long · {100 - lp:.0f}% short",
                        "bad" if lp >= 60 else "good" if lp <= 45 else "neutral"))
        A.append(Answer("Risiko squeeze?", {"SHORT_SQUEEZE_RISK": "Short ramai + funding negatif → potensi short "
                                            "squeeze (harga didorong naik)",
                                            "LONG_SQUEEZE_RISK": "Long ramai + funding tinggi → rawan long squeeze "
                                            "(likuidasi beruntun turun)"}.get(sq, "Tidak terdeteksi"),
                        "good" if sq == "SHORT_SQUEEZE_RISK" else "bad" if sq == "LONG_SQUEEZE_RISK" else "neutral"))
        if sq == "SHORT_SQUEEZE_RISK":
            score = 100
        elif sq == "LONG_SQUEEZE_RISK":
            score = 0
            risks.append(Risk("Long squeeze", "Posisi beli terlalu ramai?", f"Funding {fr:+.4f}% & {lp:.0f}% long",
                              "besar"))
        elif (fr is not None and fr < 0.005) or lp <= 45:
            score = 75
        elif (fr is not None and fr >= 0.03) or lp >= 60:
            score = 25
            risks.append(Risk("Long ramai", "Banyak yang sudah beli dengan leverage?",
                              f"Funding {fr:+.4f}% · {lp:.0f}% long" if fr is not None else f"{lp:.0f}% long", "minor"))
        else:
            score = 50
        s1 = _step(M, "deriv", score, _status(score), A,
                   "Logika kontrarian: posisi yang terlalu ramai rawan dipaksa keluar. Funding sudah termasuk dalam "
                   "Skor Kekuatan (teruji); aturan squeeze di sini belum teruji.",
                   [("Coinglass", f"https://www.coinglass.com/currencies/{base}")])

    # 2. Aliran dana & whale
    vf = volume_flow(df)
    cf_, mf = coin_flow or {}, mkt_flow or {}
    lab = lab or {}
    A, pts, n = [], 0, 0
    if cf_.get("top_ls") is not None:
        ch = cf_.get("top_ls_chg") or 0.0
        A.append(Answer("Akun top (whale) Binance?", f"{cf_.get('top_long_pct') or 0:.0f}% posisi long (rasio "
                        f"{cf_['top_ls']:.2f}), 7 hari {_pct(ch)} — " + ("menambah long" if ch >= 5 else
                                                                         "mengurangi long" if ch <= -5 else "stabil"),
                        "good" if ch >= 5 else "bad" if ch <= -5 else "neutral"))
        pts, n = pts + (1 if ch >= 5 else -1 if ch <= -5 else 0), n + 1
        if ch <= -10:
            risks.append(Risk("Whale keluar", "Akun besar mengurangi posisi beli?", f"rasio long/short akun top "
                              f"{_pct(ch)} dalam 7 hari", "minor"))
    pc7 = cf_.get("price_chg7", _ret(df, 7))
    if cf_.get("oi_chg") is not None and pc7 is not None:
        oc = cf_["oi_chg"]
        if oc > 5 and pc7 > 0:
            txt, v = "OI naik + harga naik → uang baru masuk ke posisi beli", 1
        elif oc > 5 and pc7 < 0:
            txt, v = "OI naik + harga turun → posisi jual menumpuk", -1
        elif oc < -5 and pc7 > 0:
            txt, v = "OI turun + harga naik → hanya short menutup posisi (kenaikan lemah)", 0
        elif oc < -5 and pc7 < 0:
            txt, v = "OI turun + harga turun → long dilikuidasi / keluar", 0
        else:
            txt, v = "OI relatif datar", 0
        A.append(Answer("Open interest 7 hari?", f"OI {_pct(oc)}, harga {_pct(pc7)} — {txt}",
                        "good" if v > 0 else "bad" if v < 0 else "neutral"))
        pts, n = pts + v, n + 1
    if cf_.get("taker7") is not None:
        tk = cf_["taker7"]
        A.append(Answer("Pembeli agresif (taker) 7 hari?", f"rasio beli/jual {tk:.2f} — "
                        + ("pembeli lebih agresif" if tk > 1.05 else "penjual lebih agresif" if tk < 0.95 else
                           "seimbang"), "good" if tk > 1.05 else "bad" if tk < 0.95 else "neutral"))
        pts, n = pts + (1 if tk > 1.05 else -1 if tk < 0.95 else 0), n + 1
    if mf.get("premium7") is not None:
        z = mf.get("premium_z")
        sig = (z > 0.5) if z is not None else mf["premium7"] > 0.05
        neg_ = (z < -0.5) if z is not None else mf["premium7"] < -0.05
        src = mf.get("premium_src") or "Coinbase"
        A.append(Answer(f"Premium BTC {src} (permintaan AS)?", f"{mf['premium7']:+.3f}% rata-rata 7 hari"
                        + (f" (z {z:+.1f})" if z is not None else "") + " — "
                        + ("permintaan AS kuat" if sig else "permintaan AS lemah" if neg_ else "normal")
                        + f" · uji: {lab.get('premium') or 'belum dijalankan'}",
                        "good" if sig else "bad" if neg_ else "neutral"))
        pts, n = pts + (0.5 if sig else -0.5 if neg_ else 0), n + 1      # bobot ½: uji belum lolos (IC +0,11)
    if mf.get("stable_chg30") is not None:
        g = mf["stable_chg30"]
        A.append(Answer("Suplai stablecoin 30 hari?", f"{_pct(g, 1)} (total {usd(mf.get('stable_usd'))}) — "
                        + ("amunisi baru masuk" if g > 1.5 else "dana keluar dari crypto" if g < 0 else "stabil")
                        + f" · info saja, tidak dihitung (uji: {lab.get('stable') or 'belum dijalankan'})",
                        "neutral"))
    if vf:
        ud = vf["updown"]
        A.append(Answer("Volume saat naik vs turun (20 hari)?", f"{ud:.2f}× — " + (
            "akumulasi" if ud >= 1.2 else "distribusi" if ud <= 0.8 else "seimbang"),
            "good" if ud >= 1.2 else "bad" if ud <= 0.8 else "neutral"))
        pts, n = pts + (1 if ud >= 1.2 else -1 if ud <= 0.8 else 0), n + 1
    if n == 0:
        s2 = no_data(_step(M, "flow", 0, "Butuh konfirmasi", [Answer("Aliran dana", "Data tidak tersedia.", "missing")],
                           "Tidak dinilai (bobot dibagi ke faktor lain)."))
    else:
        score = 100 if pts >= 3 else 75 if pts >= 1.5 else 50 if pts >= 0 else 25 if pts >= -1 else 0
        if score == 0:
            risks.append(Risk("Distribusi", "Uang besar sedang keluar?", "mayoritas indikator aliran negatif",
                              "minor"))
        days = cf_.get("days")
        s2 = _step(M, "flow", score, _status(score), A,
                   "Akun top/OI/taker dari Binance futures (gratis, riwayat API ±30 hari) — disimpan harian "
                   + (f"({days} hari terkumpul) " if days else "") + "untuk diuji Januari 2027. Coinbase premium & "
                   "stablecoin diuji di Lab: premium bobot ½ (cenderung positif, belum lolos), stablecoin hanya info (tidak "
                   "berguna untuk timing).",
                   [("Coinglass", f"https://www.coinglass.com/currencies/{base}"),
                    ("Arkham (whale)", "https://intel.arkm.com/"), ("CryptoQuant", "https://cryptoquant.com/")])

    # 3. Katalis
    items = list(getattr(news, "items", []) or []) if news is not None else []
    pos = [n for n in items if POS_NEWS.search(n.title or "") and not NEG_NEWS.search(n.title or "")]
    neg = [n for n in items if NEG_NEWS.search(n.title or "")]
    A = []
    btcd_trend = (btc_d.details or {}).get("trend") if btc_d is not None and not _fallback(btc_d) else None
    if pos:
        level, score = 2, 75
        A.append(Answer("Pemicu yang sudah dikonfirmasi?", "; ".join(n.title[:90] for n in pos[:2]), "good"))
    elif btcd_trend in ("RISING", "FALLING"):
        favor = (btcd_trend == "RISING") == is_btc
        level, score = 3, 50 if favor else 25
        A.append(Answer("Katalis sektoral (BTC dominance)?",
                        f"BTC.D {'naik' if btcd_trend == 'RISING' else 'turun'} → "
                        + ("mendukung " + ("BTC" if is_btc else "altcoin") if favor else
                           "dana condong ke " + ("altcoin" if is_btc else "BTC")), "good" if favor else "bad"))
    else:
        level, score = 4, 0
        A.append(Answer("Ada pemicu?", "Tidak ada katalis spesifik dari berita 14 hari.", "missing"))
    A.insert(0, Answer("Level konkret", f"Level {level} — " + {2: "Konkret, belum bertanggal", 3: "Potensial, sektoral",
                                                               4: "Belum ada"}[level],
                       "good" if level <= 2 else "neutral" if level == 3 else "missing"))
    today = today or date.today()
    soon = [u for u in (unlocks or []) if 0 <= (date.fromisoformat(u["date"]) - today).days <= 30]
    if soon:
        tot = sum(float(u["pct"]) for u in soon)
        A.append(Answer("Jadwal unlock 30 hari?", "; ".join(f"{u['date']} · {_idn_pct(u['pct'])} suplai"
                                                           + (f" ({u['note']})" if u.get("note") else "") for u in soon),
                        "bad"))
        risks.append(Risk("Unlock token", "Suplai baru masuk pasar ≤30 hari?", f"total {_idn_pct(tot)} suplai",
                          "besar" if tot >= 2 else "minor"))
    elif unlocks is not None:
        A.append(Answer("Jadwal unlock 30 hari?", "Tidak ada yang tercatat — cek Tokenomist/CryptoRank lalu catat "
                        "di bawah.", "missing"))
    if neg:
        A.append(Answer("Berita negatif?", "; ".join(n.title[:90] for n in neg[:2]), "bad"))
        severe = any(SEVERE_NEWS.search(n.title or "") for n in neg)
        risks.append(Risk("Berita buruk", "Hack, delisting, unlock besar, gugatan?",
                          neg[0].title[:100], "besar" if severe else "minor"))
    s3 = _step(M, "catalyst", score, _status(score) if score else "Netral", A,
               "Jadwal unlock/listing/upgrade bertanggal belum ada sumber gratis otomatis — catat manual dari tautan. "
               "Belum teruji.",
               [("Jadwal unlock (Tokenomist)", f"https://tokenomist.ai/{base.lower()}"),
                ("CryptoRank unlock", "https://cryptorank.io/token-unlock"),
                ("CoinMarketCal", "https://coinmarketcal.com/")])

    # 4. Kondisi koin
    A, pts = [], 0
    close, ema = _num(r.snapshot.get("close")), _num(r.snapshot.get("ema200"))
    if close and ema:
        up = close >= ema
        A.append(Answer("Tren besar (EMA200)?", f"{_pct((close / ema - 1) * 100)} dari EMA200 — "
                        + ("di atas (faktor teruji: IC +0,065)" if up else "di bawah, tren besar turun"),
                        "good" if up else "bad"))
        pts += 1 if up else -1
    rs = None
    if not is_btc:
        r30, b30 = _ret(df, 30), _ret(btc_df, 30)
        if r30 is not None and b30 is not None:
            rs = r30 - b30
            A.append(Answer("Lebih kuat dari BTC?", f"30 hari {_pct(r30)} vs BTC {_pct(b30)} ({_pct(rs)})",
                            "good" if rs > 0 else "bad" if rs < -10 else "neutral"))
            pts += 1 if rs > 0 else -1 if rs < -10 else 0
    if vf:
        dv = vf["dollar_vol"]
        A.append(Answer("Likuiditas?", f"rata-rata {usd(dv)} per hari", "bad" if dv < 5e6 else "good"))
        if dv < 5e6:
            pts -= 1
            risks.append(Risk("Likuiditas tipis", "Mudah keluar saat perlu?", f"volume ±{usd(dv)}/hari", "minor"))
    sup = supply or {}
    if sup.get("circ_pct") is not None or sup.get("fdv_mc") is not None:
        cp, fm = sup.get("circ_pct"), sup.get("fdv_mc")
        heavy = (cp is not None and cp < 50) or (fm is not None and fm > 2)
        A.append(Answer("Suplai beredar?", (f"{cp:.0f}% dari maksimum" if cp is not None else "—")
                        + (f" · FDV {fm:.1f}× market cap" if fm is not None else "") + " — "
                        + ("banyak token belum beredar, tekanan unlock ke depan" if heavy else "sebagian besar sudah "
                           "beredar"), "bad" if heavy else "good"))
        if heavy:
            pts -= 1
            risks.append(Risk("Suplai belum beredar", "Masih banyak token yang akan dilepas?",
                              (f"baru {cp:.0f}% beredar" if cp is not None else "") +
                              (f" · FDV {fm:.1f}× MC" if fm is not None else ""), "minor"))
    if fng is not None and not _fallback(fng) and _num(fng.value) is not None:
        fv = _num(fng.value)
        A.append(Answer("Fear & Greed?", f"{fv:.0f} — " + ("takut ekstrem (kontrarian: peluang)" if fv < 25 else
                                                          "serakah ekstrem (rawan koreksi)" if fv > 75 else "normal"),
                        "good" if fv < 25 else "bad" if fv > 75 else "neutral"))
        pts += 1 if fv < 25 else -1 if fv > 75 else 0
        if fv > 75:
            risks.append(Risk("Euforia", "Pasar terlalu serakah?", f"Fear & Greed {fv:.0f}", "minor"))
    score = 100 if pts >= 3 else 75 if pts == 2 else 50 if pts >= 0 else 0
    s4 = _step(M, "coin", score, _status(score), A,
               "EMA200 teruji sebagai faktor dalam Skor Kekuatan; sisanya belum teruji.",
               [("CoinGecko", f"https://www.coingecko.com/en/search?query={base}")])

    # 5. Risiko
    idx = (market or {}).get("index") or {}
    ic, ie = _num(idx.get("close")), _num(idx.get("ema200"))
    if ic and ie and ic < ie and not is_btc:
        risks.append(Risk("BTC lemah", "Pasar crypto (BTC) tren turun?", f"BTC {_pct((ic / ie - 1) * 100)} dari "
                          "EMA200 — altcoin biasanya ikut tertekan", "minor"))
    if close and ema and close < ema:
        risks.append(Risk("Teknikal", "Tren besar masih turun?", f"Harga {_pct((close / ema - 1) * 100)} dari EMA200",
                          "minor"))
    q = int(sc["quintile"]) if sc else None
    if q == 1:
        risks.append(Risk("Timing (teruji)", "Model teruji menilai koin ini tertinggal?",
                          f"Skor Kekuatan Q1 (#{sc['rank']}/{sc['n']})", "besar"))
    atr_pct, atr_avg = _num(r.snapshot.get("atr_pct")), _num(r.snapshot.get("atr_pct_avg"))
    if atr_pct and atr_avg and atr_pct > atr_avg * 1.5:
        risks.append(Risk("Gejolak tinggi", "Volatilitas jauh di atas biasa?",
                          f"ATR {atr_pct:.1f}% vs biasa {atr_avg:.1f}% — lot lebih kecil", "minor"))
    risks.append(Risk("Regulasi", "Ada aturan/larangan baru?", "Cek manual (berita)", "—"))
    s5, big = _redflag_step(M, risks)
    rep.steps = {"deriv": s1, "flow": s2, "catalyst": s3, "coin": s4, "redflag": s5}
    rep.risks = risks
    _scores_and_verdict(rep, "deriv", "catalyst", big, ("AKUMULASI BERTAHAP", "WATCHLIST — BUTUH KONFIRMASI",
                                                       "BELUM MENARIK"))
    if q == 1 and rep.verdict_kind != "crit":
        rep.verdict, rep.verdict_kind = "BELUM MENARIK", "crit"

    up = rep.upgrades
    if s1.score < 75:
        up.append("Funding mendingin / posisi long tidak lagi ramai")
    if s2.score < 75:
        up.append("Akun top & open interest naik bersama harga, stablecoin bertambah (uang besar masuk)")
    if s3.score < 75:
        up.append("Muncul katalis konkret (listing, upgrade, ETF) — cek kalender")
    if q is not None and q < 4:
        up.append("Skor Kekuatan (teruji) naik ke Q4/Q5")
    for k in big:
        up.append(f"Red flag hilang: {k.category.lower()}")

    rep.timing = {"sc": sc, "q": q}
    if sc:
        rep.timing_text = (f"Timing teruji (Skor Kekuatan): {sc['pct']:.0f} · peringkat {sc['rank']}/{sc['n']} · "
                           f"Q{q} — " + ("✅ Kandidat" if q >= 4 else "⚠️ hindari dulu" if q == 1 else
                                         "bukan prioritas"))
    rep.tags = [(f"Harga {usd(price)}", "neutral")]
    if rep.ytd is not None:
        rep.tags.append((f"{_pct(rep.ytd)} 30 hari", "good" if rep.ytd > 0 else "crit"))
    if sc:
        rep.tags.append((f"Skor Kekuatan Q{q} · {sc['pct']:.0f}", "good" if q >= 4 else "crit" if q == 1 else "neutral"))
    if not _fallback(deriv):
        rep.tags.append((f"Funding {(_num(deriv.details.get('funding_rate_pct')) or 0):+.3f}%", "neutral"))
    rep.metrics = {"Harga": usd(price), "30 hari": _pct(_ret(df, 30)), "90 hari": _pct(_ret(df, 90)),
                   "Vs BTC 30h": _pct(rs) if rs is not None else ("—" if not is_btc else "BTC"),
                   "Volume/hari": usd(vf.get("dollar_vol")) if vf else "—",
                   "Fear & Greed": f"{_num(fng.value):.0f}" if fng is not None and not _fallback(fng) and
                   _num(fng.value) is not None else "—"}
    p = r.trade_plan
    if rep.verdict_kind == "crit":
        rep.plan = "Belum ada rencana beli. Simpan ke watchlist bila ingin memantau sampai naik kelas."
    elif p is not None and p.direction == "LONG":
        size = "normal (risiko ±1% modal)" if rep.verdict_kind == "good" else "kecil dulu (risiko ±0,5% modal)"
        rep.plan = (f"Beli spot bertahap sekitar {usd(p.entry)}, stop loss {usd(p.stop_loss)} ({sl_atr:g}×ATR), "
                    f"evaluasi ±{hold_days} hari. Posisi {size}; hindari leverage tinggi.")
    elif atr := _num(r.snapshot.get("atr")):
        rep.plan = (f"Beli spot bertahap sekitar {usd(price)}, stop loss ±{usd(price - sl_atr * atr)} ({sl_atr:g}×ATR). "
                    "Posisi kecil dulu.")
    return rep


# =============================================================================
# FOREX & EMAS (SWING)
# =============================================================================

def _cb_side(snapshot: Any, ccy: str) -> Dict[str, Any]:
    """{rate, chg_bp, chg_date, next, p_cut} untuk mata uang; {} bila tidak ada."""
    key = CB_BY_CCY.get(ccy)
    if snapshot is None or key is None:
        return {}
    for ri in getattr(snapshot, "rates", []) or []:
        if ri.bank.key == key and ri.rate is not None:
            out = {"rate": ri.rate, "next": ri.next_meeting, "bank": ri.bank.name,
                   "consensus": (ri.consensus or {}).get("label")}
            if ri.last_change:
                out["chg_date"], out["chg_bp"] = ri.last_change
            if key == "FED" and getattr(snapshot, "fed_probs", None):
                fp = snapshot.fed_probs[0]
                out["p_cut"], out["p_hike"] = fp.p_cut, fp.p_hike
            return out
    return {}


def _cb_policy_dir(side: Dict[str, Any], today: date) -> int:
    """+1 cenderung naik/hawkish, −1 cenderung turun/dovish, 0 netral."""
    if not side:
        return 0
    p_cut, p_hike = side.get("p_cut"), side.get("p_hike")
    if p_cut is not None and p_hike is not None:
        if p_cut >= 0.5:
            return -1
        if p_hike >= 0.5:
            return 1
    bp, when = side.get("chg_bp"), side.get("chg_date")
    if bp and when:
        try:
            if (today - date.fromisoformat(str(when)[:10])).days <= 240:
                return 1 if bp > 0 else -1
        except ValueError:
            pass
    return 0


def _fx_steps(d: int, base: str, quote: str, pair: str, r: Any, retail: Any, cot: Any, dxy_align: Any,
              risk_status: Any, cb: Any, radar_events: List[Any], today: date
              ) -> Tuple[Dict[str, Step], List[Risk]]:
    M = FX_META
    risks: List[Risk] = []
    buy_word = f"{'beli' if d > 0 else 'jual'} {pair}"

    # 1. COT
    if _fallback(cot):
        s1 = no_data(_step(M, "cot", 0, "Butuh konfirmasi", [Answer("Posisi hedge fund?", "Data COT tidak tersedia.",
                                                             "missing")], "Tidak dinilai (bobot dibagi ke faktor lain).",
                           [("CFTC COT", "https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm")]))
    else:
        dt = cot.details
        b = cot.bias * d
        A = [Answer(f"Hedge fund di {base}?", f"net {dt.get('base_net_pct')}% dari open interest"
                    if dt.get("base_net_pct") is not None else "tidak ada kontrak CFTC", "neutral"),
             Answer(f"Hedge fund di {quote}?", f"net {dt.get('quote_net_pct')}% dari open interest"
                    if dt.get("quote_net_pct") is not None else "tidak ada kontrak CFTC", "neutral"),
             Answer(f"Mendukung {buy_word}?", ("Ya, dana besar condong ke arah ini" if b > 0.25 else
                                              "Berlawanan — dana besar condong ke arah sebaliknya" if b < -0.25 else
                                              "Netral / campur") + f" (laporan {dt.get('report_date') or '—'})",
                    "good" if b > 0.25 else "bad" if b < -0.25 else "neutral")]
        score = 100 if b > 0.5 else 75 if b > 0.25 else 50 if b >= -0.25 else 0
        if b < -0.25:
            risks.append(Risk("Institusi berlawanan", "COT berlawanan dengan arah?", "Hedge fund condong ke arah "
                              "sebaliknya", "minor"))
        s1 = _step(M, "cot", score, _status(score), A, "Data mingguan (posisi Selasa, rilis Jumat). Belum teruji.",
                   [("CFTC COT", "https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm")])

    # 2. Bank sentral
    sb, sq = _cb_side(cb, base), _cb_side(cb, quote)
    A = []
    if not sb and not sq:
        s2 = no_data(_step(M, "cb", 0, "Butuh konfirmasi", [Answer("Suku bunga", "Data bank sentral tidak tersedia.",
                                                                    "missing")]))
    else:
        pb, pq = _cb_policy_dir(sb, today), _cb_policy_dir(sq, today)
        if base == "XAU":
            pb = 0
        for ccy, side, pol in ((base, sb, pb), (quote, sq, pq)):
            if side:
                last = (f"; terakhir {'naik' if side['chg_bp'] > 0 else 'turun'} {abs(side['chg_bp']):.0f} bp "
                        f"({str(side['chg_date'])[:10]})" if side.get("chg_bp") else "")
                pc = f"; peluang turun rapat berikut {side['p_cut'] * 100:.0f}%" if side.get("p_cut") is not None else ""
                A.append(Answer(f"{side['bank']} ({ccy})?", f"bunga {side['rate']:.2f}%{last}{pc} → arah "
                                + {1: "ketat (hawkish)", -1: "longgar (dovish)", 0: "tahan"}[pol],
                                "neutral"))
        diff = (sb.get("rate", 0) - sq.get("rate", 0)) if sb and sq else None
        if diff is not None:
            A.append(Answer("Selisih bunga?", f"{base} − {quote} = {diff:+.2f}% → "
                            + (f"{base} lebih menarik disimpan" if diff > 0 else f"{quote} lebih menarik disimpan"),
                            "good" if diff * d > 0 else "bad"))
        dir_fav = (pb - pq) * d                      # kebijakan relatif
        if base == "XAU":
            dir_fav = (-pq) * d                     # emas naik saat Fed melonggar
        carry = (1 if diff * d > 0 else -1) if diff not in (None, 0) else 0
        votes = dir_fav + 0.5 * carry
        A.append(Answer(f"Mendukung {buy_word}?", "Ya" if votes > 0.4 else "Berlawanan" if votes < -0.6 else
                        "Campur (selisih bunga & arah kebijakan tidak searah)" if dir_fav * carry < 0 else "Netral",
                        "good" if votes > 0.4 else "bad" if votes < -0.6 else "neutral"))
        score = 100 if votes >= 1.4 else 75 if votes > 0.4 else 50 if votes >= -0.6 else 0
        nxt = [s.get("next") for s in (sb, sq) if s.get("next")]
        if nxt:
            A.append(Answer("Rapat berikutnya?", ", ".join(str(n)[:10] for n in nxt), "neutral"))
        s2 = _step(M, "cb", score, _status(score), A, "Arah kebijakan dari perubahan terakhir (≤8 bulan) & peluang "
                   "pasar (Fed). Belum teruji.")

    # 3. DXY & risiko global
    A, votes, n = [], 0.0, 0
    if dxy_align is not None and not _fallback(dxy_align):
        b = dxy_align.bias * d
        A.append(Answer("Arah dolar (DXY)?", ("DXY di atas EMA50 (dolar kuat)" if dxy_align.details.get(
            "dxy_above_ema50") else "DXY di bawah EMA50 (dolar lemah)") + (" → mendukung" if b > 0 else
                                                                            " → berlawanan"),
                        "good" if b > 0 else "bad"))
        votes += 1 if b > 0 else -1
        n += 1
    rs = str(getattr(risk_status, "signal", "") or "").replace("-", "_")
    if rs in ("RISK_ON", "RISK_OFF"):
        tilt = (RISK_ON_CCY.get(base, 0) - RISK_ON_CCY.get(quote, 0)) * (1 if rs == "RISK_ON" else -1) * d
        A.append(Answer("Suasana risiko global?", ("risk-on (berani ambil risiko)" if rs == "RISK_ON" else
                                                  "risk-off (cari aman)") + (" → mendukung" if tilt > 0.2 else
                                                                             " → berlawanan" if tilt < -0.2 else
                                                                             " → netral untuk pair ini"),
                        "good" if tilt > 0.2 else "bad" if tilt < -0.2 else "neutral"))
        votes += 1 if tilt > 0.2 else -1 if tilt < -0.2 else 0
        n += 1
    elif rs:
        A.append(Answer("Suasana risiko global?", "netral", "neutral"))
    if not A:
        s3 = no_data(_step(M, "macro", 0, "Butuh konfirmasi", [Answer("DXY & risiko", "Data tidak tersedia.", "missing")]))
    else:
        score = 100 if votes >= 2 else 75 if votes >= 1 else 50 if votes >= 0 else 0
        s3 = _step(M, "macro", score, _status(score), A, "Belum teruji.")

    # 4. Retail
    if _fallback(retail):
        s4 = no_data(_step(M, "retail", 0, "Butuh konfirmasi",
                   [Answer("Posisi ritel?", "Data Myfxbook tidak tersedia.", "missing")],
                   "Tidak dinilai (bobot dibagi ke faktor lain).",
                   [("Myfxbook outlook", "https://www.myfxbook.com/community/outlook")]))
    else:
        lp = _num(retail.details.get("long_pct")) or 50.0
        b = retail.bias * d
        A = [Answer("Posisi ritel?", f"{lp:.0f}% beli · {100 - lp:.0f}% jual", "neutral"),
             Answer(f"Kerumunan berlawanan dengan {buy_word}?",
                    ("Ya — ritel ramai di sisi sebaliknya (bagus, kontrarian)" if b > 0.25 else
                     "Tidak — ritel ramai di sisi yang sama (rawan)" if b < -0.25 else "Seimbang"),
                    "good" if b > 0.25 else "bad" if b < -0.25 else "neutral")]
        score = 100 if b >= 0.75 else 75 if b > 0.25 else 50 if b >= -0.25 else 0
        if b < -0.5:
            risks.append(Risk("Ikut kerumunan", "Arah sama dengan mayoritas ritel?",
                              f"{max(lp, 100 - lp):.0f}% ritel di sisi yang sama", "minor"))
        s4 = _step(M, "retail", score, _status(score), A, "Kontrarian: >65–70% ritel di satu sisi sering jadi bahan "
                   "bakar arah sebaliknya. Belum teruji.",
                   [("Myfxbook outlook", "https://www.myfxbook.com/community/outlook")])

    # 5. Risiko
    for ev in radar_events[:3]:
        risks.append(Risk("Rilis besar <24 jam", "Ada berita berdampak tinggi segera?", ev, "minor"))
    close, ema = _num(r.snapshot.get("close")), _num(r.snapshot.get("ema200"))
    if close and ema and (close - ema) * d < 0:
        risks.append(Risk("Teknikal berlawanan", "Tren besar (EMA200) berlawanan arah?",
                          f"Harga {_pct((close / ema - 1) * 100, 1)} dari EMA200", "minor"))
    atr_pct, atr_avg = _num(r.snapshot.get("atr_pct")), _num(r.snapshot.get("atr_pct_avg"))
    if atr_pct and atr_avg and atr_pct > atr_avg * 1.5:
        risks.append(Risk("Gejolak tinggi", "Volatilitas jauh di atas biasa?", f"ATR {atr_pct:.2f}% vs biasa "
                          f"{atr_avg:.2f}%", "minor"))
    risks.append(Risk("Intervensi/geopolitik", "Ada intervensi bank sentral atau konflik?", "Cek manual (berita)", "—"))
    s5, _big = _redflag_step(M, risks)
    return {"cot": s1, "cb": s2, "macro": s3, "retail": s4, "redflag": s5}, risks


def build_fx_report(r: Any, retail: Any, cot: Any, dxy_align: Any, risk_status: Any, cb: Any,
                    radar_events: List[str], tech_counts: Dict[int, Tuple[int, int]],
                    today: Optional[date] = None, sl_atr: float = 1.5) -> StockReport:
    """Swing forex: hitung arah beli & jual, pilih yang skornya lebih tinggi."""
    today = today or date.today()
    pair = r.display.replace("/", "").replace("=X", "")
    base, quote = pair[:3], pair[3:6]
    price = _num(r.snapshot.get("close"))
    best = None
    for d in (1, -1):
        steps, risks = _fx_steps(d, base, quote, pair, r, retail, cot, dxy_align, risk_status, cb, radar_events, today)
        tot = sum(s.points for s in steps.values())
        if best is None or tot > best[0] + 1e-9:
            best = (tot, d, steps, risks)
    _tot, d, steps, risks = best
    word = "BELI" if d > 0 else "JUAL"
    rep = StockReport(ticker=r.ticker, code=pair, name=f"{base}/{quote}", sector="Forex" if base != "XAU" else "Emas",
                      price=price, ytd=None, asset_class="FOREX", order=FX_ORDER,
                      score_title=f"Grade alasan swing — arah {word} {pair}",
                      score_sub="COT & bank sentral paling berat · 75+ setup siap · 45–74 watchlist · belum teruji")
    rep.steps, rep.risks = steps, risks
    big = [k for k in risks if k.level == "besar"]
    _scores_and_verdict(rep, "cot", "cb", big, (f"SETUP SWING {word} SIAP", "WATCHLIST — BUTUH KONFIRMASI",
                                                "BELUM ADA SETUP"))
    plus, minus = tech_counts.get(d, (0, 0))
    rep.timing = {"direction": f"{'▲ Beli' if d > 0 else '▼ Jual'}", "d": d}
    rep.timing_text = (f"Teknikal (belum teruji) untuk arah {word.lower()}: {plus} faktor mendukung, {minus} menentang"
                       + (" — timing searah" if plus > minus else " — tunggu teknikal searah" if minus > plus else ""))
    up = rep.upgrades
    labels = {"cot": "COT minggu depan bergeser searah", "cb": "Bank sentral memberi sinyal searah (rapat/pidato)",
              "macro": "DXY / suasana risiko berbalik searah", "retail": "Ritel makin ramai di sisi sebaliknya"}
    for k, txt in labels.items():
        if steps[k].score < 75:
            up.append(txt)
    if minus > plus:
        up.append("Teknikal berbalik searah (harga vs MA, momentum)")
    rep.tags = [(f"Arah dinilai: {word}", "good" if d > 0 else "crit"), (f"Harga {fx_price(price, pair)}", "neutral")]
    pip = 0.01 if ("JPY" in pair or base == "XAU") else 0.0001
    atr = _num(r.snapshot.get("atr"))
    rep.metrics = {"Harga": fx_price(price, pair), "Arah": f"{'▲ Beli' if d > 0 else '▼ Jual'}",
                   "ATR harian": f"{atr / pip:,.0f} pip" if atr else "—",
                   "Retail beli": f"{_num(retail.details.get('long_pct')):.0f}%" if not _fallback(retail) else "—",
                   "COT": str(getattr(cot, "signal", "—")).replace("FUNDS_FAVOR_", "condong ").replace("_", " ")
                   if not _fallback(cot) else "—",
                   "Rilis <24 jam": str(len(radar_events))}
    if rep.verdict_kind == "crit":
        rep.plan = "Belum ada rencana. Simpan ke watchlist, atau pakai mode Cepat saat ada rilis berita."
    elif atr and price:
        sl = price - d * sl_atr * atr
        rep.plan = (f"{word.title()} di sekitar {fx_price(price, pair)}, stop loss {fx_price(sl, pair)} "
                    f"({sl_atr:g}×ATR ≈ {sl_atr * atr / pip:,.0f} pip). Swing beberapa hari–minggu; risiko ±0,5% "
                    "modal karena belum teruji. Hindari masuk tepat sebelum rilis besar.")
    return rep