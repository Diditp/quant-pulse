"""
QuantPulse · news_lab.py
========================
Uji historis Forex News Radar: apakah arah yang dihitung engine dari berita benar-benar diikuti
pergerakan mata uang sesudahnya — dan apakah "peluang" yang ditampilkan sesuai kenyataan?

Jalankan di PC (Python yang sama dengan Streamlit, mis. .\\venv\\Scripts\\python):
    python news_lab.py RUN        → unduh riwayat (sekali, lalu tersimpan) + uji + ringkasan
    python news_lab.py XAU        → uji emas: USD kuat → emas turun?
    python news_lab.py PAIRS      → ringkasan per pair untuk aplikasi (setelah RUN & XAU)
    python news_lab.py PROBE      → diagnosa sumber data

Sumber
------
* Riwayat event: Investing.com — halaman event (nama, mata uang, tingkat dampak) + data grafik
  `sbcharts.investing.com/events_charts/us/{id}.json` (aktual, perkiraan, revisi sejak ±2008).
  Angka rilis PERTAMA = field `revised` bila ada (field `actual` sudah berisi angka hasil revisi).
* Harga: Yahoo Finance — harian (sejak ±2003) & per jam (±730 hari) untuk 7 pair utama vs USD.

Aturan (DITETAPKAN SEBELUM tes, lihat claude/progress-notes.md)
-------------------------------------------------------------
Sinyal = `forex_news_engine.score_event` apa adanya (tanpa disetel). Hanya sinyal non-netral (|bias| > 0,05).
Return mata uang c terhadap USD: XXXUSD → return pair; USDXXX → −return pair; event USD → rata-rata
−(return 7 mata uang lain vs USD). Return bertanda = tanda(bias) × return mata uang.
  A. Reaksi (per jam): open bar jam rilis → close bar itu (±30–60 menit). Cek logika, tidak bisa ditradingkan.
  B. Bisa ditradingkan (harian): close harian pertama SESUDAH rilis → +1 & +5 hari bursa
     (close Yahoo FX berlabel D ≈ 23:00–00:00 UTC menjelang D, diperiksa terhadap data per jam).
  B2. (per jam): masuk close bar jam rilis +1 bar → +24 jam.
  C. Pra-rilis (perkiraan vs sebelumnya): close terakhir sebelum rilis → close pertama sesudah rilis.
LOLOS bila batas bawah CI 95% hit-rate > 50% DAN batas bawah CI rata-rata return bertanda > 0
(bootstrap per tanggal rilis), serta kalibrasi: kelompok "peluang" lebih tinggi → hit-rate lebih tinggi.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
PROBE_DIR = CACHE_DIR / "news_probe"
LAB_DIR = CACHE_DIR / "news_lab"
REPORT_FILE = CACHE_DIR / "news_lab.json"

MAJORS = ("EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD")
PAIR_OF = {"EUR": ("EURUSD=X", 1), "GBP": ("GBPUSD=X", 1), "AUD": ("AUDUSD=X", 1), "NZD": ("NZDUSD=X", 1),
           "JPY": ("JPY=X", -1), "CAD": ("CAD=X", -1), "CHF": ("CHF=X", -1)}   # (ticker Yahoo, arah vs USD)
SIG_MIN = 0.05
N_BOOT = 2000
SEED = 7

# Kandidat event (id Investing → slug perkiraan). Diverifikasi lewat halaman event: id, mata uang, nama.
CANDIDATES: Dict[int, str] = {
    # USD
    227: "nonfarm-payrolls", 300: "unemployment-rate", 8: "average-hourly-earnings", 1: "adp-nonfarm-employment-change",
    294: "initial-jobless-claims", 69: "cpi", 733: "cpi", 56: "core-cpi", 736: "core-cpi", 61: "core-pce-price-index",
    238: "ppi", 62: "core-ppi", 256: "retail-sales", 63: "core-retail-sales", 173: "ism-manufacturing-pmi",
    176: "ism-non-manufacturing-pmi", 375: "gdp", 168: "interest-rate-decision",
    # EUR
    68: "cpi", 316: "core-cpi", 164: "interest-rate-decision",
    # GBP
    67: "cpi", 170: "interest-rate-decision",
    # JPY
    165: "interest-rate-decision",
    # CAD
    95: "employment-change", 301: "unemployment-rate", 166: "interest-rate-decision", 741: "cpi",
    # AUD
    171: "interest-rate-decision",
    # NZD
    167: "interest-rate-decision",
    # CHF
    169: "interest-rate-decision",
}


# =============================================================================
# UNDUH
# =============================================================================

def _session():
    from curl_cffi import requests as creq
    return creq


def _get(url: str, **kw) -> Any:
    creq = _session()
    for attempt in range(3):
        try:
            r = creq.get(url, impersonate="chrome", timeout=30, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 429):
                time.sleep(4 * (attempt + 1))
                continue
            return r
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return None


_NEXT_RE = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)


def fetch_event_meta(eid: int, slug: str) -> Optional[Dict[str, Any]]:
    for s in (f"{slug}-{eid}", f"event-{eid}"):
        r = _get(f"https://www.investing.com/economic-calendar/{s}")
        if r is None or r.status_code != 200:
            continue
        m = _NEXT_RE.search(r.text)
        if not m:
            continue
        try:
            ev = json.loads(m.group(1))["props"]["pageProps"]["state"]["economicCalendarEventStore"]["event"]
        except (KeyError, ValueError, TypeError):
            continue
        if int(ev.get("event_id", -1)) == eid:
            return {"id": eid, "name": ev.get("long_name") or ev.get("short_name"),
                    "short": ev.get("short_name"), "currency": ev.get("currency"),
                    "importance": ev.get("importance"), "category": ev.get("category")}
        time.sleep(1)
    return None


def fetch_event_history(eid: int) -> List[Dict[str, Any]]:
    r = _get(f"https://sbcharts.investing.com/events_charts/us/{eid}.json")
    if r is None or r.status_code != 200:
        return []
    try:
        return list(r.json().get("attr") or [])
    except ValueError:
        return []


def download_events(force: bool = False, log=print) -> Tuple[List[Dict[str, Any]], List[str]]:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    meta_file = LAB_DIR / "events_meta.json"
    metas: Dict[str, Any] = {}
    if meta_file.exists() and not force:
        metas = json.loads(meta_file.read_text(encoding="utf-8"))
    notes: List[str] = []
    for eid, slug in CANDIDATES.items():
        key = str(eid)
        if key not in metas:
            meta = fetch_event_meta(eid, slug)
            metas[key] = meta or {"id": eid, "failed": True}
            time.sleep(1)
        meta = metas[key]
        if meta.get("failed"):
            notes.append(f"id {eid}: halaman event tidak terverifikasi — dilewati")
            continue
        hist_file = LAB_DIR / f"event_{eid}.json"
        if force or not hist_file.exists():
            hist = fetch_event_history(eid)
            hist_file.write_text(json.dumps(hist), encoding="utf-8")
            time.sleep(1)
        log(f"  {meta['currency']} {meta['name']} (id {eid}, {meta.get('importance')})")
    meta_file.write_text(json.dumps(metas, indent=1, ensure_ascii=False), encoding="utf-8")
    out = []
    for key, meta in metas.items():
        if meta.get("failed") or meta.get("currency") not in ("USD",) + MAJORS:
            continue
        hist = json.loads((LAB_DIR / f"event_{key}.json").read_text(encoding="utf-8"))
        out.append({"meta": meta, "hist": hist})
    return out, notes


def download_prices(force: bool = False) -> Dict[str, Dict[str, pd.Series]]:
    import yfinance as yf
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Dict[str, pd.Series]] = {"1d": {}, "1h": {}}
    for ccy, (tkr, _) in PAIR_OF.items():
        for iv, period in (("1d", "max"), ("1h", "730d")):
            f = LAB_DIR / f"px_{ccy}_{iv}.pkl"
            fresh = f.exists() and time.time() - f.stat().st_mtime < 86400
            if fresh and not force:
                df = pd.read_pickle(f)
            else:
                df = yf.download(tkr, period=period, interval=iv, progress=False, auto_adjust=False)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df[["Open", "Close"]].dropna()
                df.to_pickle(f)
            idx = pd.to_datetime(df.index)
            if iv == "1d":     # label bar harian = tanggal bursa (zona London) → pakai tanggalnya saja
                idx = pd.DatetimeIndex(pd.to_datetime([d.date() for d in idx])).tz_localize("UTC")
            else:
                idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
            df.index = idx
            df = df[~df.index.duplicated(keep="last")].sort_index()
            out[iv][ccy] = df
    return out


# =============================================================================
# SINYAL ENGINE
# =============================================================================

def _title(meta: Dict[str, Any]) -> str:
    t = str(meta.get("name") or meta.get("short") or "")
    return t.replace("(MoM)", "m/m").replace("(YoY)", "y/y").replace("(QoQ)", "q/q")


def _fmt(v: Any, unit: str) -> str:
    return "" if v is None else f"{v}{unit}"


def _unit(rec: Dict[str, Any]) -> str:
    s = str(rec.get("actual_formatted") or rec.get("forecast_formatted") or "")
    m = re.search(r"([%KMBT])\s*$", s)
    return m.group(1) if m else ""


def build_signals(events: List[Dict[str, Any]]) -> pd.DataFrame:
    import forex_news_engine as fne
    rows = []
    for ev in events:
        meta = ev["meta"]
        title = _title(meta)
        hist = sorted(ev["hist"], key=lambda r: r["timestamp"])
        prev_first: Optional[float] = None
        for rec in hist:
            first = rec["revised"] if rec.get("revised") is not None else rec.get("actual")
            fc = rec.get("forecast")
            ts = datetime.fromtimestamp(rec["timestamp"] / 1000, tz=timezone.utc)
            unit = _unit(rec)
            if fc is not None and first is not None:
                base = dict(event_id=f"{meta['id']}|{ts.isoformat()}", title=title, currency=meta["currency"],
                            time_utc=ts, impact="High")
                rule = fne.classify_event(title)
                common = dict(category=rule.category, key_tag=rule.key_tag, polarity=rule.polarity,
                              importance=rule.importance)
                post = fne.score_event(fne.EconomicEvent(
                    **base, forecast_raw=_fmt(fc, unit), previous_raw=_fmt(prev_first, unit),
                    actual_raw=_fmt(first, unit), **common), ts + timedelta(minutes=1))
                pre = fne.score_event(fne.EconomicEvent(
                    **base, forecast_raw=_fmt(fc, unit), previous_raw=_fmt(prev_first, unit),
                    actual_raw="", **common), ts - timedelta(days=1))
                rows.append({"time": ts, "currency": meta["currency"], "event": meta["name"], "tag": rule.key_tag,
                             "eid": meta["id"], "bias_post": post.bias, "prob_post": post.strong_probability,
                             "bias_pre": pre.bias if pre.basis.value == "FORECAST vs PREVIOUS" else 0.0,
                             "prob_pre": pre.strong_probability})
            prev_first = first if first is not None else prev_first
    return pd.DataFrame(rows)


# =============================================================================
# RETURN MATA UANG
# =============================================================================

def _ccy_ret(px: Dict[str, pd.DataFrame], ccy: str, t0: pd.Timestamp, t1: pd.Timestamp,
             p0: str = "Close", p1: str = "Close", exact_bar: bool = False) -> Optional[float]:
    """Return mata uang `ccy` vs USD (%) antara bar pertama ≥ t0 dan bar pertama ≥ t1. USD = −rata-rata 7 lainnya."""
    if ccy == "USD":
        vals = [_ccy_ret(px, c, t0, t1, p0, p1, exact_bar) for c in MAJORS]
        vals = [v for v in vals if v is not None]
        return -float(np.mean(vals)) if len(vals) >= 5 else None
    df = px.get(ccy)
    if df is None or df.empty:
        return None
    i0 = df.index.searchsorted(t0)
    i1 = df.index.searchsorted(t1)
    if i0 >= len(df) or i1 >= len(df) or i1 < i0:
        return None
    if exact_bar and abs((df.index[i0] - t0).total_seconds()) > 3600:
        return None
    a, b = float(df[p0].iloc[i0]), float(df[p1].iloc[i1])
    if a <= 0 or b <= 0:
        return None
    return (b / a - 1) * 100 * PAIR_OF[ccy][1]


def _day_index(df: pd.DataFrame, ts: pd.Timestamp) -> int:
    """Indeks close harian PERTAMA SESUDAH rilis.

    Diperiksa terhadap data per jam (korelasi tertinggi): close bar harian Yahoo FX berlabel tanggal D ≈ harga
    pukul ±23:00–00:00 UTC menjelang D — jadi close "D" terjadi SEBELUM rilis siang hari D. Close pertama sesudah
    rilis = label tanggal D+1.
    """
    return int(df.index.searchsorted(ts, side="right"))


def measure(sig: pd.DataFrame, px: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    d1, h1 = px["1d"], px["1h"]
    ref = d1["EUR"]
    h_ref = h1["EUR"]
    h_start = h_ref.index.min() if not h_ref.empty else None
    out = []
    for r in sig.itertuples():
        ts = pd.Timestamp(r.time)
        rec = {"time": ts, "currency": r.currency, "tag": r.tag, "event": r.event,
               "bias_post": r.bias_post, "prob_post": r.prob_post, "bias_pre": r.bias_pre, "prob_pre": r.prob_pre}
        i = _day_index(ref, ts)
        # Hanya rilis 02:00–21:00 UTC agar close sebelum/sesudah rilis jelas terpisah
        if 2 <= ts.hour <= 21 and 1 <= i and i + 5 < len(ref):
            d_before, d0, d_1, d_5 = ref.index[i - 1], ref.index[i], ref.index[i + 1], ref.index[i + 5]
            rec["B_1d"] = _ccy_ret(d1, r.currency, d0, d_1)        # masuk close pertama SESUDAH rilis
            rec["B_5d"] = _ccy_ret(d1, r.currency, d0, d_5)
            rec["C_pre"] = _ccy_ret(d1, r.currency, d_before, d0)  # posisi diambil sebelum rilis, menembus rilis
        if h_start is not None and ts >= h_start + pd.Timedelta(hours=2):
            bar = ts.floor("h")
            rec["A_1h"] = _ccy_ret(h1, r.currency, bar, bar, "Open", "Close", exact_bar=True)
            rec["B2_24h"] = _ccy_ret(h1, r.currency, bar + pd.Timedelta(hours=1),
                                     bar + pd.Timedelta(hours=25), exact_bar=True)
        out.append(rec)
    return pd.DataFrame(out)


# =============================================================================
# STATISTIK
# =============================================================================

def _boot(df: pd.DataFrame, col: str) -> Tuple[float, float, float, float]:
    """Hit-rate & rata-rata return bertanda + CI 95% bootstrap per tanggal rilis."""
    g = df.groupby(df["time"].dt.date)
    hits = g["_hit"].agg(["sum", "count"]).to_numpy(float)
    rets = g[col].sum().to_numpy(float)
    cnt = hits[:, 1]
    rng = np.random.default_rng(SEED)
    k = len(hits)
    idx = rng.integers(0, k, size=(N_BOOT, k))
    hr = hits[idx, 0].sum(1) / cnt[idx].sum(1)
    mr = rets[idx].sum(1) / cnt[idx].sum(1)
    return (float(np.percentile(hr, 2.5)), float(np.percentile(hr, 97.5)),
            float(np.percentile(mr, 2.5)), float(np.percentile(mr, 97.5)))


def evaluate(m: pd.DataFrame, horizon: str, bias_col: str, prob_col: str) -> Dict[str, Any]:
    df = m[[horizon, bias_col, prob_col, "time", "tag", "currency"]].dropna()
    df = df[df[bias_col].abs() > SIG_MIN].copy()
    if len(df) < 30:
        return {"horizon": horizon, "n": int(len(df)), "verdict": "DATA KURANG"}
    df["_sret"] = np.sign(df[bias_col]) * df[horizon]
    df["_hit"] = (df["_sret"] > 0).astype(float)
    hr_lo, hr_hi, mr_lo, mr_hi = _boot(df.assign(**{horizon: df["_sret"]}), horizon)
    shown = np.where(df[bias_col] > 0, df[prob_col], 100 - df[prob_col])   # peluang arah yang ditampilkan
    bins = [50, 60, 70, 80, 101]
    cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (shown >= lo) & (shown < hi)
        if sel.sum() >= 10:
            cal.append({"label": f"{lo}–{min(hi, 100)}%", "n": int(sel.sum()),
                        "shown": round(float(shown[sel].mean()), 1),
                        "hit": round(float(df["_hit"][sel].mean() * 100), 1),
                        "mean_ret": round(float(df["_sret"][sel].mean()), 3)})
    monotone = len(cal) >= 2 and all(b["hit"] >= a["hit"] - 1.0 for a, b in zip(cal, cal[1:]))
    passed = hr_lo > 0.5 and mr_lo > 0
    by_tag = (df.groupby("tag").agg(n=("_hit", "size"), hit=("_hit", "mean"), mean_ret=("_sret", "mean"))
              .reset_index().sort_values("n", ascending=False))
    by_tag["hit"] = (by_tag["hit"] * 100).round(1)
    by_tag["mean_ret"] = by_tag["mean_ret"].round(3)
    return {
        "horizon": horizon, "n": int(len(df)), "n_dates": int(df["time"].dt.date.nunique()),
        "from": str(df["time"].min().date()), "to": str(df["time"].max().date()),
        "hit": round(float(df["_hit"].mean() * 100), 1), "hit_ci": [round(hr_lo * 100, 1), round(hr_hi * 100, 1)],
        "mean_ret": round(float(df["_sret"].mean()), 3), "mean_ci": [round(mr_lo, 3), round(mr_hi, 3)],
        "calibration": cal, "calibration_ok": bool(monotone),
        "verdict": "LOLOS" if passed and monotone else ("ARAH SAJA (kalibrasi gagal)" if passed else "TIDAK LOLOS"),
        "by_tag": by_tag.to_dict("records"),
    }


TESTS = (
    ("A_1h", "bias_post", "prob_post", "A · Reaksi ±1 jam setelah rilis (aktual vs perkiraan) — cek logika"),
    ("B2_24h", "bias_post", "prob_post", "B2 · Masuk 1 jam setelah rilis → +24 jam"),
    ("B_1d", "bias_post", "prob_post", "B · Masuk close harian pertama sesudah rilis → +1 hari"),
    ("B_5d", "bias_post", "prob_post", "B · Masuk close harian pertama sesudah rilis → +5 hari"),
    ("C_pre", "bias_pre", "prob_pre", "C · Pra-rilis (perkiraan vs sebelumnya): close sebelum rilis → close sesudah rilis"),
)


def run(force: bool = False, log=print) -> Dict[str, Any]:
    log("1/4 Riwayat event (Investing.com)…")
    events, notes = download_events(force, log)
    log("2/4 Harga (Yahoo Finance)…")
    px = download_prices(force)
    log("3/4 Sinyal engine…")
    sig = build_signals(events)
    log(f"    {len(sig)} rilis dengan perkiraan")
    log("4/4 Mengukur & menguji…")
    m = measure(sig, px)
    results = [dict(evaluate(m, h, b, p), title=t) for h, b, p, t in TESTS]
    report = {"generated": datetime.now(timezone.utc).isoformat(), "notes": notes,
              "events": sorted({f"{e['meta']['currency']} {e['meta']['name']}" for e in events}),
              "n_releases": int(len(sig)), "results": results}
    REPORT_FILE.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    m.to_csv(LAB_DIR / "measurements.csv", index=False)
    return report


def print_report(rep: Dict[str, Any]) -> None:
    print(f"\n=== NEWS LAB · {rep['n_releases']} rilis · {len(rep['events'])} jenis event ===")
    for n in rep["notes"]:
        print("  ⚠", n)
    for r in rep["results"]:
        print(f"\n{r['title']}")
        if r.get("verdict") == "DATA KURANG":
            print(f"  data kurang (n={r['n']})")
            continue
        print(f"  {r['from']} → {r['to']} · n={r['n']} ({r['n_dates']} tanggal)")
        print(f"  arah benar {r['hit']}%  CI {r['hit_ci'][0]}–{r['hit_ci'][1]}% · "
              f"rata-rata searah {r['mean_ret']:+.3f}%  CI {r['mean_ci'][0]:+.3f}…{r['mean_ci'][1]:+.3f}")
        for c in r["calibration"]:
            print(f"    tampil {c['label']:<8} n={c['n']:<5} rata2 tampil {c['shown']:>5}% → kenyataan {c['hit']:>5}%")
        print(f"  → {r['verdict']}")



# =============================================================================
# EMAS (XAU/USD): "USD kuat → emas turun?"
# =============================================================================

XAU_TICKER = "GC=F"          # emas futures COMEX (Yahoo tidak punya XAUUSD spot yang andal)
XAU_REPORT = CACHE_DIR / "news_lab_xau.json"


def _load_px(name: str, ticker: str, force: bool = False) -> Dict[str, pd.DataFrame]:
    import yfinance as yf
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, pd.DataFrame] = {}
    for iv, period in (("1d", "max"), ("1h", "730d")):
        f = LAB_DIR / f"px_{name}_{iv}.pkl"
        if f.exists() and not force and time.time() - f.stat().st_mtime < 86400:
            df = pd.read_pickle(f)
        else:
            df = yf.download(ticker, period=period, interval=iv, progress=False, auto_adjust=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "Close"]].dropna()
            df.to_pickle(f)
        idx = pd.to_datetime(df.index)
        if iv == "1d":
            idx = pd.DatetimeIndex(pd.to_datetime([d.date() for d in idx])).tz_localize("UTC")
        else:
            idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        df.index = idx
        out[iv] = df[~df.index.duplicated(keep="last")].sort_index()
    return out


def daily_close_offset(daily: pd.DataFrame, hourly: pd.DataFrame) -> Tuple[int, float]:
    """Jam (relatif 00:00 UTC tanggal label) saat close harian sebenarnya terjadi — dicari dari korelasi
    return harian vs return yang diambil dari data per jam pada berbagai jam."""
    d = daily[daily.index >= hourly.index.min() + pd.Timedelta(days=3)]
    rd = np.log(d["Close"]).diff()
    hc = hourly["Close"]
    best = (0, -1.0)
    for off in range(-36, 37):
        pos = hc.index.searchsorted(d.index + pd.Timedelta(hours=off), side="right") - 1
        vals = pd.Series(hc.to_numpy()[np.clip(pos, 0, len(hc) - 1)], index=d.index)
        c = pd.concat([rd, np.log(vals).diff()], axis=1).dropna().corr().iloc[0, 1]
        if np.isfinite(c) and c > best[1]:
            best = (off, float(c))
    return best


def measure_xau(sig: pd.DataFrame, px: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    d1, h1 = px["1d"], px["1h"]
    off, corr = daily_close_offset(d1, h1)
    close_t = d1.index + pd.Timedelta(hours=off)          # waktu close harian sebenarnya (UTC)
    closes = d1["Close"].to_numpy(float)
    rows = []
    usd = sig[sig["currency"] == "USD"]
    for r in usd.itertuples():
        ts = pd.Timestamp(r.time)
        # sinyal untuk EMAS = kebalikan sinyal USD (USD kuat → emas turun)
        rec = {"time": ts, "currency": "XAU", "tag": r.tag, "event": r.event,
               "bias_post": -r.bias_post, "prob_post": 100 - r.prob_post,
               "bias_pre": -r.bias_pre, "prob_pre": 100 - r.prob_pre}
        i = int(close_t.searchsorted(ts, side="right"))      # close pertama SESUDAH rilis
        if 1 <= i and i + 5 < len(closes):
            rec["B_1d"] = (closes[i + 1] / closes[i] - 1) * 100
            rec["B_5d"] = (closes[i + 5] / closes[i] - 1) * 100
            rec["C_pre"] = (closes[i] / closes[i - 1] - 1) * 100   # close sebelum → sesudah rilis
        if not h1.empty and ts >= h1.index.min() + pd.Timedelta(hours=2):
            bar = ts.floor("h")
            j = h1.index.searchsorted(bar)
            if j < len(h1) and h1.index[j] == bar:
                o, c = float(h1["Open"].iloc[j]), float(h1["Close"].iloc[j])
                rec["A_1h"] = (c / o - 1) * 100                       # reaksi bar jam rilis
                rec["A_pre"] = rec["A_1h"]                            # sama, tapi diuji dengan sinyal pra-rilis
                k = h1.index.searchsorted(bar + pd.Timedelta(hours=1))
                k2 = h1.index.searchsorted(bar + pd.Timedelta(hours=25))
                if k2 < len(h1) and abs((h1.index[k] - (bar + pd.Timedelta(hours=1))).total_seconds()) <= 3600:
                    rec["B2_24h"] = (float(h1["Close"].iloc[k2]) / float(h1["Close"].iloc[k]) - 1) * 100
        rows.append(rec)
    return pd.DataFrame(rows), {"daily_close_offset_h": off, "corr": round(corr, 3)}


XAU_TESTS = (
    ("A_pre", "bias_pre", "prob_pre", "Pra-rilis: masuk ±30 mnt sebelum rilis → ±30 mnt sesudah (perkiraan vs sebelumnya)"),
    ("A_1h", "bias_post", "prob_post", "Reaksi ±1 jam setelah rilis (aktual vs perkiraan)"),
    ("B2_24h", "bias_post", "prob_post", "Masuk 1 jam setelah rilis → +24 jam"),
    ("B_1d", "bias_post", "prob_post", "Masuk close harian pertama sesudah rilis → +1 hari"),
    ("B_5d", "bias_post", "prob_post", "Masuk close harian pertama sesudah rilis → +5 hari"),
    ("C_pre", "bias_pre", "prob_pre", "Pra-rilis harian: close sebelum rilis → close sesudah rilis"),
)


def run_xau(force: bool = False, log=print) -> Dict[str, Any]:
    log("1/3 Riwayat event (cache)…")
    events, notes = download_events(False, log=lambda *_: None)
    sig = build_signals(events)
    log(f"2/3 Harga emas {XAU_TICKER}…")
    px = _load_px("XAU", XAU_TICKER, force)
    log("3/3 Mengukur & menguji (hanya event USD)…")
    m, timing = measure_xau(sig, px)
    results = [dict(evaluate(m, h, b, p), title=t) for h, b, p, t in XAU_TESTS]
    rep = {"generated": datetime.now(timezone.utc).isoformat(), "instrument": XAU_TICKER, "timing": timing,
           "n_releases": int(len(m)), "notes": notes, "results": results}
    XAU_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    m.to_csv(LAB_DIR / "measurements_xau.csv", index=False)
    return rep


# =============================================================================
# HASIL PER PAIR (ditampilkan di aplikasi)
# =============================================================================

PAIRS_REPORT = CACHE_DIR / "news_lab_pairs.json"
# pair → (nama file harga, base, quote). Harga = harga pair itu sendiri (JPY=X = USD/JPY, dst.)
PAIR_TABLE: Dict[str, Tuple[str, str, str]] = {
    "EURUSD": ("EUR", "EUR", "USD"), "GBPUSD": ("GBP", "GBP", "USD"), "USDJPY": ("JPY", "USD", "JPY"),
    "AUDUSD": ("AUD", "AUD", "USD"), "USDCAD": ("CAD", "USD", "CAD"), "USDCHF": ("CHF", "USD", "CHF"),
    "NZDUSD": ("NZD", "NZD", "USD"), "XAUUSD": ("XAU", "XAU", "USD"),
}


def _hourly(name: str) -> pd.DataFrame:
    df = pd.read_pickle(LAB_DIR / f"px_{name}_1h.pkl")
    idx = pd.to_datetime(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df[~df.index.duplicated(keep="last")].sort_index()


def _stat(x: pd.Series, dates: pd.Series) -> Dict[str, Any]:
    """Persentase arah benar + CI 95% (bootstrap per tanggal) & rata-rata gerak searah."""
    if len(x) < 15:
        return {"n": int(len(x))}
    g = pd.DataFrame({"h": (x > 0).astype(float), "x": x, "d": dates}).groupby("d").agg(
        h=("h", "sum"), x=("x", "sum"), n=("h", "size")).to_numpy(float)
    idx = np.random.default_rng(SEED).integers(0, len(g), size=(N_BOOT, len(g)))
    hr = g[idx, 0].sum(1) / g[idx, 2].sum(1)
    lo, hi = np.percentile(hr, [2.5, 97.5]) * 100
    hit = float((x > 0).mean() * 100)
    return {"n": int(len(x)), "hit": round(hit, 1), "lo": round(float(lo), 1), "hi": round(float(hi), 1),
            "mean": round(float(x.mean()), 3),
            "verdict": "TERBUKTI" if lo > 50 else ("TERBALIK" if hi < 50 else "ACAK")}



def beat_rate_test(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Uji pra-rilis cara ke-2: event yang biasanya mengalahkan perkiraan (≥60% dari 24 rilis terakhir, min 12)
    ditebak akan mengalahkan lagi → arah mata uang jam rilis. Aturan ditetapkan sebelum dilihat hasilnya."""
    import forex_news_engine as fne
    rows = []
    for ev in events:
        meta = ev["meta"]
        pol = fne.classify_event(_title(meta)).polarity
        past: List[float] = []
        for rec in sorted(ev["hist"], key=lambda r: r["timestamp"]):
            first = rec["revised"] if rec.get("revised") is not None else rec.get("actual")
            fc = rec.get("forecast")
            if fc is None or first is None:
                continue
            surp = float(np.sign(first - fc))
            nz = [x for x in past[-24:] if x != 0]
            if len(nz) >= 12:
                beat = float(np.mean([x > 0 for x in nz]))
                pred = 1 if beat >= 0.6 else -1 if beat <= 0.4 else 0
                if pred:
                    rows.append({"time": pd.Timestamp(rec["timestamp"], unit="ms", tz="UTC"),
                                 "ccy": meta["currency"], "pred": pred, "surp": surp, "sig": pred * pol})
            past.append(surp)
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    nz = df[df["surp"] != 0]
    out: Dict[str, Any] = {"surprise_hit": round(float((nz["pred"] == nz["surp"]).mean() * 100), 1),
                           "surprise_n": int(len(nz))}
    react = []
    for r in df.itertuples():
        bar = r.time.floor("h")
        pairs = list(MAJORS) if r.ccy == "USD" else ([r.ccy] if r.ccy in PAIR_OF else [])
        vals = []
        for c in pairs:
            try:
                h = _hourly(c)
            except (OSError, ValueError):
                continue
            j = h.index.searchsorted(bar)
            if j < len(h) and h.index[j] == bar:
                ret = (float(h["Close"].iloc[j]) / float(h["Open"].iloc[j]) - 1) * 100 * PAIR_OF[c][1]
                vals.append(-ret if r.ccy == "USD" else ret)
        if len(vals) >= (5 if r.ccy == "USD" else 1):
            react.append({"date": r.time.date(), "x": r.sig * float(np.mean(vals))})
    if react:
        rd = pd.DataFrame(react)
        out["reaction"] = _stat(rd["x"], rd["date"])
    return out

def run_pairs(log=print) -> Dict[str, Any]:
    """Per pair: (1) prediksi sebelum rilis, (2) reaksi jam rilis, (3) masuk 1 jam sesudah → +24 jam.
    Memakai data yang sudah diunduh RUN & XAU (per jam ±2 tahun)."""
    events, _ = download_events(False, log=lambda *_: None)
    sig = build_signals(events)
    sig = sig[sig["bias_post"].abs() > SIG_MIN]
    out: Dict[str, Any] = {}
    for pair, (fname, base, quote) in PAIR_TABLE.items():
        try:
            h = _hourly(fname)
        except (OSError, ValueError):
            log(f"  {pair}: harga per jam belum ada — jalankan RUN / XAU dulu")
            continue
        rows = []
        for r in sig[sig["currency"].isin([base, quote])].itertuples():
            ts = pd.Timestamp(r.time)
            bar = ts.floor("h")
            j = h.index.searchsorted(bar)
            if j >= len(h) or h.index[j] != bar:
                continue
            side = 1 if r.currency == base else -1          # mata uang menguat → pair naik bila ia base
            o, c = float(h["Open"].iloc[j]), float(h["Close"].iloc[j])
            react = (c / o - 1) * 100
            rec = {"date": ts.date(), "tag": r.tag,
                   "pre": np.sign(r.bias_pre) * side * react if abs(r.bias_pre) > SIG_MIN else np.nan,
                   "post": np.sign(r.bias_post) * side * react, "move": abs(react)}
            k = h.index.searchsorted(bar + pd.Timedelta(hours=1))
            k2 = h.index.searchsorted(bar + pd.Timedelta(hours=25))
            if k2 < len(h) and abs((h.index[k] - (bar + pd.Timedelta(hours=1))).total_seconds()) <= 3600:
                rec["after"] = np.sign(r.bias_post) * side * (float(h["Close"].iloc[k2]) / float(h["Close"].iloc[k]) - 1) * 100
            rows.append(rec)
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        res = {"period": f"{df['date'].min()} – {df['date'].max()}", "events": int(len(df))}
        for key in ("pre", "post", "after"):
            d = df.dropna(subset=[key]) if key in df else df.iloc[0:0]
            res[key] = _stat(d[key], d["date"]) if len(d) else {"n": 0}
        top = df.groupby("tag")["post"].agg(lambda s: (s > 0).mean() * 100).sort_values(ascending=False)
        res["post_by_event"] = {k: round(float(v), 1) for k, v in top.items()
                                if (df["tag"] == k).sum() >= 15}
        res["move_med"] = round(float(df["move"].median()), 3)
        res["by_tag"] = {k: {"n": int(len(g)), "hit": round(float((g["post"] > 0).mean() * 100), 1),
                             "move_med": round(float(g["move"].median()), 3)}
                         for k, g in df.groupby("tag") if len(g) >= 15}
        out[pair] = res
        log(f"  {pair}: sebelum {res['pre'].get('hit', '—')}% · reaksi {res['post'].get('hit', '—')}% · "
            f"setelah 1 jam {res['after'].get('hit', '—')}%")
    rep = {"generated": datetime.now(timezone.utc).isoformat(), "pairs": out,
           "pre_tests": {"forecast_vs_previous": "acak / cenderung berlawanan per pair (lihat kolom pre)",
                         "beat_rate": beat_rate_test(events)},
           "note": "Data per jam ±2 tahun. Event: data AS (NFP, CPI, PPI, PCE, tenaga kerja, klaim) + CPI zona Euro, "
                   "pengangguran Kanada, suku bunga SNB."}
    PAIRS_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return rep

# =============================================================================
# PROBE (diagnosa)
# =============================================================================

def probe() -> List[str]:
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    out: List[str] = []
    try:
        meta = fetch_event_meta(227, "nonfarm-payrolls")
        out.append(f"halaman event NFP: {'OK' if meta else 'GAGAL'} {meta or ''}")
        hist = fetch_event_history(227)
        out.append(f"riwayat NFP: {len(hist)} rilis")
    except Exception as exc:  # noqa: BLE001
        out.append(f"Investing: GAGAL {type(exc).__name__}: {str(exc)[:150]}")
    try:
        import yfinance as yf
        df = yf.download("EURUSD=X", period="730d", interval="1h", progress=False, auto_adjust=False)
        out.append(f"yahoo EURUSD=X 1h: {len(df)} bar")
    except Exception as exc:  # noqa: BLE001
        out.append(f"yahoo: GAGAL {type(exc).__name__}: {str(exc)[:150]}")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1].upper() if len(sys.argv) > 1 else ""
    if cmd == "PROBE":
        for line in probe():
            print(line)
    elif cmd == "XAU":
        rep = run_xau(force="--force" in sys.argv)
        print(f"Close harian {XAU_TICKER} ≈ jam {rep['timing']['daily_close_offset_h']:+d} dari 00:00 UTC tanggal label "
              f"(korelasi {rep['timing']['corr']})")
        rep.setdefault("events", ["event USD"])
        print_report(rep)
        print(f"\nLaporan: {XAU_REPORT}")
    elif cmd == "PAIRS":
        run_pairs()
        print(f"\nLaporan: {PAIRS_REPORT}")
    elif cmd == "RUN":
        print_report(run(force="--force" in sys.argv))
        print(f"\nLaporan: {REPORT_FILE}")
    else:
        print(__doc__)
