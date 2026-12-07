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
    python news_lab.py SEQUENCE   → uji rangkaian data: rilis searah data 14 hari sebelumnya lebih sering benar?
    python news_lab.py NEXT       → uji tren pair 4 minggu (TREND) + harga Fed dari yield 2 tahun (FED)
    python news_lab.py SURPRISE   → bisakah kejutan (aktual vs perkiraan) ditebak SEBELUM rilis? (bulan lalu,
                                    data pendahulu ADP/PPI, siklus kenaikan bunga Fed)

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
                             "z_post": post.z_score,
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
# KEYAKINAN SESUDAH RILIS — apakah kejutan besar / beberapa data searah menaikkan peluang arah benar?
# =============================================================================
# Pra-registrasi (Des 2026), data & pengukuran sama dengan PAIRS (reaksi jam rilis, arah sinyal sesudah rilis):
#   * Satu "rilis" = semua data mata uang yang sama di jam yang sama (mis. NFP + pengangguran + upah) → arah =
#     tanda jumlah bias; dihitung SEKALI per pair agar tidak ganda.
#   * Ukuran kejutan = |z| terbesar di rilis itu: kecil < 0,5 · sedang 0,5–1,5 · besar ≥ 1,5 (z = kejutan ÷ kejutan
#     tipikal data itu, sama dengan label "sedikit/cukup/jauh" di aplikasi).
#   * Kesepakatan: tunggal (1 data) · searah (≥ 2 data, semua searah) · campur (≥ 2 data, berlawanan).
#   * BERGUNA = selisih % arah benar (besar − kecil, dan searah − tunggal) dengan CI 95% bootstrap per tanggal > 0.
#   Angka yang ditampilkan di banner = % arah benar historis kelompok yang cocok (bukan tebakan, bukan 100%).

CONF_REPORT = CACHE_DIR / "news_lab_confidence.json"
SIZE_EDGES = (0.5, 1.5)


def _size_bucket(z: float) -> str:
    a = abs(z)
    return "kecil" if a < SIZE_EDGES[0] else "sedang" if a < SIZE_EDGES[1] else "besar"


def _diff_ci(a: pd.DataFrame, b: pd.DataFrame) -> Tuple[float, float, float]:
    """Selisih % arah benar a − b dengan CI 95% (bootstrap per tanggal, masing-masing kelompok)."""
    rng = np.random.default_rng(SEED)

    def boot(df: pd.DataFrame) -> np.ndarray:
        g = df.assign(h=(df["x"] > 0).astype(float)).groupby("date").agg(h=("h", "sum"), n=("h", "size")).to_numpy(float)
        idx = rng.integers(0, len(g), size=(N_BOOT, len(g)))
        return g[idx, 0].sum(1) / g[idx, 1].sum(1)
    if len(a) < 15 or len(b) < 15:
        return float("nan"), float("nan"), float("nan")
    d = (boot(a) - boot(b)) * 100
    point = ((a["x"] > 0).mean() - (b["x"] > 0).mean()) * 100
    return round(float(point), 1), round(float(np.percentile(d, 2.5)), 1), round(float(np.percentile(d, 97.5)), 1)


def run_confidence(log=print) -> Dict[str, Any]:
    events, _ = download_events(False, log=lambda *_: None)
    sig_all = build_signals(events)
    # Seberapa sering tiap jenis data memberi kejutan kecil/sedang/besar (untuk banner SEBELUM rilis)
    tag_freq = {}
    if not sig_all.empty and "z_post" in sig_all:
        for tag, g in sig_all.groupby("tag"):
            sz = g["z_post"].abs().map(_size_bucket).value_counts(normalize=True) * 100
            if len(g) >= 12:
                tag_freq[str(tag)] = {"n": int(len(g)), **{k: round(float(sz.get(k, 0.0)), 1)
                                                            for k in ("kecil", "sedang", "besar")}}
    sig = sig_all[sig_all["bias_post"].abs() > SIG_MIN].copy()
    sig["hour"] = pd.to_datetime(sig["time"]).dt.floor("h")
    clusters = (sig.groupby(["currency", "hour"])
                .agg(bias=("bias_post", "sum"), n=("bias_post", "size"),
                     pos=("bias_post", lambda s: int((s > 0).sum())), neg=("bias_post", lambda s: int((s < 0).sum())),
                     zmax=("z_post", lambda s: float(np.max(np.abs(s)))), tags=("tag", lambda s: "+".join(sorted(set(s)))))
                .reset_index())
    clusters["size"] = clusters["zmax"].map(_size_bucket)
    clusters["agree"] = np.where(clusters["n"] == 1, "tunggal",
                                 np.where((clusters["pos"] == 0) | (clusters["neg"] == 0), "searah", "campur"))
    rows = []
    for pair, (fname, base, quote) in PAIR_TABLE.items():
        try:
            h = _hourly(fname)
        except (OSError, ValueError):
            log(f"  {pair}: harga per jam belum ada — jalankan RUN / XAU dulu")
            continue
        for r in clusters[clusters["currency"].isin([base, quote])].itertuples():
            if abs(r.bias) <= SIG_MIN:
                continue
            bar = r.hour
            j = h.index.searchsorted(bar)
            if j >= len(h) or h.index[j] != bar:
                continue
            side = 1 if r.currency == base else -1
            o, c = float(h["Open"].iloc[j]), float(h["Close"].iloc[j])
            rows.append({"pair": pair, "date": bar.date(), "size": r.size, "agree": r.agree,
                         "x": np.sign(r.bias) * side * (c / o - 1) * 100})
    df = pd.DataFrame(rows)
    if df.empty:
        rep = {"error": "Tidak ada data — jalankan dulu: python news_lab.py RUN lalu XAU"}
        CONF_REPORT.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
        return rep
    pooled = {"semua": _stat(df["x"], df["date"])}
    for col in ("size", "agree"):
        for k, g in df.groupby(col):
            pooled[f"{col}:{k}"] = _stat(g["x"], g["date"])
    for (sz, ag), g in df.groupby(["size", "agree"]):
        pooled[f"combo:{sz}|{ag}"] = _stat(g["x"], g["date"])
    tests = {}
    for name, a, b in (("besar_vs_kecil", df[df["size"] == "besar"], df[df["size"] == "kecil"]),
                       ("searah_vs_tunggal", df[df["agree"] == "searah"], df[df["agree"] == "tunggal"])):
        point, lo, hi = _diff_ci(a, b)
        tests[name] = {"diff": point, "lo": lo, "hi": hi,
                       "verdict": "BERGUNA" if np.isfinite(lo) and lo > 0 else "TIDAK TERBUKTI"}
    per_pair = {}
    for pair, g in df.groupby("pair"):
        per_pair[pair] = {"semua": _stat(g["x"], g["date"]),
                          **{f"size:{k}": _stat(gg["x"], gg["date"]) for k, gg in g.groupby("size")}}
    rep = {"generated": datetime.now(timezone.utc).isoformat(), "n_rows": int(len(df)),
           "period": f"{df['date'].min()} – {df['date'].max()}", "pooled": pooled, "tests": tests,
           "per_pair": per_pair, "edges": SIZE_EDGES, "tag_freq": tag_freq,
           "rule": "Reaksi jam rilis searah sinyal sesudah rilis. BERGUNA = selisih % arah benar, CI 95% bootstrap per "
                   "tanggal > 0. Hanya berlaku untuk jam pertama sesudah rilis."}
    CONF_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for k, v in pooled.items():
        log(f"  {k:<24} n {v.get('n'):>4} · arah benar {v.get('hit', '—')}% (CI {v.get('lo', '—')}–{v.get('hi', '—')})")
    for k, v in tests.items():
        log(f"  UJI {k}: selisih {v['diff']} poin (CI {v['lo']}..{v['hi']}) → {v['verdict']}")
    return rep


# =============================================================================
# RANGKAIAN DATA (pra-registrasi 2026-12-07) — apakah data sebelumnya memperkuat reaksi rilis berikutnya?
# =============================================================================
# Contoh yang diuji: NFP AS jelek (USD melemah) lalu CPI juga di bawah perkiraan → apakah reaksi CPI lebih sering
# searah? Aturan ditulis SEBELUM dijalankan:
#   Klaster  = semua rilis berdampak tinggi satu mata uang pada jam yang sama (sama dengan uji keyakinan).
#   Konteks  = tanda jumlah arah (±1) klaster mata uang yang SAMA dalam 14 hari sebelumnya (tidak termasuk jam itu).
#              Jumlah 0 atau tidak ada rilis sebelumnya → "tanpa konteks".
#   Kelompok = "searah konteks" (arah rilis sekarang = arah konteks) · "berlawanan konteks" · "tanpa konteks".
#   Ukuran   = arah jam pertama benar (sama dengan uji keyakinan, per pair).
#   BERGUNA  = % arah benar "searah konteks" − "berlawanan konteks" > 0 dengan CI 95% bootstrap per tanggal (bawah > 0).
#              Bila berguna → tabel keyakinan & banner rilis menampilkan kelompok konteks. Bila tidak → hanya info.
# Catatan: ekonom memasukkan data sebelumnya ke perkiraan, jadi hipotesis nol yang masuk akal = TIDAK ada beda.

SEQ_REPORT = CACHE_DIR / "news_lab_sequence.json"
SEQ_DAYS = 14


def context_labels(clusters: pd.DataFrame, days: int = SEQ_DAYS) -> pd.Series:
    """Label konteks per klaster (index sama dengan clusters): searah / berlawanan / tanpa."""
    out = pd.Series("tanpa", index=clusters.index, dtype=object)
    for ccy, g in clusters.sort_values("hour").groupby("currency"):
        hours = g["hour"].to_numpy()
        signs = np.sign(g["bias"].to_numpy())
        for k, (i, h) in enumerate(zip(g.index, hours)):
            lo = h - np.timedelta64(days, "D")
            prior = signs[:k][(hours[:k] >= lo) & (hours[:k] < h)]
            ctx = np.sign(prior.sum()) if len(prior) else 0
            if ctx == 0 or signs[k] == 0:
                continue
            out.at[i] = "searah" if ctx == signs[k] else "berlawanan"
    return out


def run_sequence(log=print, events: Optional[List[Dict[str, Any]]] = None,
                 hourly: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, Any]:
    if events is None:
        events, _ = download_events(False, log=lambda *_: None)
    sig = build_signals(events)
    sig = sig[sig["bias_post"].abs() > SIG_MIN].copy()
    if sig.empty:
        rep = {"error": "Tidak ada sinyal — jalankan dulu: python news_lab.py RUN lalu XAU"}
        SEQ_REPORT.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
        return rep
    sig["hour"] = pd.to_datetime(sig["time"]).dt.floor("h")
    clusters = (sig.groupby(["currency", "hour"]).agg(bias=("bias_post", "sum"),
                                                     tags=("tag", lambda x: "+".join(sorted(set(x))))).reset_index())
    clusters = clusters[clusters["bias"].abs() > SIG_MIN].reset_index(drop=True)
    clusters["ctx"] = context_labels(clusters)
    rows = []
    for pair, (fname, base, quote) in PAIR_TABLE.items():
        try:
            h = hourly[fname] if hourly is not None else _hourly(fname)
        except (OSError, ValueError, KeyError):
            log(f"  {pair}: harga per jam belum ada — jalankan RUN / XAU dulu")
            continue
        for r in clusters[clusters["currency"].isin([base, quote])].itertuples():
            j = h.index.searchsorted(r.hour)
            if j >= len(h) or h.index[j] != r.hour:
                continue
            side = 1 if r.currency == base else -1
            o, c = float(h["Open"].iloc[j]), float(h["Close"].iloc[j])
            rows.append({"pair": pair, "date": r.hour.date(), "ctx": r.ctx, "ccy": r.currency,
                         "x": np.sign(r.bias) * side * (c / o - 1) * 100})
    df = pd.DataFrame(rows)
    if df.empty:
        rep = {"error": "Tidak ada data harga per jam yang cocok — jalankan dulu: python news_lab.py RUN lalu XAU"}
        SEQ_REPORT.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
        return rep
    groups = {k: _stat(g["x"], g["date"]) for k, g in df.groupby("ctx")}
    point, lo, hi = _diff_ci(df[df["ctx"] == "searah"], df[df["ctx"] == "berlawanan"])
    p2, lo2, hi2 = _diff_ci(df[df["ctx"] == "searah"], df[df["ctx"] == "tanpa"])
    usd = df[df["ccy"] == "USD"]
    rep = {"generated": datetime.now(timezone.utc).isoformat(), "n_rows": int(len(df)), "days": SEQ_DAYS,
           "period": f"{df['date'].min()} – {df['date'].max()}", "groups": groups,
           "test": {"diff": point, "lo": lo, "hi": hi,
                    "verdict": "BERGUNA" if np.isfinite(lo) and lo > 0 else "TIDAK TERBUKTI"},
           "info_vs_tanpa": {"diff": p2, "lo": lo2, "hi": hi2},
           "usd_only": {k: _stat(g["x"], g["date"]) for k, g in usd.groupby("ctx")},
           "rule": "Searah konteks (arah rilis = arah gabungan rilis mata uang yang sama 14 hari sebelumnya) vs "
                   "berlawanan konteks, arah jam pertama benar. BERGUNA = selisih CI 95% bawah > 0."}
    SEQ_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for k, v in groups.items():
        log(f"  konteks {k:<11} n {v.get('n'):>4} · arah benar {v.get('hit', '—')}% (CI {v.get('lo', '—')}–{v.get('hi', '—')})")
    t = rep["test"]
    log(f"  UJI searah vs berlawanan konteks: selisih {t['diff']} poin (CI {t['lo']}..{t['hi']}) → {t['verdict']}")
    log(f"  info searah vs tanpa konteks: {p2} poin (CI {lo2}..{hi2})")
    for k, v in rep["usd_only"].items():
        log(f"  (USD saja) {k:<11} n {v.get('n')} · arah benar {v.get('hit', '—')}%")
    return rep


# =============================================================================
# TREN PAIR & HARGA FED (pra-registrasi 2026-12-07)
# =============================================================================
# T. TREND — apakah rilis yang SEARAH tren mata uang 4 minggu sebelumnya lebih sering benar di jam pertama?
#    Tren     = arah mata uang dari close 28 hari kalender sebelum jam rilis → close bar sebelum jam rilis (per pair,
#               data per jam). Klaster & ukuran sama dengan uji keyakinan.
#    BERGUNA  = % arah benar "searah tren" − "berlawanan tren" > 0, CI 95% bootstrap per tanggal (bawah > 0).
#               Bila CI atas < 0 → "TERBALIK" (berita melawan tren lebih kuat). Selain itu TIDAK TERBUKTI.
# F. FEDPRICE — "sell the news" FOMC: bila yield AS 2 tahun sudah naik/turun ≥ 0,15 poin dalam 20 hari bursa
#    sebelum keputusan Fed (kenaikan/penurunan bunga sudah "dihargai"), apakah USD BERBALIK arah sesudah keputusan?
#    Data     = tanggal keputusan Fed (Investing id 168), yield 2 tahun FRED DGS2, 7 pair harian Yahoo (sejak ±2008).
#    Ukuran   = USD vs 7 mata uang: close berlabel hari keputusan (sebelum pengumuman) → close berlabel +2 hari.
#    Uji dua arah, CI 95% bootstrap: % USD berbalik (arah berlawanan perubahan yield) bawah > 50% → "BERBALIK";
#    atas < 50% → "MENGIKUTI"; selain itu TIDAK TERBUKTI. Minimal 30 keputusan.

TREND_REPORT = CACHE_DIR / "news_lab_trend.json"
FED_REPORT = CACHE_DIR / "news_lab_fed.json"
TREND_DAYS = 28
FED_EID, FED_LOOKBACK, FED_MIN_MOVE = 168, 20, 0.15
FRED_DGS2 = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS2"


def _clusters_from_signals(sig_all: pd.DataFrame) -> pd.DataFrame:
    sig = sig_all[sig_all["bias_post"].abs() > SIG_MIN].copy()
    sig["hour"] = pd.to_datetime(sig["time"]).dt.floor("h")
    cl = sig.groupby(["currency", "hour"]).agg(bias=("bias_post", "sum")).reset_index()
    return cl[cl["bias"].abs() > SIG_MIN].reset_index(drop=True)


def run_trend(log=print, events: Optional[List[Dict[str, Any]]] = None,
              hourly: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, Any]:
    if events is None:
        events, _ = download_events(False, log=lambda *_: None)
    clusters = _clusters_from_signals(build_signals(events))
    rows = []
    for pair, (fname, base, quote) in PAIR_TABLE.items():
        try:
            h = hourly[fname] if hourly is not None else _hourly(fname)
        except (OSError, ValueError, KeyError):
            log(f"  {pair}: harga per jam belum ada — jalankan RUN / XAU dulu")
            continue
        for r in clusters[clusters["currency"].isin([base, quote])].itertuples():
            j = h.index.searchsorted(r.hour)
            if j >= len(h) or h.index[j] != r.hour or j < 1:
                continue
            k = h.index.searchsorted(r.hour - pd.Timedelta(days=TREND_DAYS))
            if k >= j - 1:
                continue
            side = 1 if r.currency == base else -1
            trend = side * (float(h["Close"].iloc[j - 1]) / float(h["Close"].iloc[k]) - 1)
            if trend == 0:
                continue
            o, c = float(h["Open"].iloc[j]), float(h["Close"].iloc[j])
            rows.append({"pair": pair, "date": r.hour.date(),
                         "grp": "searah" if np.sign(trend) == np.sign(r.bias) else "berlawanan",
                         "x": np.sign(r.bias) * side * (c / o - 1) * 100})
    df = pd.DataFrame(rows)
    if df.empty:
        rep = {"error": "Tidak ada data — jalankan dulu: python news_lab.py RUN lalu XAU"}
        TREND_REPORT.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
        return rep
    groups = {k: _stat(g["x"], g["date"]) for k, g in df.groupby("grp")}
    point, lo, hi = _diff_ci(df[df["grp"] == "searah"], df[df["grp"] == "berlawanan"])
    verdict = ("BERGUNA" if np.isfinite(lo) and lo > 0 else "TERBALIK" if np.isfinite(hi) and hi < 0
               else "TIDAK TERBUKTI")
    rep = {"generated": datetime.now(timezone.utc).isoformat(), "n_rows": int(len(df)), "days": TREND_DAYS,
           "period": f"{df['date'].min()} – {df['date'].max()}", "groups": groups,
           "test": {"diff": point, "lo": lo, "hi": hi, "verdict": verdict},
           "rule": "Searah tren 28 hari vs berlawanan tren, arah jam pertama benar. BERGUNA = selisih CI 95% bawah > 0; "
                   "TERBALIK = atas < 0."}
    TREND_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for k, v in groups.items():
        log(f"  {k:<11} tren n {v.get('n'):>4} · arah benar {v.get('hit', '—')}% (CI {v.get('lo', '—')}–{v.get('hi', '—')})")
    log(f"  UJI searah vs berlawanan tren: selisih {point} poin (CI {lo}..{hi}) → {verdict}")
    return rep


def _daily(name: str) -> pd.DataFrame:
    df = pd.read_pickle(LAB_DIR / f"px_{name}_1d.pkl")
    idx = pd.DatetimeIndex(pd.to_datetime([pd.Timestamp(d).date() for d in df.index])).tz_localize("UTC")
    df.index = idx
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_dgs2() -> pd.Series:
    """Yield AS 2 tahun harian (FRED DGS2, %). Cache harian di news_lab/dgs2.csv."""
    f = LAB_DIR / "dgs2.csv"
    if not (f.exists() and time.time() - f.stat().st_mtime < 86400):
        import requests
        r = requests.get(FRED_DGS2, timeout=30, headers={"User-Agent": "QuantPulse/1.0"})
        r.raise_for_status()
        LAB_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(r.text, encoding="utf-8")
    raw = pd.read_csv(f)
    raw.columns = ["date", "v"]
    s_ = pd.to_numeric(raw["v"], errors="coerce")
    out = pd.Series(s_.to_numpy(), index=pd.to_datetime(raw["date"])).dropna()
    out.index = out.index.tz_localize("UTC")
    return out.sort_index()


def usd_move(daily: Dict[str, pd.DataFrame], d0: pd.Timestamp, d1: pd.Timestamp) -> Optional[float]:
    """Rata-rata return USD terhadap 7 mata uang (%) dari close berlabel d0 ke close berlabel d1."""
    rets = []
    for ccy, (_t, sign) in PAIR_OF.items():
        df = daily.get(ccy)
        if df is None or d0 not in df.index or d1 not in df.index:
            continue
        r = float(df.at[d1, "Close"]) / float(df.at[d0, "Close"]) - 1
        rets.append(-r * sign)            # XXXUSD naik = USD melemah; USDXXX naik = USD menguat
    return float(np.mean(rets) * 100) if len(rets) >= 4 else None


FOMC_PAGES = ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"] + \
    [f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm" for y in range(2008, 2021)]
_FOMC_RE = re.compile(r"monetary(20\d{6})a\d?\.htm")


def fomc_dates(log=print) -> List[pd.Timestamp]:
    """Tanggal pernyataan FOMC (keputusan) dari situs resmi Federal Reserve — dipakai bila riwayat Investing tidak ada.
    Pernyataan = siaran pers 'monetaryYYYYMMDDa.htm'. Cache news_lab/fomc_dates.json (7 hari)."""
    import requests
    f = LAB_DIR / "fomc_dates.json"
    if f.exists() and time.time() - f.stat().st_mtime < 7 * 86400:
        days = json.loads(f.read_text(encoding="utf-8"))
    else:
        found = set()
        for url in FOMC_PAGES:
            try:
                r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 QuantPulse/1.0"})
                if r.status_code == 200:
                    found |= set(_FOMC_RE.findall(r.text))
            except Exception as exc:  # noqa: BLE001
                log(f"  {url.rsplit('/', 1)[-1]}: {type(exc).__name__}")
            time.sleep(0.5)
        days = sorted(found)
        if days:
            LAB_DIR.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(days), encoding="utf-8")
    # keputusan diumumkan ±14:00 waktu New York = 18:00–19:00 UTC
    return [pd.Timestamp(d).tz_localize("UTC") + pd.Timedelta(hours=19) for d in days]


def run_fedprice(log=print, fed_times: Optional[List[pd.Timestamp]] = None, dgs2: Optional[pd.Series] = None,
                 daily: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, Any]:
    src = "diberikan"
    if fed_times is None:
        path = LAB_DIR / f"event_{FED_EID}.json"
        if path.exists():
            hist = json.loads(path.read_text(encoding="utf-8"))
            fed_times, src = [pd.Timestamp(rec["timestamp"], unit="ms", tz="UTC") for rec in hist], "Investing"
        else:
            fed_times, src = fomc_dates(log), "federalreserve.gov"
        if not fed_times:
            rep = {"verdict": "DATA GAGAL", "error": "Tanggal keputusan Fed tidak bisa diambil (Investing & federalreserve.gov)."}
            FED_REPORT.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
            log("  " + rep["error"])
            return rep
        log(f"  Tanggal keputusan Fed: {len(fed_times)} dari {src} ({fed_times[0].date()} – {fed_times[-1].date()})")
    if dgs2 is None:
        try:
            dgs2 = fetch_dgs2()
        except Exception as exc:  # noqa: BLE001
            rep = {"verdict": "DATA GAGAL", "error": f"FRED DGS2: {type(exc).__name__}: {str(exc)[:120]}"}
            FED_REPORT.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
            log("  " + rep["error"])
            return rep
    if daily is None:
        daily = {}
        for ccy in PAIR_OF:
            try:
                daily[ccy] = _daily(ccy)
            except (OSError, ValueError):
                pass
    rows = []
    for t in sorted(set(fed_times)):
        day = t.normalize()
        prior = dgs2[dgs2.index < day]
        if len(prior) <= FED_LOOKBACK:
            continue
        move = float(prior.iloc[-1] - prior.iloc[-1 - FED_LOOKBACK])
        cal = next(iter(daily.values())).index if daily else pd.DatetimeIndex([])
        i = cal.searchsorted(day)
        if i >= len(cal) or i + 2 >= len(cal) or cal[i] != day:
            continue
        usd = usd_move(daily, cal[i], cal[i + 2])
        if usd is None:
            continue
        rows.append({"date": day.date(), "move": move, "usd": usd})
    df = pd.DataFrame(rows)
    big = df[df["move"].abs() >= FED_MIN_MOVE] if len(df) else df
    rep: Dict[str, Any] = {"generated": datetime.now(timezone.utc).isoformat(), "n_all": int(len(df)), "dates_source": src,
                           "n": int(len(big)), "min_move": FED_MIN_MOVE, "lookback": FED_LOOKBACK}
    if len(big) < 30:
        rep.update(verdict="SAMPEL KURANG")
    else:
        x = -np.sign(big["move"].to_numpy()) * big["usd"].to_numpy()     # > 0 = USD berbalik ("sell the news")
        st_ = _stat(pd.Series(x), big["date"].reset_index(drop=True))
        verdict = ("BERBALIK" if st_["lo"] > 50 else "MENGIKUTI" if st_["hi"] < 50 else "TIDAK TERBUKTI")
        rep.update(verdict=verdict, reversal=st_, period=f"{big['date'].min()} – {big['date'].max()}",
                   up={"n": int((big["move"] > 0).sum()), "usd_mean": round(float(big.loc[big["move"] > 0, "usd"].mean()), 3)},
                   down={"n": int((big["move"] < 0).sum()), "usd_mean": round(float(big.loc[big["move"] < 0, "usd"].mean()), 3)},
                   corr=round(float(np.corrcoef(df["move"], df["usd"])[0, 1]), 3) if len(df) > 5 else None)
    rep["rule"] = ("Yield 2 tahun bergerak ≥ 0,15 poin dalam 20 hari bursa sebelum keputusan Fed → USD vs 7 mata uang "
                   "dari sebelum pengumuman sampai +2 hari. BERBALIK = % berbalik CI 95% bawah > 50%; MENGIKUTI = atas < 50%.")
    FED_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"  Keputusan Fed: {rep['n_all']} terukur, {rep['n']} dengan gerak yield ≥ {FED_MIN_MOVE} → {rep['verdict']}")
    if rep.get("reversal"):
        r = rep["reversal"]
        log(f"  USD berbalik {r['hit']}% (CI {r['lo']}–{r['hi']}) · yield naik: USD rata-rata {rep['up']['usd_mean']}% "
            f"(n {rep['up']['n']}) · yield turun: {rep['down']['usd_mean']}% (n {rep['down']['n']}) · korelasi {rep['corr']}")
    return rep


# =============================================================================
# KEJUTAN BISA DITEBAK SEBELUM RILIS? (pra-registrasi 2026-12-07)
# =============================================================================
# Tujuan user: sebelum rilis, perkirakan apakah AKTUAL akan di atas/di bawah PERKIRAAN (mis. Fed sudah menaikkan bunga
# → bisnis sulit ekspansi → NFP di bawah perkiraan → USD melemah). Kejutan = tanda (angka rilis pertama − perkiraan).
# S1 PERSISTEN : tanda kejutan bulan lalu (event yang sama, jarak ≤ 100 hari) = tanda kejutan sekarang? Semua event.
# S2 PENDAHULU : data yang keluar lebih dulu di minggu/bulan yang sama menebak kejutan data utama?
#                ADP → NFP (0–4 hari sebelumnya) · PPI → CPI · Core PPI → Core CPI (0–14 hari sebelumnya).
# S3 SIKLUS FED: data aktivitas AS (NFP, ADP, retail sales, ISM, GDP; pengangguran & klaim dibalik) lebih sering
#                LEBIH LEMAH dari perkiraan bila Fed menaikkan bunga dalam 180 hari sebelumnya, dibanding tidak?
# Ukuran S1/S2 : % tanda sama, CI 95% bootstrap per tanggal → "BISA DITEBAK" bila bawah > 50%, "BERBALIK" bila atas
#                < 50%, selain itu TIDAK TERBUKTI. S3: selisih % lebih lemah (sesudah naik − lainnya), CI 95% bawah > 0.
# Bila ada yang terbukti → tampil sebagai "peluang kejutan" di banner SEBELUM rilis. Bila tidak → sebelum rilis
# tetap 50/50 (perkiraan ekonom sudah memuat informasi itu).

SURPRISE_REPORT = CACHE_DIR / "news_lab_surprise.json"
LEAD_PAIRS = ((1, 227, 4, "ADP → NFP"), (238, 69, 14, "PPI → CPI"), (62, 56, 14, "Core PPI → Core CPI"))
ACTIVITY = {227: 1, 1: 1, 256: 1, 63: 1, 173: 1, 176: 1, 375: 1, 300: -1, 294: -1}   # −1 = angka naik berarti lemah
HIKE_DAYS = 180


def surprise_table(events: List[Dict[str, Any]]) -> pd.DataFrame:
    """Satu baris per rilis: eid, waktu, kejutan (rilis pertama − perkiraan), tanda."""
    rows = []
    for ev in events:
        eid = int(ev["meta"]["id"])
        for rec in ev["hist"]:
            first = rec["revised"] if rec.get("revised") is not None else rec.get("actual")
            fc = rec.get("forecast")
            if first is None or fc is None:
                continue
            try:
                d = float(first) - float(fc)
            except (TypeError, ValueError):
                continue
            rows.append({"eid": eid, "ccy": ev["meta"].get("currency"), "time": pd.Timestamp(rec["timestamp"], unit="ms", tz="UTC"),
                         "first": float(first), "surprise": d, "sign": int(np.sign(d))})
    df = pd.DataFrame(rows)
    return df.sort_values(["eid", "time"]).drop_duplicates(["eid", "time"]).reset_index(drop=True) if len(df) else df


def _two_sided(x: pd.Series, dates: pd.Series, up: str, down: str) -> Dict[str, Any]:
    st_ = _stat(x.reset_index(drop=True), dates.reset_index(drop=True))
    if "lo" not in st_:
        return {**st_, "verdict": "SAMPEL KURANG"}
    st_["verdict"] = up if st_["lo"] > 50 else down if st_["hi"] < 50 else "TIDAK TERBUKTI"
    return st_


def fed_hikes(events: List[Dict[str, Any]]) -> List[pd.Timestamp]:
    ev = next((e for e in events if int(e["meta"]["id"]) == FED_EID), None)
    if ev is None:
        return []
    hist = sorted(ev["hist"], key=lambda r: r["timestamp"])
    out, prev = [], None
    for rec in hist:
        v = rec["revised"] if rec.get("revised") is not None else rec.get("actual")
        if v is None:
            continue
        if prev is not None and float(v) > float(prev):
            out.append(pd.Timestamp(rec["timestamp"], unit="ms", tz="UTC"))
        prev = v
    return out


FRED_TARGETS = ("DFEDTARU", "DFEDTAR")      # batas atas target Fed (sejak 2008-12) + target lama (sebelum 2008-12)


def fred_hikes() -> List[pd.Timestamp]:
    """Tanggal kenaikan target suku bunga Fed dari FRED (dipakai bila riwayat keputusan Fed Investing tidak ada)."""
    import requests
    parts = []
    for sid in FRED_TARGETS:
        f = LAB_DIR / f"{sid.lower()}.csv"
        if not (f.exists() and time.time() - f.stat().st_mtime < 7 * 86400):
            r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=30,
                             headers={"User-Agent": "QuantPulse/1.0"})
            r.raise_for_status()
            LAB_DIR.mkdir(parents=True, exist_ok=True)
            f.write_text(r.text, encoding="utf-8")
        raw = pd.read_csv(f)
        raw.columns = ["date", "v"]
        parts.append(pd.Series(pd.to_numeric(raw["v"], errors="coerce").to_numpy(), index=pd.to_datetime(raw["date"])))
    s_ = pd.concat(parts).dropna()
    s_ = s_[~s_.index.duplicated(keep="first")].sort_index()
    up = s_.diff() > 0
    return [pd.Timestamp(d).tz_localize("UTC") for d in s_.index[up]]


def run_surprise(log=print, events: Optional[List[Dict[str, Any]]] = None,
                 hikes: Optional[List[pd.Timestamp]] = None) -> Dict[str, Any]:
    if events is None:
        events, _ = download_events(False, log=lambda *_: None)
    df = surprise_table(events)
    if df.empty:
        rep = {"error": "Riwayat event kosong — jalankan dulu: python news_lab.py RUN"}
        SURPRISE_REPORT.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
        return rep
    nz = df[df["sign"] != 0].copy()
    # S1 persisten
    p_rows = []
    for eid, g in nz.groupby("eid"):
        g = g.sort_values("time")
        gap = g["time"].diff().dt.days
        prev = g["sign"].shift(1)
        ok = gap.le(100) & prev.notna()
        for t, a, b in zip(g.loc[ok, "time"], prev[ok], g.loc[ok, "sign"]):
            p_rows.append({"eid": eid, "date": t.date(), "x": float(a * b)})
    pdf = pd.DataFrame(p_rows)
    s1 = _two_sided(pdf["x"], pdf["date"], "BISA DITEBAK", "BERBALIK") if len(pdf) else {"verdict": "SAMPEL KURANG"}
    names = {int(e["meta"]["id"]): f"{e['meta'].get('currency')} {e['meta'].get('short') or e['meta'].get('name')}" for e in events}
    s1_per = {names.get(eid, str(eid)): _stat(g["x"].reset_index(drop=True), g["date"].reset_index(drop=True))
              for eid, g in pdf.groupby("eid") if len(g) >= 60} if len(pdf) else {}
    # S2 pendahulu
    l_rows, l_per = [], {}
    for lead, main, days, label in LEAD_PAIRS:
        a = nz[nz["eid"] == lead].sort_values("time")
        b = nz[nz["eid"] == main].sort_values("time")
        sub = []
        for t, sgn in zip(b["time"], b["sign"]):
            cand = a[(a["time"] <= t) & (a["time"] >= t - pd.Timedelta(days=days))]
            if len(cand):
                sub.append({"date": t.date(), "x": float(cand["sign"].iloc[-1] * sgn)})
        if sub:
            sd = pd.DataFrame(sub)
            l_per[label] = _stat(sd["x"], sd["date"])
            l_rows += sub
    ldf = pd.DataFrame(l_rows)
    s2 = _two_sided(ldf["x"], ldf["date"], "BISA DITEBAK", "BERBALIK") if len(ldf) else {"verdict": "SAMPEL KURANG"}
    # S3 siklus Fed
    hike_src = "diberikan" if hikes is not None else "Investing (keputusan Fed)"
    if hikes is None:
        hikes = fed_hikes(events)
        if not hikes:
            try:
                hikes, hike_src = fred_hikes(), "FRED DFEDTARU/DFEDTAR"
            except Exception as exc:  # noqa: BLE001
                hikes, hike_src = [], f"gagal: {type(exc).__name__}"
    act = nz[nz["eid"].isin(list(ACTIVITY))].copy()
    act["weak"] = [1.0 if s_ * ACTIVITY[e] < 0 else -1.0 for s_, e in zip(act["sign"], act["eid"])]
    hk = np.array([h.value for h in hikes]) if hikes else np.array([], dtype=np.int64)
    act["after_hike"] = [bool(len(hk) and ((hk <= t.value) & (hk >= (t - pd.Timedelta(days=HIKE_DAYS)).value)).any())
                         for t in act["time"]]
    act["date"] = act["time"].dt.date
    a_df = act.assign(x=act["weak"])
    g_h, g_o = a_df[a_df["after_hike"]], a_df[~a_df["after_hike"]]
    point, lo, hi = _diff_ci(g_h[["date", "x"]], g_o[["date", "x"]])
    s3 = {"diff": point, "lo": lo, "hi": hi, "n_after": int(len(g_h)), "n_other": int(len(g_o)), "n_hikes": len(hikes),
          "weak_after": round(float((g_h["x"] > 0).mean() * 100), 1) if len(g_h) else None,
          "weak_other": round(float((g_o["x"] > 0).mean() * 100), 1) if len(g_o) else None,
          "hike_source": hike_src, "activity_events": sorted({names.get(int(e), str(e)) for e in act["eid"].unique()}),
          "verdict": "BERGUNA" if np.isfinite(lo) and lo > 0 else "TIDAK TERBUKTI"}
    rep = {"generated": datetime.now(timezone.utc).isoformat(), "n_releases": int(len(df)),
           "period": f"{df['time'].min().date()} – {df['time'].max().date()}",
           "s1_persisten": s1, "s1_per_event": s1_per, "s2_pendahulu": s2, "s2_per_pair": l_per, "s3_fed": s3,
           "rule": "S1/S2: % tanda kejutan sama, CI 95% per tanggal (bawah > 50 = BISA DITEBAK, atas < 50 = BERBALIK). "
                   "S3: % data aktivitas AS lebih lemah dari perkiraan, 180 hari sesudah Fed naik vs lainnya, CI 95% bawah > 0."}
    SURPRISE_REPORT.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"  Rilis: {rep['n_releases']} ({rep['period']})")
    log(f"  S1 kejutan bulan lalu → sekarang: sama {s1.get('hit')}% (CI {s1.get('lo')}–{s1.get('hi')}, n {s1.get('n')}) → {s1['verdict']}")
    for k, v in s1_per.items():
        log(f"     {k:<34} sama {v.get('hit')}% (CI {v.get('lo')}–{v.get('hi')}, n {v.get('n')})")
    log(f"  S2 data pendahulu → data utama: sama {s2.get('hit')}% (CI {s2.get('lo')}–{s2.get('hi')}, n {s2.get('n')}) → {s2['verdict']}")
    for k, v in l_per.items():
        log(f"     {k:<20} sama {v.get('hit', '—')}% (CI {v.get('lo', '—')}–{v.get('hi', '—')}, n {v.get('n')})")
    log(f"  S3 sumber kenaikan Fed: {hike_src} · data aktivitas: {', '.join(s3['activity_events'])}")
    log(f"  S3 sesudah Fed naik ({s3['n_hikes']} kenaikan): data aktivitas lebih lemah {s3['weak_after']}% (n {s3['n_after']}) "
        f"vs lainnya {s3['weak_other']}% (n {s3['n_other']}) · selisih {point} (CI {lo}..{hi}) → {s3['verdict']}")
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
    elif cmd == "CONFIDENCE":
        run_confidence()
        print(f"\nLaporan: {CONF_REPORT}")
    elif cmd in ("SURPRISE", "SURPRISE-FED"):
        run_surprise()
        print(f"\nLaporan: {SURPRISE_REPORT}")
    elif cmd in ("TREND", "FED", "NEXT"):
        if cmd in ("TREND", "NEXT"):
            print("Tren pair 4 minggu vs arah rilis …")
            run_trend()
        if cmd in ("FED", "NEXT"):
            print("Harga Fed (yield 2 tahun) vs reaksi USD sesudah FOMC …")
            run_fedprice()
        print(f"\nLaporan: {TREND_REPORT} · {FED_REPORT}")
    elif cmd == "SEQUENCE":
        run_sequence()
        print(f"\nLaporan: {SEQ_REPORT}")
    elif cmd == "PAIRS":
        run_pairs()
        print(f"\nLaporan: {PAIRS_REPORT}")
    elif cmd == "RUN":
        print_report(run(force="--force" in sys.argv))
        print(f"\nLaporan: {REPORT_FILE}")
    else:
        print(__doc__)
