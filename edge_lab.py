"""
QuantPulse · Edge Lab — konfirmasi horizon pegang (pemeliharaan Januari 2027)
===========================================================================

Uji pertama (2026-11-21, pra-registrasi) memeriksa Skor Kekuatan untuk pegang 5 / 20 / 60 / 120 hari,
laba naik setelah laporan BEI (IDX), dan carry/tren forex. Yang TIDAK lolos sudah dihapus dari kode:
5 hari (biaya > keunggulan), 120 hari (crypto hanya "lebih sedikit turun"), laba-naik IDX, carry & tren forex.
Rem crypto "BTC turun ≥10%" juga gugur saat diuji ulang di Regime Lab.

Yang tersisa untuk dikonfirmasi Jan 2027 — dengan pipeline & syarat yang sama persis:
  * Swing 20 hari (pembanding) dan Hold menengah 60 hari, untuk IDX & CRYPTO.
  * LAYAK = verdict LOLOS (IC ≥ 0,03, CI90 bawah > 0, ≥4/5 periode, Q5 > Q1) DAN Q5 setelah biaya > 0.
  * Hasil uji pertama: CRYPTO 60 hari LAYAK (Q5 di atas median 62,8% vs Q1 40,9%); IDX 60 hari belum terbukti.

Batch ide baru (dibuat Nov 2026, dijalankan & diputuskan Jan 2027 — syarat lolos tertulis di tiap bagian):
  * INSIDER  — direksi/komisaris/pengendali membeli di pasar (event study IDX).
  * EXIT     — keluar lebih cepat bila Skor Kekuatan jatuh ke Q1–Q2 (IDX & crypto).
  * INTRADAY — Skor Kekuatan versi cepat, crypto candle 4 jam, pegang ±1–2 hari.

Batch menu (pra-registrasi 2026-12-07) — menguji yang tampil di menu, syarat lolos di bagian 5:
  * SMALLCAP   — Radar saham kecil: tag "≥50% dari puncak" (pegang 20 hari).
  * CRYPTOFEES — Radar crypto: tag "fees naik" (pegang 20 hari).
  * GOLDCOT    — Panel emas: hedge fund menambah beli (COT 4 minggu) → emas 20 hari.

CLI (pakai python di venv):
    python edge_lab.py HORIZON IDX CRYPTO      # keduanya sekaligus (atau salah satu)
    python edge_lab.py INSIDER-DATA            # unduh & baca laporan kepemilikan BEI (lama, bisa dilanjutkan)
    python edge_lab.py INSIDER
    python edge_lab.py EXIT IDX CRYPTO
    python edge_lab.py INTRADAY                # unduh candle 4 jam data.binance.vision (sekali, lalu cache)
    python edge_lab.py GOLDCOT | CRYPTOFEES | SMALLCAP
    python edge_lab.py SUBMENU                 # batch submenu: SMALLQ + TVL + CRYPTOMOM (atau satu-satu)
    python edge_lab.py SQUEEZE                 # 🧨 short squeeze crypto (arsip futures data.binance.vision)
    python edge_lab.py SQUEEZE-OOS             # konfirmasi arah tertinggal di 2021–2023 (data belum dipakai)
    python edge_lab.py NEXT                    # batch berikutnya: FOREIGN + VOLCONF IDX CRYPTO (atau satu-satu)
    python edge_lab.py MENU                    # batch menu Des 2026: GOLDCOT + CRYPTOFEES + SMALLCAP (atau satu-satu)
    python edge_lab.py SHOW
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from datetime import date
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
import score_model as sm

logger = logging.getLogger("quantpulse.edge_lab")

STORE = bt.CACHE_DIR / "edge_lab.json"
SMALL = "SAMPEL KURANG"

ProgressFn = Optional[Callable[[int, int, str], None]]


# =============================================================================
# PENYIMPANAN
# =============================================================================

def _read() -> Dict[str, Any]:
    try:
        return json.loads(STORE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _save(key: str, result: Dict[str, Any]) -> None:
    data = _read()
    result["computed"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data[key] = result
    try:
        STORE.parent.mkdir(parents=True, exist_ok=True)
        tmp = STORE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        tmp.replace(STORE)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gagal menyimpan edge_lab: %s", exc)


def load_saved() -> Dict[str, Any]:
    """Hanya hasil horizon (hasil uji lain yang sudah gugur diabaikan bila masih ada di file lama)."""
    keep = ("horizon_", "insider", "exit_", "intraday", "smallcap", "cryptofees", "goldcot", "foreign", "volconf_", "squeeze", "smallq", "tvl", "cryptomom")   # squeeze_oos ikut (awalan sama)
    return {k: v for k, v in _read().items() if k.startswith(keep)}


# =============================================================================
# 1. HORIZON
# =============================================================================

HORIZONS: Tuple[Tuple[int, str], ...] = ((20, "Swing · 20 hari"), (60, "Hold menengah · 60 hari"))


def run_horizon(asset_class: str, progress: ProgressFn = None, tickers: Optional[Sequence[str]] = None,
                loader: Optional[Callable] = None) -> Dict[str, Any]:
    tickers = list(tickers or bt.LARGE_UNIVERSE.get(asset_class) or bt.EXTENDED_UNIVERSE.get(asset_class, []))
    cost = bt.DEFAULT_COST_PCT.get(asset_class, 0.2)
    rows = []
    for k, (h, label) in enumerate(HORIZONS):
        def _p(i: int, n: int, t: str, _k: int = k) -> None:
            if progress:
                progress(_k * n + i, len(HORIZONS) * n, f"{label}: {t}")
        rep = sm.run_score_model(tickers, "1d", horizon=h, progress=_p, loader=loader, save=False, use_flow=False)
        m = rep.summary.get("model", {}) if rep.summary else {}
        cal = ((rep.model or {}).get("calibration") or {}).get("by_q", {})
        q5, q1 = cal.get("5", {}), cal.get("1", {})
        layak = m.get("verdict") == sm.VERDICT_PASS and (m.get("q5_net") or -1) > 0
        rows.append({"horizon": h, "label": label, "verdict": m.get("verdict", SMALL), "layak": bool(layak),
                     "mean_ic": m.get("mean_ic"), "ci_lo": m.get("ci_lo"), "ci_hi": m.get("ci_hi"),
                     "folds": f"{m.get('folds_pos', 0)}/{m.get('folds_valid', 0)}",
                     "q5": m.get("q5"), "q1": m.get("q1"), "q5_net": m.get("q5_net"), "q5_excess": m.get("q5_excess"),
                     "q5_beat": q5.get("beat"), "q1_beat": q1.get("beat"), "q5_up": q5.get("up"),
                     "q5_median": q5.get("median"), "q5_p10": q5.get("p10"),
                     "n_dates": m.get("n_dates"), "oos": [rep.oos_start, rep.oos_end], "n_assets": rep.n_assets,
                     "notes": rep.notes[:4]})
    res = {"asset_class": asset_class, "cost_pct": cost, "rows": rows, "n_tickers": len(tickers),
           "rule": "LAYAK = LOLOS (IC ≥ 0,03, CI90 bawah > 0, ≥ 4/5 periode, Q5 > Q1) dan Q5 setelah biaya > 0. "
                   "Beat = % di atas median universe tanggal sama (acak = 50%)."}
    _save(f"horizon_{asset_class}", res)
    return res



# =============================================================================
# 2. INSIDER BELI (IDX) — event study, pra-registrasi Jan 2027
# =============================================================================
# Event   = laporan kepemilikan BEI (format KSEI/POJK 4-2024 yang bisa dibaca) berisi PEMBELIAN di pasar oleh
#           direksi/komisaris/pengendali (bukan repo, bukan transaksi non-pasar). Satu event per saham per 30 hari.
# Masuk   = open hari bursa pertama SESUDAH tanggal pengumuman BEI. Ukuran = return − rata-rata saham lain (AR).
# LOLOS   = pegang 20 hari: n ≥ 30, CI90 bawah > 0 (klaster per saham & per bulan, ambil terlebar),
#           kedua paruh waktu positif, dan rata-rata > p95 placebo (tanggal acak di saham yang sama, 300×).
# Pelengkap: pegang 60 hari, dan arah JUAL (info).

INSIDER_ROLES = ("Direktur", "Komisaris", "Pengendali")
INSIDER_SINCE = date(2023, 6, 1)


def fetch_insider_data(universe: str = "LARGE", progress: ProgressFn = None) -> Dict[str, Any]:
    """Unduh daftar pengumuman (cache catalyst_engine) + baca setiap PDF laporan kepemilikan (cache per url)."""
    import catalyst_engine as ce
    import insider_feed as ins
    codes = [t.replace(".JK", "") for t in (bt.LARGE_UNIVERSE["IDX"] if universe == "LARGE" else bt.EXTENDED_UNIVERSE["IDX"])]
    cache = ins._read_parsed()
    # Hasil lama yang "gagal" (unduhan dibatasi, atau parser versi lama) → dicoba ulang
    for u in [u for u, v in cache.items() if not v.get("ok") and (not v.get("pdf") or v.get("v") != ins.PARSER_V)]:
        cache.pop(u, None)
    tally = {"codes": len(codes), "reports": 0, "new": 0, "readable": 0, "errors": 0, "skipped_letters": 0}
    for i, code in enumerate(codes, start=1):
        if progress:
            progress(i, len(codes), code)
        items, _st, _err = ce.load_announcements(code, INSIDER_SINCE)
        for it in items:
            if ce.classify_title(it.get("title")) != "INSIDER" or not it.get("url"):
                continue
            url = it["url"]
            if "From_KSEI" not in url:          # surat emiten (From_EREP) bukan formulir terstruktur → dilewati
                tally["skipped_letters"] += 1
                continue
            tally["reports"] += 1
            if url not in cache:
                hit = ins.read_url(url)
                if hit is None:                  # dibatasi / gagal → coba lagi saat dijalankan ulang
                    tally["errors"] += 1
                    time.sleep(2.0)
                    continue
                cache[url] = hit
                tally["new"] += 1
                if tally["new"] % 25 == 0:
                    ins._write_parsed(cache)
            tally["readable"] += 1 if cache[url].get("ok") else 0
    ins._write_parsed(cache)
    return tally


def insider_events(universe: str = "LARGE") -> pd.DataFrame:
    """Event beli/jual pasar oleh direksi/komisaris/pengendali dari cache (tanpa jaringan)."""
    import catalyst_engine as ce
    import insider_feed as ins
    cache = ins._read_parsed()
    codes = [t.replace(".JK", "") for t in (bt.LARGE_UNIVERSE["IDX"] if universe == "LARGE" else bt.EXTENDED_UNIVERSE["IDX"])]
    rows = []
    for code in codes:
        items, _st, _err = ce.load_announcements(code, INSIDER_SINCE, fetcher=lambda *a: [])
        for it in items:
            hit = cache.get(it.get("url") or "")
            if not hit or not hit.get("ok"):
                continue
            rep = hit["rep"]
            if not any(rep.get("role", "").startswith(r) for r in INSIDER_ROLES):
                continue
            for side in ("beli", "jual"):
                tr = [x for x in rep.get("trades", []) if x.get("side") == side]
                if tr:
                    rows.append({"ticker": f"{code}.JK", "date": pd.Timestamp(it["date"]).tz_localize(None)
                                 if pd.Timestamp(it["date"]).tzinfo else pd.Timestamp(it["date"]),
                                 "type": side, "title": rep.get("name", ""), "role": rep.get("role")})
    return pd.DataFrame(rows)


def _insider_stats(evr: pd.DataFrame, side: str, h: int, O: pd.DataFrame, C: pd.DataFrame,
                   seed: int = 2027, iters: int = 300) -> Dict[str, Any]:
    import catalyst_engine as ce
    s = evr[evr["type"] == side][["date", "ticker", f"ar_{h}"]].dropna()
    n = len(s)
    if n < 5:
        return {"verdict": SMALL, "n": n}
    x = s[f"ar_{h}"].to_numpy()
    lo, hi = ce.robust_ci(s, f"ar_{h}")
    mid = s["date"].sort_values().iloc[n // 2]
    h1, h2 = float(s.loc[s["date"] < mid, f"ar_{h}"].mean()), float(s.loc[s["date"] >= mid, f"ar_{h}"].mean())
    rng = np.random.default_rng(seed)
    dates = O.index[260:-h - 1] if len(O.index) > 300 + h else O.index
    plc = []
    for _ in range(iters):
        fake = s[["ticker"]].copy()
        fake["date"] = rng.choice(dates, size=len(fake))
        fake["type"] = side
        r = ce.compute_event_returns(fake, O, C, (h,))[f"ar_{h}"].dropna()
        if len(r):
            plc.append(float(r.mean()))
    p95 = float(np.quantile(plc, 0.95)) if plc else float("nan")
    mean = float(x.mean())
    ok = n >= 30 and np.isfinite(lo) and lo > 0 and h1 > 0 and h2 > 0 and mean > p95
    return {"verdict": "LOLOS" if ok else (SMALL if n < 30 else "TIDAK TERBUKTI"), "n": n,
            "n_tickers": int(s["ticker"].nunique()), "mean_ar": round(mean, 3), "ci_lo": round(lo, 3),
            "ci_hi": round(hi, 3), "half_1": round(h1, 3), "half_2": round(h2, 3), "placebo_p95": round(p95, 3),
            "hit": round(float((x > 0).mean()) * 100, 1)}


def run_insider(universe: str = "LARGE", loader: Optional[Callable] = None) -> Dict[str, Any]:
    import catalyst_engine as ce
    loader = loader or bt.load_history
    ev = insider_events(universe)
    res: Dict[str, Any] = {"universe": universe, "n_raw": int(len(ev)), "since": str(INSIDER_SINCE)}
    if ev.empty:
        res.update(verdict=SMALL, note="Belum ada laporan terbaca — jalankan dulu: python edge_lab.py INSIDER-DATA")
        _save("insider", res)
        return res
    frames = {}
    for t in (bt.LARGE_UNIVERSE["IDX"] if universe == "LARGE" else bt.EXTENDED_UNIVERSE["IDX"]):
        try:
            df, _ = loader(t, "1d")
            if df is not None and len(df) > 300:
                frames[t] = df
        except Exception:  # noqa: BLE001
            pass
    O, C = ce._wide_prices(frames)
    ev = ce.dedupe_events(ev[ev["ticker"].isin(O.columns)].copy())
    evr = ce.compute_event_returns(ev, O, C, (20, 60))
    res["results"] = {f"{side}_{h}": _insider_stats(evr, side, h, O, C) for side in ("beli", "jual") for h in (20, 60)}
    res["verdict"] = res["results"]["beli_20"]["verdict"]
    res["rule"] = ("Utama = BELI, pegang 20 hari. LOLOS = n ≥ 30, CI90 bawah > 0 (klaster saham & bulan), kedua paruh "
                   "positif, > p95 placebo tanggal acak. AR = return − rata-rata saham lain.")
    _save("insider", res)
    return res


# =============================================================================
# 3. KELUAR LEBIH CEPAT BILA SKOR JATUH (IDX, CRYPTO)
# =============================================================================
# Basis   = beli open t+1 saat Q5 (sampel tiap 5 hari bursa, skor out-of-sample walk-forward), jual close hari ke-20.
# Aturan  = jual di open besok pada hari pertama skor turun ke Q1–Q2 (dicek tiap hari), kalau tidak → hari ke-20.
# Tanpa stop loss di kedua versi (yang diuji hanya aturan keluar). Biaya sama (satu kali beli-jual).
# LEBIH BAIK = selisih rata-rata (aturan − basis) CI90 bawah > 0 (block bootstrap per tanggal masuk), ≥ 4/5 periode
#              positif, dan > p95 placebo (keluar lebih awal secara acak dengan jumlah & hari keluar yang sama).
# MELINDUNGI = 5% posisi terburuk membaik ≥ 1 poin DAN melebihi p95 placebo untuk perbaikan itu.

EXIT_STEP = 5
EXIT_DROP_Q = 2


def run_exit(asset_class: str, progress: ProgressFn = None, loader: Optional[Callable] = None,
             tickers: Optional[Sequence[str]] = None, seed: int = 2027, iters: int = 300) -> Dict[str, Any]:
    loader = loader or bt.load_history
    tickers = list(tickers or bt.LARGE_UNIVERSE.get(asset_class) or bt.EXTENDED_UNIVERSE.get(asset_class, []))
    h = 20
    frames: Dict[str, pd.DataFrame] = {}
    for i, t in enumerate(tickers, start=1):
        if progress:
            progress(i, len(tickers), t)
        try:
            df, _ = loader(t, "1d")
            if df is not None and len(df) >= sm.WARMUP_BARS + h + 5:
                frames[t] = df
        except Exception:  # noqa: BLE001
            pass
    panel, feats = sm.build_panel(frames, h)
    oos = sm.oos_scores(panel, feats, h)
    if oos.empty:
        res = {"asset_class": asset_class, "verdict": SMALL}
        _save(f"exit_{asset_class}", res)
        return res
    cal = np.sort(oos["date"].unique())
    sample_days = set(cal[::EXIT_STEP])
    qmap = {t: g.set_index("date")["q"] for t, g in oos.groupby("ticker")}
    rows = []
    for t, df in frames.items():
        q = qmap.get(t)
        if q is None:
            continue
        idx = sm._date_index(df.index)
        o, c = df["Open"].to_numpy(float), df["Close"].to_numpy(float)
        pos = pd.Series(np.arange(len(idx)), index=idx)
        pos = pos[~pos.index.duplicated(keep="last")]
        qd = q.reindex(idx).to_numpy()
        for d0, qq in q.items():
            if qq != 5 or d0 not in sample_days or d0 not in pos.index:
                continue
            i = int(pos[d0])
            if i + h >= len(c) or not np.isfinite(o[i + 1]) or o[i + 1] <= 0:
                continue
            base = c[i + h] / o[i + 1] - 1
            k_exit = next((k for k in range(1, h) if np.isfinite(qd[i + k]) and qd[i + k] <= EXIT_DROP_Q), None)
            rule = (o[i + k_exit + 1] / o[i + 1] - 1) if k_exit is not None else base
            rows.append({"date": d0, "ticker": t, "base": base * 100, "rule": rule * 100,
                         "k": k_exit, "raw_path": (o[i + 1], o[i + 2: i + h + 1], c[i + h])})
    if not rows:
        res = {"asset_class": asset_class, "verdict": SMALL}
        _save(f"exit_{asset_class}", res)
        return res
    d = pd.DataFrame(rows)
    d["diff"] = d["rule"] - d["base"]
    by_date = d.groupby("date")["diff"].mean().sort_index()
    lo, hi = sm.block_bootstrap_ci(by_date.to_numpy(), block=4, level=0.90, seed=seed)
    folds = np.array_split(by_date.to_numpy(), 5)
    folds_pos = int(sum(1 for f in folds if len(f) and f.mean() > 0))
    w5 = lambda x: float(np.quantile(x, 0.05))  # noqa: E731
    worst_gain = w5(d["rule"]) - w5(d["base"])
    # placebo: jumlah & hari keluar sama, posisinya acak
    ks = d["k"].dropna().astype(int).to_numpy()
    rng = np.random.default_rng(seed)
    plc_mean, plc_worst = [], []
    for _ in range(iters):
        pick = rng.choice(len(d), size=len(ks), replace=False)
        alt = d["base"].to_numpy().copy()
        for j, k in zip(pick, rng.permutation(ks)):
            entry, opens_after, _ = d.at[j, "raw_path"]
            if k - 1 < len(opens_after) and np.isfinite(opens_after[k - 1]):
                alt[j] = (opens_after[k - 1] / entry - 1) * 100
        plc_mean.append(float((alt - d["base"].to_numpy()).mean()))
        plc_worst.append(w5(alt) - w5(d["base"]))
    p95_mean, p95_worst = float(np.quantile(plc_mean, 0.95)), float(np.quantile(plc_worst, 0.95))
    mean_diff = float(d["diff"].mean())
    better = np.isfinite(lo) and lo > 0 and folds_pos >= 4 and mean_diff > p95_mean
    protect = worst_gain >= 1.0 and worst_gain > p95_worst
    verdict = "LEBIH BAIK" if better else "MELINDUNGI" if protect else (
        "LEBIH BURUK" if np.isfinite(hi) and hi < 0 else "TIDAK BEDA")
    res = {"asset_class": asset_class, "verdict": verdict, "n": int(len(d)), "early_share": round(float(d["k"].notna().mean()) * 100, 1),
           "mean_base": round(float(d["base"].mean()), 3), "mean_rule": round(float(d["rule"].mean()), 3),
           "mean_diff": round(mean_diff, 3), "median_diff": round(float(d.loc[d["k"].notna(), "diff"].median()), 3)
           if d["k"].notna().any() else 0.0, "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "folds_pos": f"{folds_pos}/5",
           "placebo_p95": round(p95_mean, 3), "worst5_base": round(w5(d["base"]), 2), "worst5_rule": round(w5(d["rule"]), 2),
           "worst_gain": round(worst_gain, 2), "placebo_worst_p95": round(p95_worst, 2),
           "period": [str(pd.Timestamp(by_date.index[0]).date()), str(pd.Timestamp(by_date.index[-1]).date())],
           "rule": "Jual di open besok saat skor turun ke Q1–Q2 sebelum hari ke-20 vs selalu jual hari ke-20 (tanpa SL). "
                   "LEBIH BAIK = CI90 bawah > 0, ≥ 4/5 periode, > placebo p95; MELINDUNGI = 5% terburuk membaik ≥ 1 poin "
                   "dan > placebo p95."}
    _save(f"exit_{asset_class}", res)
    return res


# =============================================================================
# 4. SKOR KEKUATAN VERSI CEPAT — CRYPTO 4 JAM
# =============================================================================
# Data    = candle 4 jam data.binance.vision (spot, 36 bulan, universe crypto diperluas 30 koin).
# Model   = pipeline Skor Kekuatan yang sama (16 fitur teknikal, walk-forward, latih ulang tiap 63 bar).
# Horizon = 6 bar (±1 hari, utama) dan 12 bar (±2 hari).
# LAYAK   = LOLOS (kriteria lama) DAN Q5 setelah biaya 0,2% > 0.

BINANCE_KLINES = "https://data.binance.vision/data/spot/monthly/klines/{sym}/{tf}/{sym}-{tf}-{y}-{m:02d}.zip"
INTRA_TF = "4h"
INTRA_MONTHS = 36
INTRA_HORIZONS = (6, 12)


def _intra_path(sym: str, tf: str):
    return bt.CACHE_DIR / "intraday" / f"{sym}_{tf}.pkl"


def fetch_intraday(base: str, tf: str = INTRA_TF, months: int = INTRA_MONTHS) -> Optional[pd.DataFrame]:
    """Candle intraday bulanan dari data.binance.vision (cache per koin; bulan yang sudah ada tidak diunduh ulang)."""
    import io
    import zipfile
    import requests
    sym = f"{base}USDT"
    path = _intra_path(sym, tf)
    old = None
    try:
        old = pd.read_pickle(path)
    except Exception:  # noqa: BLE001
        pass
    today = date.today().replace(day=1)
    months_list = []
    y, m = today.year, today.month
    for _ in range(months):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        months_list.append((y, m))
    have = set() if old is None else {(ts.year, ts.month) for ts in old.index}
    parts = [old] if old is not None else []
    for y, m in sorted(months_list):
        if (y, m) in have:
            continue
        try:
            r = requests.get(BINANCE_KLINES.format(sym=sym, tf=tf, y=y, m=m), timeout=30)
            if r.status_code != 200:
                continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            raw = pd.read_csv(z.open(z.namelist()[0]), header=None)
            if not str(raw.iloc[0, 0]).replace(".", "").isdigit():
                raw = raw.iloc[1:]
            t0 = raw[0].astype("int64")
            unit = "us" if t0.iloc[0] > 1e14 else "ms"
            df = pd.DataFrame({"Open": raw[1].astype(float).to_numpy(), "High": raw[2].astype(float).to_numpy(),
                               "Low": raw[3].astype(float).to_numpy(), "Close": raw[4].astype(float).to_numpy(),
                               "Volume": raw[5].astype(float).to_numpy()},
                              index=pd.to_datetime(t0.to_numpy(), unit=unit))
            parts.append(df)
        except Exception as exc:  # noqa: BLE001
            logger.info("%s %s-%02d gagal: %s", sym, y, m, exc)
    if not parts:
        return None
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(path)
    except Exception:  # noqa: BLE001
        pass
    return df


def run_intraday(progress: ProgressFn = None, fetcher: Optional[Callable[[str], Optional[pd.DataFrame]]] = None,
                 bases: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    fetcher = fetcher or fetch_intraday
    bases = list(bases or [t.split("/")[0] for t in bt.EXTENDED_UNIVERSE["CRYPTO"]])
    frames = {}
    for i, b in enumerate(bases, start=1):
        if progress:
            progress(i, len(bases), b)
        df = fetcher(b)
        if df is not None and len(df) > sm.WARMUP_BARS + 50:
            frames[f"{b}/USDT"] = df
    cost = bt.DEFAULT_COST_PCT["CRYPTO"]
    rows = []
    orig = sm._date_index
    sm._date_index = lambda idx: (lambda di: di.tz_localize(None) if di.tz is not None else di)(pd.DatetimeIndex(idx))
    try:
        for hz in INTRA_HORIZONS:
            panel, feats = sm.build_panel(frames, hz)
            rep = sm.evaluate_panel(panel, feats, hz, cost, "CRYPTO", INTRA_TF)
            m = rep.summary.get("model", {}) if rep.summary else {}
            cal = ((rep.model or {}).get("calibration") or {}).get("by_q", {})
            rows.append({"horizon": hz, "label": f"{INTRA_TF} · pegang {hz} candle (±{hz * 4} jam)",
                         "verdict": m.get("verdict", SMALL),
                         "layak": bool(m.get("verdict") == sm.VERDICT_PASS and (m.get("q5_net") or -1) > 0),
                         "mean_ic": m.get("mean_ic"), "ci_lo": m.get("ci_lo"), "ci_hi": m.get("ci_hi"),
                         "folds": f"{m.get('folds_pos', 0)}/{m.get('folds_valid', 0)}", "q5": m.get("q5"),
                         "q5_net": m.get("q5_net"), "q5_beat": cal.get("5", {}).get("beat"),
                         "q1_beat": cal.get("1", {}).get("beat"), "oos": [rep.oos_start, rep.oos_end],
                         "n_assets": rep.n_assets})
    finally:
        sm._date_index = orig
    res = {"tf": INTRA_TF, "n_coins": len(frames), "cost_pct": cost, "rows": rows,
           "rule": "LAYAK = LOLOS (IC ≥ 0,03, CI90 bawah > 0, ≥ 4/5 periode, Q5 > Q1) dan Q5 setelah biaya 0,2% > 0."}
    _save("intraday", res)
    return res

# =============================================================================
# CLI
# =============================================================================

# =============================================================================
# 5. BATCH MENU (pra-registrasi 2026-12-07) — menguji yang tampil di menu Radar & Panel emas
# =============================================================================
# Ketiganya diputuskan SEKALI dengan syarat di bawah. Ambang TIDAK diubah setelah melihat hasil.
#
# A. SMALLCAP   (Saham IDX → Radar saham kecil, tag "📉 ≥50% dari puncak")
#    Universe : saham BEI di luar 104 saham besar. Per tanggal (point-in-time): harga ≥ Rp51 dan median nilai
#               transaksi 20 hari ≥ Rp1 M (harga × volume).
#    Sinyal   : close ≤ 50% dari close tertinggi 750 hari bursa terakhir (sama dengan radar).
#    Sampel   : tiap 20 hari bursa · masuk open besok · keluar close hari ke-20 (utama) / ke-60 (info).
# B. CRYPTOFEES (Crypto → Radar crypto, tag "💰 fees naik")
#    Universe : koin top-500 CoinGecko (tanpa stablecoin/wrapped) yang punya fees DefiLlama & candle harian Binance.
#    Sinyal   : fees 30 hari ≥ +20% vs 30 hari sebelumnya DAN fees 30 hari ≥ US$100 rb (sama dengan radar).
#    Sampel   : tiap 20 hari · masuk open H+2 (fees hari H baru lengkap sesudah hari berganti) · pegang 20 / 60 (info).
# AR = return − rata-rata aset lain di universe yang sama pada tanggal yang sama (%).
# LOLOS A & B (pegang 20 hari): n ≥ 30 event di ≥ 10 tanggal · CI90 bawah AR > 0 (klaster per aset & per bulan,
#    ambil terlebar) · BEAT > 50% (porsi event di atas median universe tanggal sama → bukan hanya karena beberapa
#    saham/koin meledak) · kedua paruh waktu AR > 0 ·
#    AR > p95 null (aset acak sejumlah sama di tanggal yang sama, 500×) · rata-rata return setelah biaya > 0.
#    Catatan: universe = aset yang MASIH ada hari ini (bias penyintas) → hasil positif dibaca sebagai batas atas.
#
# C. GOLDCOT    (Forex & emas → Panel emas CME)
#    Data     : CFTC disaggregated Managed Money emas COMEX (mingguan) + futures GC=F harian (Yahoo).
#    Sinyal   : net (long − short) lebih tinggi dari 4 laporan sebelumnya = "hedge fund menambah beli".
#    Masuk    : open hari bursa pertama SESUDAH Jumat rilis (laporan Selasa + 3 hari). Pegang 20 hari (utama), 5 (info).
#    Ukuran   : selisih rata-rata return (sinyal naik − sinyal turun) → tren naik emas tidak ikut terhitung.
#    LOLOS    : ≥ 200 laporan · CI90 bawah selisih > 0 (block bootstrap 8 minggu) · kedua paruh positif ·
#               selisih > p95 placebo (sinyal digeser melingkar acak ≥ 26 minggu, 500×).

XS_STEP = 20
XS_MIN_EVENTS, XS_MIN_DATES = 30, 10
XS_NULL_ITERS = 500
SMALL_MIN_VALUE, SMALL_MIN_PRICE, SMALL_PEAK, SMALL_DD = 1e9, 51.0, 750, 0.50
FEES_MIN_30D, FEES_MIN_TREND = 1e5, 0.20
LLAMA_SUMMARY = "https://api.llama.fi/summary/fees/{slug}"
EDGE_DIR = bt.CACHE_DIR / "edge"
COT_MIN_WEEKS, COT_BLOCK, COT_MIN_SHIFT = 200, 8, 26


def _wide(frames: Dict[str, pd.DataFrame], col: str) -> pd.DataFrame:
    out = {}
    for t, df in frames.items():
        di = pd.DatetimeIndex(df.index)
        if di.tz is not None:
            di = di.tz_localize(None)
        s = pd.Series(df[col].to_numpy(float), index=di.normalize())
        out[t] = s[~s.index.duplicated(keep="last")]
    return pd.DataFrame(out).sort_index()


def _xs_test(O: pd.DataFrame, C: pd.DataFrame, univ: pd.DataFrame, sig: pd.DataFrame, h: int, cost: float,
             entry_lag: int = 1, min_start: int = 0, step: int = XS_STEP, seed: int = 2027,
             iters: int = XS_NULL_ITERS, ci_level: float = 0.90, direction: str = "up") -> Dict[str, Any]:
    """Event study lintas-aset pada tanggal sampel tetap. univ/sig = boolean point-in-time di tanggal d."""
    import catalyst_engine as ce
    Ov, Cv = O.to_numpy(float), C.to_numpy(float)
    U = univ.reindex_like(O).fillna(False).to_numpy(bool)
    S = sig.reindex_like(O).fillna(False).to_numpy(bool)
    T = len(O.index)
    rows, pool, n_univ = [], [], []
    for d in range(min_start, T, step):
        e, x = d + entry_lag, d + entry_lag + h - 1
        if x >= T:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            r = Cv[x] / Ov[e] - 1
        ok = U[d] & np.isfinite(r)
        n = int(ok.sum())
        if n < 10:
            continue
        tot = r[ok].sum()
        ar = np.full(len(r), np.nan)
        ar[ok] = (r[ok] - (tot - r[ok]) / (n - 1)) * 100
        sel = ok & S[d]
        k = int(sel.sum())
        n_univ.append(n)
        med_d = float(np.median(r[ok]))
        for j in np.where(sel)[0]:
            rows.append((O.index[d], O.columns[j], float(ar[j]), float(r[j] * 100), bool(r[j] > med_d)))
        if k:
            pool.append((ar[ok], k))
    ev = pd.DataFrame(rows, columns=["date", "ticker", "ar", "ret", "beat"])
    n, nd = len(ev), int(ev["date"].nunique()) if len(ev) else 0
    base = {"h": h, "n": n, "n_dates": nd, "n_assets": int(ev["ticker"].nunique()) if n else 0,
            "univ_avg": round(float(np.mean(n_univ)), 0) if n_univ else 0,
            "period": [str(ev["date"].min())[:10], str(ev["date"].max())[:10]] if n else None}
    if n < 5:
        return {**base, "verdict": SMALL}
    if ci_level == 0.90:
        lo, hi = ce.robust_ci(ev, "ar")
    else:
        x_ = ev["ar"].to_numpy(float)
        cands = [ce.cluster_bootstrap_ci(x_, ev["ticker"].to_numpy(), level=ci_level),
                 ce.cluster_bootstrap_ci(x_, ev["date"].dt.to_period("M").astype(str).to_numpy(), level=ci_level)]
        cands = [c_ for c_ in cands if np.isfinite(c_[0])]
        lo, hi = (min(c_[0] for c_ in cands), max(c_[1] for c_ in cands)) if cands else (float("nan"), float("nan"))
    mid = ev["date"].sort_values().iloc[n // 2]
    h1 = float(ev.loc[ev["date"] < mid, "ar"].mean()) if (ev["date"] < mid).any() else float("nan")
    h2 = float(ev.loc[ev["date"] >= mid, "ar"].mean())
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(iters):
        tot, cnt = 0.0, 0
        for arr, k in pool:
            tot += float(rng.choice(arr, size=min(k, len(arr)), replace=False).sum())
            cnt += min(k, len(arr))
        null.append(tot / max(cnt, 1))
    p95 = float(np.quantile(null, 0.95)) if null else float("nan")
    mean, med, beat = float(ev["ar"].mean()), float(ev["ar"].median()), float(ev["beat"].mean() * 100)
    net = float(ev["ret"].mean()) - cost
    enough = n >= XS_MIN_EVENTS and nd >= XS_MIN_DATES
    p05 = float(np.quantile(null, 0.05)) if null else float("nan")
    if direction == "down":       # hipotesis TERTINGGAL: semua syarat dicerminkan, tanpa syarat biaya
        ok = (enough and np.isfinite(hi) and hi < 0 and beat < 50 and np.isfinite(h1) and h1 < 0 and h2 < 0
              and mean < p05)
        verdict = "TERBUKTI TERTINGGAL" if ok else (SMALL if not enough else "TIDAK TERBUKTI")
    else:
        ok = (enough and np.isfinite(lo) and lo > 0 and beat > 50 and np.isfinite(h1) and h1 > 0 and h2 > 0
              and mean > p95 and net > 0)
        verdict = "LOLOS" if ok else (SMALL if not enough else "TIDAK TERBUKTI")
    return {**base, "verdict": verdict, "null_p05": round(p05, 2),
            "mean_ar": round(mean, 2), "median_ar": round(med, 2), "beat": round(beat, 1), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
            "half_1": round(h1, 2), "half_2": round(h2, 2), "null_p95": round(p95, 2),
            "ret_net": round(net, 2), "hit": round(float((ev["ar"] > 0).mean()) * 100, 1)}


def _xs_result(key: str, O: pd.DataFrame, C: pd.DataFrame, univ: pd.DataFrame, sig: pd.DataFrame, cost: float,
               entry_lag: int, min_start: int, extra: Dict[str, Any], ci_level: float = 0.90) -> Dict[str, Any]:
    rows = {f"h{h}": _xs_test(O, C, univ, sig, h, cost, entry_lag=entry_lag, min_start=min_start, ci_level=ci_level)
            for h in (20, 60)}
    res = {**extra, "cost_pct": cost, "results": rows, "verdict": rows["h20"]["verdict"],
           "rule": "Utama = pegang 20 hari. LOLOS = n ≥ 30 di ≥ 10 tanggal, CI90 bawah AR > 0, beat > 50%, kedua "
                   "paruh > 0, > p95 null aset acak, return setelah biaya > 0. Universe = aset yang masih ada (bias "
                   "penyintas)."}
    _save(key, res)
    return res


def smallcap_universe() -> List[str]:
    import radar
    snap = radar.idx_snapshot()
    big = {t.split(".")[0] for t in bt.LARGE_UNIVERSE["IDX"]}
    return [f"{c}.JK" for c in snap.get("code", pd.Series(dtype=str)) if len(str(c)) == 4 and c not in big]


def smallcap_signals(O: pd.DataFrame, C: pd.DataFrame, V: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    value = (C * V).rolling(20, min_periods=15).median()
    univ = (value >= SMALL_MIN_VALUE) & (C >= SMALL_MIN_PRICE)
    peak = C.rolling(SMALL_PEAK, min_periods=SMALL_PEAK - 50).max()
    sig = C <= peak * (1 - SMALL_DD)
    return univ, sig


def run_smallcap(progress: ProgressFn = None, loader: Optional[Callable] = None,
                 tickers: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    loader = loader or bt.load_history
    tickers = list(tickers or smallcap_universe())
    frames = {}
    for i, t in enumerate(tickers, 1):
        if progress:
            progress(i, len(tickers), t)
        try:
            df, _ = loader(t, "1d")
            if df is not None and len(df) > SMALL_PEAK + 80:
                frames[t] = df
        except Exception:  # noqa: BLE001
            pass
    extra = {"n_tickers": len(tickers), "n_loaded": len(frames)}
    if len(frames) < 30:
        res = {**extra, "verdict": SMALL, "note": "Histori saham kecil terlalu sedikit yang bisa diunduh."}
        _save("smallcap", res)
        return res
    O, C, V = _wide(frames, "Open"), _wide(frames, "Close"), _wide(frames, "Volume")
    O, C = O.where(O > 0), C.where(C > 0)
    univ, sig = smallcap_signals(O, C, V)
    return _xs_result("smallcap", O, C, univ, sig, bt.DEFAULT_COST_PCT["IDX"], 1, SMALL_PEAK, extra)


def _llama_hist(slug: str, get: Callable, max_age_d: float = 7.0) -> pd.Series:
    path = EDGE_DIR / "llama" / f"{slug}.json"
    data = None
    try:
        if time.time() - path.stat().st_mtime < max_age_d * 86400:
            data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    if data is None:
        res = get(LLAMA_SUMMARY.format(slug=slug), {"dataType": "dailyFees", "excludeTotalDataChartBreakdown": "true"})
        data = [[int(t), float(v)] for t, v in ((res or {}).get("totalDataChart") or []) if v is not None]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    if not data:
        return pd.Series(dtype=float)
    s = pd.Series([v for _, v in data], index=pd.to_datetime([t for t, _ in data], unit="s").normalize())
    return s[~s.index.duplicated(keep="last")]


def _plain_get(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    """GET langsung (tanpa circuit breaker): slug DefiLlama yang tidak ada (404) tidak boleh mematikan host-nya."""
    import requests
    r = requests.get(url, params=params, timeout=30, headers={"User-Agent": "QuantPulse/1.0"})
    return r.json() if r.status_code == 200 else None


def _binance_listed(base: str) -> bool:
    import requests
    path = _intra_path(f"{base}USDT", "1d")
    if path.exists():
        return True
    m = date.today().replace(day=1) - pd.Timedelta(days=40)       # bulan yang pasti sudah terbit arsipnya
    try:
        r = requests.get(BINANCE_KLINES.format(sym=f"{base}USDT", tf="1d", y=m.year, m=m.month), timeout=20,
                         stream=True, allow_redirects=True)
        r.close()
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def fees_signals(C: pd.DataFrame, F: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    F = F.reindex(C.index)
    f30 = F.rolling(30, min_periods=28).sum()
    prev = f30.shift(30)
    univ = C.notna() & f30.notna() & prev.notna()
    sig = univ & (prev > 0) & (f30 >= prev * (1 + FEES_MIN_TREND)) & (f30 >= FEES_MIN_30D)
    return univ, sig


def run_cryptofees(progress: ProgressFn = None, get: Optional[Callable] = None,
                   price_fetch: Optional[Callable[[str], Optional[pd.DataFrame]]] = None,
                   listed: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
    import radar
    import research
    hist_get = get or _plain_get
    get = get or research._default_get
    price_fetch = price_fetch or (lambda b: fetch_intraday(b, "1d", 40))
    listed = listed or _binance_listed
    coins = []
    for page in (1, 2):
        try:
            coins += get(radar.CG_MARKETS, {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250,
                                            "page": page}) or []
        except Exception as exc:  # noqa: BLE001
            logger.info("CoinGecko halaman %s gagal: %s", page, exc)
    fees = research.fetch_llama("dailyFees", get)
    cand = []
    for r in coins:
        sym = str(r.get("symbol", "")).upper()
        if sym in radar.STABLE or radar.WRAPPED.search(str(r.get("name", ""))) or radar.WRAPPED.search(sym.lower()):
            continue
        m = research.match_llama(fees, r.get("name") or sym, r.get("id"))
        if m and m.get("slugs") and sym not in {c[0] for c in cand}:
            cand.append((sym, m["slugs"]))
    frames, fser = {}, {}
    drop = {"tidak di Binance spot": 0, "candle < 150 hari": 0, "histori fees kosong": 0}
    errs: List[str] = []
    for i, (sym, slugs) in enumerate(cand, 1):
        if progress:
            progress(i, len(cand), sym)
        if not listed(sym):
            drop["tidak di Binance spot"] += 1
            continue
        try:
            px = price_fetch(sym)
        except Exception as exc:  # noqa: BLE001
            px = None
            errs.append(f"{sym} candle: {type(exc).__name__}: {str(exc)[:60]}")
        if px is None or len(px) < 150:
            drop["candle < 150 hari"] += 1
            continue
        parts = []
        for sl in slugs:
            try:
                s = _llama_hist(sl, hist_get)
                if len(s):
                    parts.append(s)
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{sl} fees: {type(exc).__name__}: {str(exc)[:60]}")
        if not parts:
            drop["histori fees kosong"] += 1
            continue
        frames[sym] = px
        fser[sym] = pd.concat(parts, axis=1).sum(axis=1, min_count=1)
    extra = {"n_candidates": len(cand), "n_loaded": len(frames), "dropped": drop, "errors": errs[:5]}
    if len(frames) < 15:
        res = {**extra, "verdict": SMALL, "note": f"Koin dengan fees + candle Binance terlalu sedikit · {len(cand)} kandidat, "
                                                  f"gugur: {drop} · contoh error: {errs[:3] or '—'}"}
        _save("cryptofees", res)
        return res
    O, C = _wide(frames, "Open"), _wide(frames, "Close")
    O, C = O.where(O > 0), C.where(C > 0)
    univ, sig = fees_signals(C, pd.DataFrame(fser))
    return _xs_result("cryptofees", O, C, univ, sig, bt.DEFAULT_COST_PCT["CRYPTO"], 2, 60, extra)


def fetch_cot_gold_history(get: Optional[Callable] = None) -> pd.DataFrame:
    import gold_cme
    get = get or gold_cme._get_json
    rows = get(gold_cme.CFTC_DISAGG, {"cftc_contract_market_code": gold_cme.GOLD_CODE,
                                      "$select": "report_date_as_yyyy_mm_dd,m_money_positions_long_all,"
                                                 "m_money_positions_short_all",
                                      "$order": "report_date_as_yyyy_mm_dd ASC", "$limit": 5000}) or []
    df = pd.DataFrame([{"date": pd.Timestamp(str(r["report_date_as_yyyy_mm_dd"])[:10]),
                        "net": float(r["m_money_positions_long_all"]) - float(r["m_money_positions_short_all"])}
                       for r in rows if r.get("m_money_positions_long_all") is not None])
    return df.drop_duplicates("date").sort_values("date").reset_index(drop=True) if len(df) else df


def _diff(ret: np.ndarray, up: np.ndarray) -> float:
    a, b = ret[up], ret[~up]
    return float(a.mean() - b.mean()) if len(a) and len(b) else float("nan")


def cot_test(cot: pd.DataFrame, px: pd.DataFrame, h: int, seed: int = 2027, iters: int = XS_NULL_ITERS) -> Dict[str, Any]:
    di = pd.DatetimeIndex(px.index)
    di = (di.tz_localize(None) if di.tz is not None else di).normalize()
    O, C = px["Open"].to_numpy(float), px["Close"].to_numpy(float)
    net = cot["net"].to_numpy(float)
    rows = []
    for i in range(4, len(cot)):
        chg = net[i] - net[i - 4]
        if chg == 0:
            continue
        e = int(di.searchsorted(cot["date"].iloc[i] + pd.Timedelta(days=3), side="right"))
        x = e + h - 1
        if x >= len(di) or not (np.isfinite(O[e]) and np.isfinite(C[x]) and O[e] > 0):
            continue
        rows.append((cot["date"].iloc[i], chg > 0, (C[x] / O[e] - 1) * 100))
    n = len(rows)
    base = {"h": h, "n": n, "period": [str(rows[0][0])[:10], str(rows[-1][0])[:10]] if rows else None}
    if n < 30:
        return {**base, "verdict": SMALL}
    up = np.array([r[1] for r in rows])
    ret = np.array([r[2] for r in rows])
    d = _diff(ret, up)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / COT_BLOCK))
    boots = []
    for _ in range(2000):
        starts = rng.integers(0, n - COT_BLOCK + 1, size=nb)
        idx = (starts[:, None] + np.arange(COT_BLOCK)).ravel()[:n]
        v = _diff(ret[idx], up[idx])
        if np.isfinite(v):
            boots.append(v)
    lo, hi = (float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))) if boots else (float("nan"),) * 2
    plc = [_diff(ret, np.roll(up, int(k))) for k in rng.integers(COT_MIN_SHIFT, max(n - COT_MIN_SHIFT, COT_MIN_SHIFT + 1),
                                                                    size=iters)]
    plc = [v for v in plc if np.isfinite(v)]
    p95 = float(np.quantile(plc, 0.95)) if plc else float("nan")
    m = n // 2
    h1, h2 = _diff(ret[:m], up[:m]), _diff(ret[m:], up[m:])
    ok = n >= COT_MIN_WEEKS and np.isfinite(lo) and lo > 0 and h1 > 0 and h2 > 0 and d > p95
    return {**base, "verdict": "LOLOS" if ok else (SMALL if n < COT_MIN_WEEKS else "TIDAK TERBUKTI"),
            "n_up": int(up.sum()), "n_down": int((~up).sum()), "mean_up": round(float(ret[up].mean()), 2),
            "mean_down": round(float(ret[~up].mean()), 2), "diff": round(d, 2), "ci_lo": round(lo, 2),
            "ci_hi": round(hi, 2), "half_1": round(h1, 2), "half_2": round(h2, 2), "placebo_p95": round(p95, 2),
            "hit_up": round(float((ret[up] > 0).mean()) * 100, 1)}


def run_goldcot(cot: Optional[pd.DataFrame] = None, px: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    import technical_engine as te
    res: Dict[str, Any] = {}
    try:
        cot = cot if cot is not None else fetch_cot_gold_history()
        px = px if px is not None else te._yf_download("GC=F", "1d", "max", adjust=False)
    except Exception as exc:  # noqa: BLE001
        res = {"verdict": SMALL, "note": f"Data gagal diambil: {type(exc).__name__}: {str(exc)[:120]}"}
        _save("goldcot", res)
        return res
    res = {"n_reports": int(len(cot)), "results": {f"h{h}": cot_test(cot, px, h) for h in (20, 5)},
           "rule": "Utama = 20 hari. LOLOS = ≥ 200 laporan, CI90 bawah selisih (naik − turun) > 0 (block bootstrap 8 "
                   "minggu), kedua paruh > 0, > p95 placebo geser melingkar."}
    res["verdict"] = res["results"]["h20"]["verdict"]
    _save("goldcot", res)
    return res



# =============================================================================
# 6. BATCH BERIKUTNYA (pra-registrasi 2026-12-07) — 🌏 asing akumulasi & konfirmasi volume
# =============================================================================
# Diputuskan SEKALI dengan syarat di bawah; angka aturan sama persis dengan yang tampil di aplikasi.
#
# D. FOREIGN  (tag 🌏 asing akumulasi, idx_flow.foreign_accumulation)
#    Universe : 104 saham besar + saham kecil BEI; per tanggal harga ≥ Rp51 dan median nilai transaksi 20 hari ≥ Rp1 M.
#    Sinyal   : 7 hari bursa terakhir asing beli bersih ≥ 5 hari DAN total ≥ 5% nilai transaksi 7 hari (data BEI,
#               dirilis sesudah tutup → masuk open besok). Sampel tiap 20 hari bursa, 3 tahun terakhir.
#    LOLOS    : syarat lintas-aset yang sama dengan SMALLCAP/CRYPTOFEES (pegang 20 hari utama, 60 info), TETAPI
#               memakai CI95 (bukan CI90): uji sintetis dengan sinyal asing yang bertahan lama memberi ±8% lolos palsu
#               di CI90 (sebelum data asli dilihat; preseden PEAD).
# E. VOLCONF  (baris "✅ naik dengan volume ramai" di kartu, decision.volume_confirm) — IDX & CRYPTO terpisah
#    Basis    : posisi Q5 Skor Kekuatan out-of-sample (walk-forward, sampel tiap 5 hari bursa), beli open besok,
#               jual close hari ke-20 — sama dengan uji EXIT.
#    Grup A   : Q5 yang pada hari sinyal berstatus "naik + volume ramai" (gerak 5 hari ≥ +3% IDX / +5% crypto DAN volume
#               5 hari ≥ 1,5× rata-rata 20 hari sebelumnya). Grup B = Q5 lainnya.
#    Ukuran   : per tanggal (yang punya A dan B) selisih rata-rata return A − B, lalu dirata-rata.
#    LOLOS    : A ≥ 30 posisi di ≥ 10 tanggal · CI90 bawah selisih > 0 (block bootstrap per tanggal, blok 4) ·
#               ≥ 4/5 periode positif · selisih > p95 placebo (label A diacak di dalam tanggal yang sama, 300×).
#    Info     : "naik tapi volume sepi" (jebakan) vs Q5 lainnya — dilaporkan, tidak bisa lolos.

FOREIGN_YEARS = 3
VC_STEP = 5


def foreign_signals(N: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """Matriks boolean 🌏 akumulasi (tanggal × kode) — versi lebar dari idx_flow.foreign_accumulation."""
    import idx_flow
    traded = V > 0
    n7 = N.where(traded)
    pos7 = (n7 > 0).rolling(idx_flow.FA_DAYS, min_periods=idx_flow.FA_DAYS).sum()
    share7 = n7.rolling(idx_flow.FA_DAYS, min_periods=idx_flow.FA_DAYS).sum() / \
        V.where(traded).rolling(idx_flow.FA_DAYS, min_periods=idx_flow.FA_DAYS).sum()
    return (pos7 >= idx_flow.FA_MIN_DAYS) & (share7 >= idx_flow.FA_MIN_SHARE)


def run_foreign(progress: ProgressFn = None, loader: Optional[Callable] = None,
                tickers: Optional[Sequence[str]] = None, flow: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    import idx_flow
    loader = loader or bt.load_history
    if flow is None:
        start = date.today().replace(year=date.today().year - FOREIGN_YEARS) - pd.Timedelta(days=40)
        print("  Aliran asing BEI (hari yang belum tersimpan diunduh sekali)…")
        flow, info = idx_flow.load_flow_history(start, progress=progress)
        if info.get("error"):
            print("  peringatan:", info.get("error"))
    if flow is None or flow.empty:
        res = {"verdict": SMALL, "note": "Histori aliran asing BEI kosong."}
        _save("foreign", res)
        return res
    if tickers is None:
        try:
            small = smallcap_universe()
        except Exception:  # noqa: BLE001
            small = []
        tickers = list(dict.fromkeys(list(bt.LARGE_UNIVERSE["IDX"]) + small))
    frames = {}
    for i, t in enumerate(tickers, 1):
        if progress:
            progress(i, len(tickers), t)
        try:
            df, _ = loader(t, "1d")
            if df is not None and len(df) > 120:
                frames[t] = df
        except Exception:  # noqa: BLE001
            pass
    extra = {"n_tickers": len(tickers), "n_loaded": len(frames), "flow_days": int(flow["date"].nunique())}
    if len(frames) < 30:
        res = {**extra, "verdict": SMALL, "note": "Histori harga terlalu sedikit."}
        _save("foreign", res)
        return res
    O, C, Vol = _wide(frames, "Open"), _wide(frames, "Close"), _wide(frames, "Volume")
    O, C = O.where(O > 0), C.where(C > 0)
    N = flow.pivot_table(index="date", columns="code", values="net_value", aggfunc="sum")
    Vf = flow.pivot_table(index="date", columns="code", values="value", aggfunc="sum")
    sig = foreign_signals(N, Vf)
    sig.columns = [f"{c}.JK" for c in sig.columns]
    sig.index = pd.DatetimeIndex(sig.index).normalize()
    sig = sig.reindex(index=O.index, columns=O.columns).eq(True)          # NaN → False tanpa FutureWarning
    value = (C * Vol).rolling(20, min_periods=15).median()
    univ = (value >= SMALL_MIN_VALUE) & (C >= SMALL_MIN_PRICE)
    flow_start = sig.index.searchsorted(pd.Timestamp(flow["date"].min()) + pd.Timedelta(days=15))
    res = _xs_result("foreign", O, C, univ, sig, bt.DEFAULT_COST_PCT["IDX"], 1, int(max(flow_start, 20)), extra,
                     ci_level=0.95)
    res["rule"] = res["rule"].replace("CI90", "CI95")
    _save("foreign", res)
    return res


def run_volconf(asset_class: str, progress: ProgressFn = None, loader: Optional[Callable] = None,
                tickers: Optional[Sequence[str]] = None, seed: int = 2027, iters: int = 300) -> Dict[str, Any]:
    import decision as dc
    loader = loader or bt.load_history
    tickers = list(tickers or bt.LARGE_UNIVERSE.get(asset_class) or bt.EXTENDED_UNIVERSE.get(asset_class, []))
    h = 20
    frames: Dict[str, pd.DataFrame] = {}
    for i, t in enumerate(tickers, start=1):
        if progress:
            progress(i, len(tickers), t)
        try:
            df, _ = loader(t, "1d")
            if df is not None and len(df) >= sm.WARMUP_BARS + h + 5 and "Volume" in df:
                frames[t] = df
        except Exception:  # noqa: BLE001
            pass
    key = f"volconf_{asset_class}"
    panel, feats = sm.build_panel(frames, h)
    oos = sm.oos_scores(panel, feats, h)
    if oos.empty:
        res = {"asset_class": asset_class, "verdict": SMALL}
        _save(key, res)
        return res
    sample_days = set(np.sort(oos["date"].unique())[::VC_STEP])
    rows = []
    for t, g in oos[oos["q"] == 5].groupby("ticker"):
        df = frames.get(t)
        if df is None:
            continue
        idx = sm._date_index(df.index)
        pos = pd.Series(np.arange(len(idx)), index=idx)
        pos = pos[~pos.index.duplicated(keep="last")]
        o, c = df["Open"].to_numpy(float), df["Close"].to_numpy(float)
        for d0 in g["date"]:
            if d0 not in sample_days or d0 not in pos.index:
                continue
            i = int(pos[d0])
            if i + h >= len(c) or not np.isfinite(o[i + 1]) or o[i + 1] <= 0:
                continue
            vc = dc.volume_confirm(df.iloc[max(0, i - 40): i + 1], asset_class)
            rows.append({"date": d0, "ticker": t, "ret": (c[i + h] / o[i + 1] - 1) * 100,
                         "state": vc["state"] if vc else "na"})
    d = pd.DataFrame(rows)
    if d.empty:
        res = {"asset_class": asset_class, "verdict": SMALL}
        _save(key, res)
        return res

    def per_date_diff(frame: pd.DataFrame, flag: np.ndarray) -> pd.Series:
        f = frame.assign(a=flag)
        g = f.groupby(["date", "a"])["ret"].mean().unstack()
        if True not in g.columns or False not in g.columns:
            return pd.Series(dtype=float)
        return (g[True] - g[False]).dropna().sort_index()

    flag = (d["state"] == "up_busy").to_numpy()
    by_date = per_date_diff(d, flag)
    n_a, nd = int(flag.sum()), int(len(by_date))
    base = {"asset_class": asset_class, "n_q5": int(len(d)), "n_a": n_a, "n_dates": nd,
            "share_a": round(n_a / len(d) * 100, 1),
            "mean_a": round(float(d.loc[flag, "ret"].mean()), 2) if n_a else None,
            "mean_b": round(float(d.loc[~flag, "ret"].mean()), 2)}
    thin = (d["state"] == "up_thin").to_numpy()
    if thin.any():
        base["thin_n"] = int(thin.sum())
        base["thin_diff"] = round(float(per_date_diff(d, thin).mean()), 2)
    if n_a < XS_MIN_EVENTS or nd < XS_MIN_DATES:
        res = {**base, "verdict": SMALL}
        _save(key, res)
        return res
    x = by_date.to_numpy()
    lo, hi = sm.block_bootstrap_ci(x, block=4, level=0.90, seed=seed)
    folds = np.array_split(x, 5)
    folds_pos = int(sum(1 for f in folds if len(f) and f.mean() > 0))
    rng = np.random.default_rng(seed)
    plc = []
    dates = d["date"].to_numpy()
    for _ in range(iters):
        fake = np.zeros(len(d), dtype=bool)
        for dt in np.unique(dates[flag]):
            ids = np.where(dates == dt)[0]
            k = int(flag[ids].sum())
            fake[rng.choice(ids, size=k, replace=False)] = True
        v = per_date_diff(d, fake)
        if len(v):
            plc.append(float(v.mean()))
    p95 = float(np.quantile(plc, 0.95)) if plc else float("nan")
    mean = float(x.mean())
    ok = np.isfinite(lo) and lo > 0 and folds_pos >= 4 and mean > p95
    res = {**base, "verdict": "LOLOS" if ok else "TIDAK TERBUKTI", "diff": round(mean, 2), "ci_lo": round(lo, 2),
           "ci_hi": round(hi, 2), "folds_pos": f"{folds_pos}/5", "placebo_p95": round(p95, 2),
           "period": [str(pd.Timestamp(by_date.index[0]).date()), str(pd.Timestamp(by_date.index[-1]).date())],
           "rule": "Q5 'naik + volume ramai' vs Q5 lainnya, pegang 20 hari. LOLOS = A ≥ 30 di ≥ 10 tanggal, CI90 bawah "
                   "selisih > 0, ≥ 4/5 periode, > p95 placebo acak dalam tanggal."}
    _save(key, res)
    return res



# =============================================================================
# 7. SHORT SQUEEZE CRYPTO (pra-registrasi 2026-12-07) — tag 🧨 di Radar crypto
# =============================================================================
# Data    : arsip resmi data.binance.vision (bukan API futures yang diblokir ISP): funding rate bulanan & "metrics"
#           harian (open interest) futures USDⓈ-M, plus candle harian spot. Universe = koin crypto aplikasi (76) yang punya
#           futures. 36 bulan terakhir.
# Sinyal  : sama dengan radar — funding rata-rata hari H ≤ −0,03% per 8 jam DAN open interest (US$) H ÷ H−7 − 1 ≥ +20%.
# Sampel  : tiap 7 hari (tanggal tetap) · masuk open hari H+1 · keluar close hari ke-5 (UTAMA — squeeze = dorongan
#           pendek) / ke-20 (info).
# LOLOS   : syarat lintas-aset yang sama (n ≥ 30 di ≥ 10 tanggal, CI90 bawah AR > 0 klaster koin & bulan, beat > 50%,
#           kedua paruh > 0, > p95 null koin acak, return setelah biaya > 0).

FUT_FUNDING = "https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{y}-{m:02d}.zip"
FUT_METRICS = "https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip"
SQ_MONTHS, SQ_STEP = 36, 7
SQ_FUND, SQ_OI = -0.0003, 0.20


_TLS = __import__("threading").local()


def _session():
    """Satu koneksi per thread (dipakai ulang) — jauh lebih cepat dari requests.get baru tiap file di Windows."""
    import requests
    if getattr(_TLS, "s", None) is None:
        _TLS.s = requests.Session()
        _TLS.s.headers["User-Agent"] = "QuantPulse/1.0"
    return _TLS.s


def _zip_csv(url: str) -> Optional[pd.DataFrame]:
    import io
    import zipfile
    try:
        r = _session().get(url, timeout=30)
        if r.status_code != 200:
            return None
        z = zipfile.ZipFile(io.BytesIO(r.content))
        return pd.read_csv(z.open(z.namelist()[0]))
    except Exception:  # noqa: BLE001
        return None


def _cache_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def fetch_funding_daily(sym: str, months: int = SQ_MONTHS) -> pd.Series:
    """Funding harian rata-rata (dinormalkan per 8 jam) dari arsip bulanan; cache per bulan. Bulan terbaru dicek dulu:
    bila tidak ada arsip (koin tanpa futures) → kosong tanpa mengunduh 36 bulan."""
    from concurrent.futures import ThreadPoolExecutor
    path = EDGE_DIR / "futures" / f"{sym}_funding.json"
    cache = _cache_json(path, {})
    today = date.today().replace(day=1)
    y, m = today.year, today.month
    keys = []
    for _ in range(months):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        keys.append((y, m))

    def one(ym: Tuple[int, int]) -> Tuple[str, List[List[float]]]:
        y_, m_ = ym
        df = _zip_csv(FUT_FUNDING.format(sym=sym, y=y_, m=m_))
        rows: List[List[float]] = []
        if df is not None and len(df):
            cols = {c.lower(): c for c in df.columns}
            t = df[cols.get("calc_time", df.columns[0])]
            rate = df[cols.get("last_funding_rate", df.columns[-1])].astype(float)
            hours = df[cols["funding_interval_hours"]].astype(float) if "funding_interval_hours" in cols else 8.0
            rows = [[int(a), float(b)] for a, b in zip(t, rate * 8.0 / hours)]
        return f"{y_}-{m_:02d}", rows

    todo = [k for k in keys if f"{k[0]}-{k[1]:02d}" not in cache]
    changed = bool(todo)
    if todo and not any(cache.values()):
        k0, r0 = one(keys[0])                                 # bulan terakhir: ada futures-nya?
        cache[k0] = r0
        todo = [k for k in todo if k != keys[0]]
        if not r0:
            todo = []                                         # tidak ada futures → jangan unduh sisanya
    if todo:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for k, rows in pool.map(one, todo):
                cache[k] = rows
    if changed:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    pts = [p for v in cache.values() for p in v]
    if not pts:
        return pd.Series(dtype=float)
    s_ = pd.Series([b for _, b in pts], index=pd.to_datetime([a for a, _ in pts], unit="ms").normalize())
    return s_.groupby(level=0).mean().sort_index()


def fetch_oi_points(sym: str, days: Sequence[date]) -> Dict[str, Optional[float]]:
    """Open interest (US$) akhir hari untuk tanggal-tanggal tertentu dari file metrics harian; cache per tanggal."""
    path = EDGE_DIR / "futures" / f"{sym}_oi.json"
    cache = _cache_json(path, {})
    todo = [d.isoformat() for d in days if d.isoformat() not in cache]
    if todo:
        from concurrent.futures import ThreadPoolExecutor

        def one(ds: str) -> Tuple[str, Optional[float]]:
            df = _zip_csv(FUT_METRICS.format(sym=sym, d=ds))
            if df is None or not len(df):
                return ds, None
            col = next((c for c in df.columns if c.lower() == "sum_open_interest_value"), None)
            v = pd.to_numeric(df[col], errors="coerce").dropna() if col else pd.Series(dtype=float)
            return ds, (float(v.iloc[-1]) if len(v) else None)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for ds, v in pool.map(one, todo):
                cache[ds] = v
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    return {d.isoformat(): cache.get(d.isoformat()) for d in days}


def squeeze_dates(months: int = SQ_MONTHS, start: Optional[date] = None, end: Optional[date] = None) -> List[date]:
    end = end or (date.today() - pd.Timedelta(days=3))
    start = start or (date.today().replace(day=1) - pd.Timedelta(days=30 * months - 10))
    anchor = pd.Timestamp("2020-01-06")                          # Senin; tanggal sampel tetap, tidak dipilih
    first = anchor + pd.Timedelta(days=SQ_STEP * int(np.ceil((pd.Timestamp(start) - anchor).days / SQ_STEP)))
    return [d.date() for d in pd.date_range(first, pd.Timestamp(end), freq=f"{SQ_STEP}D")]


# --- Konfirmasi arah negatif (pra-registrasi 2026-12-07, SESUDAH melihat hasil 2024–2026) -------------------------
# Hipotesis : "🧨 short berjejal" (aturan sama persis) → koin TERTINGGAL dari koin lain dalam 20 hari.
# Data      : periode yang BELUM dipakai: tanggal sampel 2021-12-13 … 2023-12-04 (hold 20 hari selesai sebelum 2024).
# TERBUKTI  : n ≥ 30 di ≥ 10 tanggal · CI90 ATAS AR < 0 · beat < 50% · kedua paruh < 0 · AR < p5 null koin acak.
#             Bila terbukti → tag menjadi ⚠️ (−1 poin). Utama 20 hari; 5 hari info.
SQ_OOS_START, SQ_OOS_END, SQ_OOS_MONTHS = date(2021, 12, 13), date(2023, 12, 4), 62


def run_squeeze(progress: ProgressFn = None, bases: Optional[Sequence[str]] = None,
                price_fetch: Optional[Callable[[str], Optional[pd.DataFrame]]] = None,
                funding_fetch: Optional[Callable[[str], pd.Series]] = None,
                oi_fetch: Optional[Callable[[str, Sequence[date]], Dict[str, Optional[float]]]] = None,
                oos: bool = False) -> Dict[str, Any]:
    key = "squeeze_oos" if oos else "squeeze"
    months = SQ_OOS_MONTHS if oos else SQ_MONTHS
    bases = list(bases or dict.fromkeys(t.split("/")[0] for t in bt.LARGE_UNIVERSE["CRYPTO"]))
    price_fetch = price_fetch or (lambda b: fetch_intraday(b, "1d", months + 2))
    funding_fetch = funding_fetch or (lambda b: fetch_funding_daily(f"{b}USDT", months))
    oi_fetch = oi_fetch or (lambda b, ds: fetch_oi_points(f"{b}USDT", ds))
    days = squeeze_dates(start=SQ_OOS_START, end=SQ_OOS_END) if oos else squeeze_dates()
    need = sorted(set(days) | {d - pd.Timedelta(days=SQ_STEP) for d in days})
    need = [d if isinstance(d, date) else d.date() for d in need]
    frames, F, OI = {}, {}, {}
    drop = {"tanpa futures": 0, "tanpa candle spot": 0}
    for i, b in enumerate(bases, 1):
        if progress:
            progress(i, len(bases), f"{b} · funding")
        f = funding_fetch(b)
        if f is None or not len(f):
            drop["tanpa futures"] += 1
            continue
        px = price_fetch(b)
        if px is None or len(px) < 100:
            drop["tanpa candle spot"] += 1
            continue
        if progress:
            progress(i, len(bases), f"{b} · candle spot OK")
        frames[b], F[b] = px, f
        if progress:
            progress(i, len(bases), f"{b} · open interest {len(need)} hari")
        OI[b] = oi_fetch(b, need)
    extra = {"n_coins": len(bases), "n_loaded": len(frames), "dropped": drop, "n_dates": len(days)}
    if len(frames) < 15:
        res = {**extra, "verdict": SMALL, "note": f"Koin dengan futures + spot terlalu sedikit · gugur {drop}"}
        _save(key, res)
        return res
    O, C = _wide(frames, "Open"), _wide(frames, "Close")
    O, C = O.where(O > 0), C.where(C > 0)
    Fw = pd.DataFrame(F).reindex(O.index)
    univ = pd.DataFrame(False, index=O.index, columns=O.columns)
    sig = univ.copy()
    for d in days:
        ts = pd.Timestamp(d)
        if ts not in O.index:
            continue
        prev = (ts - pd.Timedelta(days=SQ_STEP)).date().isoformat()
        for b in O.columns:
            oi1, oi0, fr = OI[b].get(d.isoformat()), OI[b].get(prev), Fw.at[ts, b]
            if oi1 and oi0 and np.isfinite(fr) and np.isfinite(C.at[ts, b]):
                univ.at[ts, b] = True
                sig.at[ts, b] = bool(fr <= SQ_FUND and oi1 / oi0 - 1 >= SQ_OI)
    hs, prim = ((20, 5), "h20") if oos else ((5, 20), "h5")
    rows = {f"h{h}": _xs_test(O, C, univ, sig, h, bt.DEFAULT_COST_PCT["CRYPTO"], entry_lag=1, step=1,
                              direction="down" if oos else "up") for h in hs}
    if oos:
        extra["period"] = [SQ_OOS_START.isoformat(), SQ_OOS_END.isoformat()]
    res = {**extra, "results": rows, "verdict": rows[prim]["verdict"],
           "n_signal_days": int(sig.to_numpy().sum()), "n_univ_points": int(univ.to_numpy().sum()),
           "rule": "Utama = pegang 5 hari. Funding ≤ −0,03%/8 jam & OI 7 hari ≥ +20%. LOLOS = syarat lintas-aset "
                   "(n ≥ 30 di ≥ 10 tanggal, CI90 bawah AR > 0, beat > 50%, kedua paruh > 0, > p95 null, net > 0)."}
    if oos:
        res["rule"] = ("Konfirmasi arah TERTINGGAL di 2021-12…2023-12 (data belum dipakai), utama 20 hari: n ≥ 30 di ≥ 10 "
                       "tanggal, CI90 atas AR < 0, beat < 50%, kedua paruh < 0, AR < p5 null koin acak.")
    _save(key, res)
    return res



# =============================================================================
# 8. BATCH SUBMENU (pra-registrasi 2026-12-07) — SMALLQ · TVL · CRYPTOMOM
# =============================================================================
# G. SMALLQ   (Radar saham kecil, tag 📈 momentum) — apakah metode Skor Kekuatan juga bekerja di saham kecil?
#    Universe : saham BEI di luar 104 besar yang LIKUID di awal datanya: median nilai transaksi 500 bar pertama
#               ≥ Rp1 M/hari (tanpa melihat masa depan). Pipeline Skor Kekuatan yang sama (16 fitur, walk-forward),
#               dilatih & diuji di saham kecil itu sendiri, pegang 20 hari.
#    LAYAK    : verdict LOLOS (IC ≥ 0,03, CI90 bawah > 0, ≥ 4/5 periode, Q5 > Q1) DAN Q5 − biaya 0,8% (spread saham
#               kecil lebih lebar dari 0,4% saham besar) > 0.
# H. TVL      (Radar crypto, tag 🏦 TVL naik) — TVL DefiLlama per token (gecko_id, dijumlah) ≥ US$10 jt DAN naik ≥ 15%
#               dibanding 7 hari sebelumnya, tanggal sampel tiap 7 hari, masuk open H+2, pegang 20 hari (60 info).
#               Universe = token top-500 CoinGecko dengan TVL & candle spot Binance. Syarat lintas-aset (CI90).
# I. CRYPTOMOM (Radar crypto, tag 🔥 momentum 30h) — harga naik ≥ 30% dalam 30 hari, tanggal sampel tiap 7 hari,
#               masuk open H+1, pegang 20 hari (60 info). Universe = 200 koin teratas (tanpa stable/wrapped) dengan
#               candle spot Binance. Syarat lintas-aset (CI90). Info (tidak bisa lolos): 📉 ≥ 80% di bawah harga
#               tertinggi yang tersedia di data (bukan ATH sejati — data ±3,5 tahun).

SMALLQ_COST = 0.8
SMALLQ_KEY = "IDXS"          # model Skor Kekuatan khusus saham kecil di score_v2.json
TVL_MIN_USD, TVL_UP_PCT = 1e7, 0.15
MOM_UP, ATH_DD = 0.30, 0.80
LLAMA_PROTOCOL = "https://api.llama.fi/protocol/{slug}"


def run_smallq(progress: ProgressFn = None, loader: Optional[Callable] = None,
               tickers: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    loader = loader or bt.load_history
    tickers = list(tickers or smallcap_universe())
    frames: Dict[str, pd.DataFrame] = {}
    for i, t in enumerate(tickers, 1):
        if progress:
            progress(i, len(tickers), t)
        try:
            df, _ = loader(t, "1d")
        except Exception:  # noqa: BLE001
            continue
        if df is None or len(df) < sm.WARMUP_BARS + 300 or "Volume" not in df:
            continue
        head = df.iloc[:500]
        if float((head["Close"] * head["Volume"]).median()) >= SMALL_MIN_VALUE:
            frames[t] = df
    extra = {"n_tickers": len(tickers), "n_liquid": len(frames), "cost_pct": SMALLQ_COST}
    if len(frames) < 30:
        res = {**extra, "verdict": SMALL, "layak": False, "note": "Saham kecil likuid terlalu sedikit."}
        _save("smallq", res)
        return res
    rep = sm.run_score_model(list(frames), "1d", horizon=20, loader=lambda t, tf: (frames[t], "cache"),
                             save=False, use_flow=False)
    m = rep.summary.get("model", {}) if rep.summary else {}
    cal = ((rep.model or {}).get("calibration") or {}).get("by_q", {})
    q5 = m.get("q5")
    net = (q5 - SMALLQ_COST) if q5 is not None else None
    layak = m.get("verdict") == sm.VERDICT_PASS and (net or -1) > 0
    res = {**extra, "verdict": m.get("verdict", SMALL), "layak": bool(layak), "mean_ic": m.get("mean_ic"),
           "ci_lo": m.get("ci_lo"), "ci_hi": m.get("ci_hi"), "folds": f"{m.get('folds_pos', 0)}/{m.get('folds_valid', 0)}",
           "q5": q5, "q1": m.get("q1"), "q5_net": round(net, 3) if net is not None else None,
           "q5_beat": cal.get("5", {}).get("beat"), "q1_beat": cal.get("1", {}).get("beat"),
           "n_dates": m.get("n_dates"), "oos": [rep.oos_start, rep.oos_end], "n_assets": rep.n_assets,
           "rule": "Skor Kekuatan dilatih & diuji di saham kecil likuid (500 bar pertama ≥ Rp1 M/hari), 20 hari. LAYAK = "
                   "LOLOS dan Q5 − 0,8% > 0."}
    if layak and rep.model:
        # Pra-registrasi: lolos → radar saham kecil memakai model Skor Kekuatan khusus saham kecil (kunci "IDXS|1d").
        rep.key = f"{SMALLQ_KEY}|1d"
        rep.model["universe"] = list(frames)
        res["model_saved"] = bool(sm.save_report(rep))
    _save("smallq", res)
    return res


def _llama_tvl(slug: str, get: Callable, max_age_d: float = 7.0) -> pd.Series:
    path = EDGE_DIR / "llama_tvl" / f"{slug}.json"
    data = None
    try:
        if time.time() - path.stat().st_mtime < max_age_d * 86400:
            data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    if data is None:
        res = get(LLAMA_PROTOCOL.format(slug=slug)) or {}
        data = [[int(r["date"]), float(r["totalLiquidityUSD"])] for r in (res.get("tvl") or [])
                if isinstance(r, dict) and r.get("totalLiquidityUSD") is not None]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    if not data:
        return pd.Series(dtype=float)
    s_ = pd.Series([v for _, v in data], index=pd.to_datetime([t for t, _ in data], unit="s").normalize())
    return s_[~s_.index.duplicated(keep="last")]


def _top_coins(get: Callable, n: int = 500) -> List[Dict[str, Any]]:
    import radar
    rows = []
    for page in range(1, (n + 249) // 250 + 1):
        try:
            rows += get(radar.CG_MARKETS, {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250,
                                           "page": page}) or []
        except Exception as exc:  # noqa: BLE001
            logger.info("CoinGecko halaman %s gagal: %s", page, exc)
    out = []
    for r in rows[:n]:
        sym = str(r.get("symbol", "")).upper()
        if sym in radar.STABLE or radar.WRAPPED.search(str(r.get("name", ""))) or radar.WRAPPED.search(sym.lower()):
            continue
        out.append(r)
    return out


def _weekly_points(index: pd.DatetimeIndex, step: int = 7) -> pd.DatetimeIndex:
    anchor = pd.Timestamp("2020-01-06")
    first = index.min()
    first = anchor + pd.Timedelta(days=step * int(np.ceil((first - anchor).days / step)))
    return pd.date_range(first, index.max(), freq=f"{step}D")


def run_tvl(progress: ProgressFn = None, get: Optional[Callable] = None,
            price_fetch: Optional[Callable[[str], Optional[pd.DataFrame]]] = None,
            listed: Optional[Callable[[str], bool]] = None,
            protocols: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    import radar
    import research
    get = get or research._default_get
    plain = _plain_get if get is research._default_get else get
    price_fetch = price_fetch or (lambda b: fetch_intraday(b, "1d", 40))
    listed = listed or _binance_listed
    coins = _top_coins(get)
    protocols = protocols if protocols is not None else (get(radar.LLAMA_PROTOCOLS) or [])
    by_gid: Dict[str, List[str]] = {}
    for p_ in protocols:
        if p_.get("gecko_id") and p_.get("slug"):
            by_gid.setdefault(p_["gecko_id"], []).append(p_["slug"])
    cand = [(str(c.get("symbol", "")).upper(), by_gid[c["id"]]) for c in coins if c.get("id") in by_gid]
    frames, T = {}, {}
    drop = {"tidak di Binance spot": 0, "candle pendek": 0, "TVL kosong": 0}
    for i, (sym, slugs) in enumerate(cand, 1):
        if progress:
            progress(i, len(cand), sym)
        if sym in frames:
            continue
        if not listed(sym):
            drop["tidak di Binance spot"] += 1
            continue
        px = price_fetch(sym)
        if px is None or len(px) < 150:
            drop["candle pendek"] += 1
            continue
        parts = []
        for sl in slugs:
            try:
                s_ = _llama_tvl(sl, plain)
                if len(s_):
                    parts.append(s_)
            except Exception:  # noqa: BLE001
                pass
        if not parts:
            drop["TVL kosong"] += 1
            continue
        frames[sym], T[sym] = px, pd.concat(parts, axis=1).sum(axis=1, min_count=1)
    extra = {"n_candidates": len(cand), "n_loaded": len(frames), "dropped": drop}
    if len(frames) < 15:
        res = {**extra, "verdict": SMALL, "note": f"Token dengan TVL + candle Binance terlalu sedikit · gugur {drop}"}
        _save("tvl", res)
        return res
    O, C = _wide(frames, "Open"), _wide(frames, "Close")
    O, C = O.where(O > 0), C.where(C > 0)
    Tw = pd.DataFrame(T).reindex(O.index)
    T7 = Tw.shift(7)
    pts = _weekly_points(O.index).intersection(O.index)
    univ = pd.DataFrame(False, index=O.index, columns=O.columns)
    univ.loc[pts] = (Tw.loc[pts].notna() & T7.loc[pts].notna() & C.loc[pts].notna()).to_numpy()
    sig = univ & (Tw >= TVL_MIN_USD) & (Tw >= T7 * (1 + TVL_UP_PCT))
    rows = {f"h{h}": _xs_test(O, C, univ, sig, h, bt.DEFAULT_COST_PCT["CRYPTO"], entry_lag=2, step=1) for h in (20, 60)}
    res = {**extra, "results": rows, "verdict": rows["h20"]["verdict"], "n_signal": int(sig.to_numpy().sum()),
           "rule": "TVL ≥ US$10 jt & naik ≥ 15% vs 7 hari sebelumnya, tiap 7 hari, masuk H+2, utama 20 hari. Syarat "
                   "lintas-aset (CI90)."}
    _save("tvl", res)
    return res


def run_cryptomom(progress: ProgressFn = None, get: Optional[Callable] = None,
                  price_fetch: Optional[Callable[[str], Optional[pd.DataFrame]]] = None,
                  listed: Optional[Callable[[str], bool]] = None, bases: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    import research
    get = get or research._default_get
    price_fetch = price_fetch or (lambda b: fetch_intraday(b, "1d", 40))
    listed = listed or _binance_listed
    if bases is None:
        bases = list(dict.fromkeys(str(c.get("symbol", "")).upper() for c in _top_coins(get, 220)))[:200]
    frames = {}
    drop = {"tidak di Binance spot": 0, "candle pendek": 0}
    for i, b in enumerate(bases, 1):
        if progress:
            progress(i, len(bases), b)
        if not listed(b):
            drop["tidak di Binance spot"] += 1
            continue
        px = price_fetch(b)
        if px is None or len(px) < 150:
            drop["candle pendek"] += 1
            continue
        frames[b] = px
    extra = {"n_coins": len(bases), "n_loaded": len(frames), "dropped": drop}
    if len(frames) < 20:
        res = {**extra, "verdict": SMALL, "note": f"Koin dengan candle Binance terlalu sedikit · gugur {drop}"}
        _save("cryptomom", res)
        return res
    O, C = _wide(frames, "Open"), _wide(frames, "Close")
    O, C = O.where(O > 0), C.where(C > 0)
    pts = _weekly_points(O.index).intersection(O.index)
    univ = pd.DataFrame(False, index=O.index, columns=O.columns)
    univ.loc[pts] = (C.loc[pts].notna() & C.shift(30).loc[pts].notna()).to_numpy()
    mom = univ & (C / C.shift(30) - 1 >= MOM_UP)
    ath = univ & (C <= C.cummax() * (1 - ATH_DD))
    rows = {f"h{h}": _xs_test(O, C, univ, mom, h, bt.DEFAULT_COST_PCT["CRYPTO"], entry_lag=1, step=1) for h in (20, 60)}
    info = {f"h{h}": _xs_test(O, C, univ, ath, h, bt.DEFAULT_COST_PCT["CRYPTO"], entry_lag=1, step=1) for h in (20,)}
    res = {**extra, "results": rows, "verdict": rows["h20"]["verdict"], "ath_info": info["h20"],
           "rule": "Momentum = naik ≥ 30% dalam 30 hari, tiap 7 hari, masuk H+1, utama 20 hari. Syarat lintas-aset (CI90). "
                   "≥ 80% di bawah puncak data = info saja."}
    _save("cryptomom", res)
    return res



def _cli_progress(i: int, n: int, t: str) -> None:
    print(f"\r  {i}/{n} {t[:50]:<50}", end="", flush=True)
    if i >= n:
        print()


def _summary_lines(data: Dict[str, Any]) -> List[str]:
    lines = []
    for cls in ("IDX", "CRYPTO"):
        h = data.get(f"horizon_{cls}")
        if h:
            lines.append(f"HORIZON {cls}:")
            for r in (x for x in h["rows"] if x["horizon"] in {k for k, _ in HORIZONS}):
                lines.append(f"  {r['label']:<20} {r['verdict']:<13} IC {r['mean_ic']} (CI {r['ci_lo']}..{r['ci_hi']}) "
                             f"periode {r['folds']} · Q5 {r['q5']}% (net {r['q5_net']}) · di atas median Q5 "
                             f"{r['q5_beat']}% vs Q1 {r['q1_beat']}% → {'LAYAK' if r['layak'] else 'tidak layak'}")
    ins = data.get("insider")
    if ins:
        lines.append(f"INSIDER IDX (sejak {ins.get('since')}): {ins.get('verdict')} · {ins.get('n_raw')} transaksi terbaca")
        for k, r in (ins.get("results") or {}).items():
            lines.append(f"  {k:<8} {r.get('verdict'):<14} n {r.get('n')} · AR {r.get('mean_ar')}% (CI {r.get('ci_lo')}.."
                         f"{r.get('ci_hi')}) · paruh {r.get('half_1')}/{r.get('half_2')} · placebo p95 {r.get('placebo_p95')}"
                         f" · menang {r.get('hit')}%")
    for cls in ("IDX", "CRYPTO"):
        e = data.get(f"exit_{cls}")
        if e:
            lines.append(f"EXIT {cls}: {e.get('verdict')} · {e.get('n')} posisi · keluar cepat {e.get('early_share')}% · "
                         f"basis {e.get('mean_base')}% → aturan {e.get('mean_rule')}% (selisih {e.get('mean_diff')}, median selisih "
                         f"posisi yang keluar cepat {e.get('median_diff')}, CI "
                         f"{e.get('ci_lo')}..{e.get('ci_hi')}, {e.get('folds_pos')}, placebo p95 {e.get('placebo_p95')}) · "
                         f"5% terburuk {e.get('worst5_base')} → {e.get('worst5_rule')}")
    it = data.get("intraday")
    if it:
        lines.append(f"INTRADAY CRYPTO {it.get('tf')} ({it.get('n_coins')} koin):")
        for r in it["rows"]:
            lines.append(f"  {r['label']:<28} {r['verdict']:<13} IC {r['mean_ic']} (CI {r['ci_lo']}..{r['ci_hi']}) "
                         f"periode {r['folds']} · Q5 {r['q5']}% (net {r['q5_net']}) · di atas median Q5 {r['q5_beat']}% "
                         f"vs Q1 {r['q1_beat']}% → {'LAYAK' if r['layak'] else 'tidak layak'}")
    for key, title in (("smallcap", "RADAR SAHAM KECIL · ≥50% dari puncak"), ("cryptofees", "RADAR CRYPTO · fees naik")):
        r0 = data.get(key)
        if r0:
            lines.append(f"{title}: {r0.get('verdict')} · dimuat {r0.get('n_loaded')}" + (f" · {r0['note']}" if r0.get("note") else
                         (f" · gugur {r0['dropped']}" if r0.get("dropped") else "")))
            for k, r in (r0.get("results") or {}).items():
                lines.append(f"  pegang {r.get('h')} hari {r.get('verdict'):<14} n {r.get('n')} ({r.get('n_dates')} tgl, "
                             f"{r.get('n_assets')} aset) · AR {r.get('mean_ar')}% · di atas median {r.get('beat')}% (CI "
                             f"{r.get('ci_lo')}..{r.get('ci_hi')}) · paruh {r.get('half_1')}/{r.get('half_2')} · null p95 "
                             f"{r.get('null_p95')} · net {r.get('ret_net')}% · menang {r.get('hit')}%")
    fo = data.get("foreign")
    if fo:
        lines.append(f"🌏 ASING AKUMULASI (5/7 hari, ≥5%): {fo.get('verdict')} · dimuat {fo.get('n_loaded')} · "
                     f"{fo.get('flow_days')} hari data asing" + (f" · {fo['note']}" if fo.get("note") else ""))
        for k, r in (fo.get("results") or {}).items():
            lines.append(f"  pegang {r.get('h')} hari {r.get('verdict'):<14} n {r.get('n')} ({r.get('n_dates')} tgl, "
                         f"{r.get('n_assets')} aset) · AR {r.get('mean_ar')}% · di atas median {r.get('beat')}% (CI "
                         f"{r.get('ci_lo')}..{r.get('ci_hi')}) · paruh {r.get('half_1')}/{r.get('half_2')} · null p95 "
                         f"{r.get('null_p95')} · net {r.get('ret_net')}% · menang {r.get('hit')}%")
    for cls in ("IDX", "CRYPTO"):
        v = data.get(f"volconf_{cls}")
        if v:
            lines.append(f"VOLUME {cls} (Q5 naik + volume ramai vs Q5 lain): {v.get('verdict')} · A {v.get('n_a')} dari "
                         f"{v.get('n_q5')} Q5 ({v.get('share_a')}%) · {v.get('n_dates')} tgl · A {v.get('mean_a')}% vs B "
                         f"{v.get('mean_b')}% · selisih {v.get('diff')} (CI {v.get('ci_lo')}..{v.get('ci_hi')}) · "
                         f"{v.get('folds_pos')} · placebo p95 {v.get('placebo_p95')} · info jebakan (naik volume sepi) "
                         f"n {v.get('thin_n')} selisih {v.get('thin_diff')}")
    sq_ = data.get("smallq")
    if sq_:
        lines.append(f"📈 SKOR KEKUATAN DI SAHAM KECIL ({sq_.get('n_liquid')} likuid dari {sq_.get('n_tickers')}): "
                     f"{sq_.get('verdict')} · IC {sq_.get('mean_ic')} (CI {sq_.get('ci_lo')}..{sq_.get('ci_hi')}) periode "
                     f"{sq_.get('folds')} · Q5 {sq_.get('q5')}% (net 0,8% {sq_.get('q5_net')}) · di atas median Q5 "
                     f"{sq_.get('q5_beat')}% vs Q1 {sq_.get('q1_beat')}% → {'LAYAK' if sq_.get('layak') else 'tidak layak'}"
                     + (" · model saham kecil TERSIMPAN (dipakai radar)" if sq_.get("model_saved") else "")
                     + (f" · {sq_['note']}" if sq_.get("note") else ""))
    for key_, title_ in (("tvl", "🏦 TVL NAIK (≥15%/7 hari, ≥ $10 jt)"), ("cryptomom", "🔥 MOMENTUM CRYPTO (≥30%/30 hari)")):
        r0 = data.get(key_)
        if not r0:
            continue
        lines.append(f"{title_}: {r0.get('verdict')} · dimuat {r0.get('n_loaded')}"
                     + (f" · {r0['note']}" if r0.get("note") else f" · gugur {r0.get('dropped')}"))
        for k, r in (r0.get("results") or {}).items():
            lines.append(f"  pegang {r.get('h')} hari {r.get('verdict'):<14} n {r.get('n')} ({r.get('n_dates')} tgl, "
                         f"{r.get('n_assets')} aset) · AR {r.get('mean_ar')}% · di atas median {r.get('beat')}% (CI "
                         f"{r.get('ci_lo')}..{r.get('ci_hi')}) · paruh {r.get('half_1')}/{r.get('half_2')} · null p95 "
                         f"{r.get('null_p95')} · net {r.get('ret_net')}% · menang {r.get('hit')}%")
        a_ = r0.get("ath_info")
        if a_:
            lines.append(f"  info 📉 ≥80% di bawah puncak data, 20 hari: AR {a_.get('mean_ar')}% · di atas median "
                         f"{a_.get('beat')}% (CI {a_.get('ci_lo')}..{a_.get('ci_hi')}) · n {a_.get('n')} → {a_.get('verdict')}")
    for sq_key, sq_title in (("squeeze", "🧨 SHORT SQUEEZE CRYPTO 2024–2026 (funding ≤ −0,03% & OI +20%)"),
                             ("squeeze_oos", "🧨 KONFIRMASI TERTINGGAL 2021–2023 (aturan sama)")):
        sq = data.get(sq_key)
        if not sq:
            continue
        lines.append(f"{sq_title}: {sq.get('verdict')} · dimuat {sq.get('n_loaded')}"
                     f"/{sq.get('n_coins')} koin · {sq.get('n_signal_days')} sinyal dari {sq.get('n_univ_points')} titik"
                     + (f" · {sq['note']}" if sq.get("note") else f" · gugur {sq.get('dropped')}"))
        for k, r in (sq.get("results") or {}).items():
            lines.append(f"  pegang {r.get('h')} hari {r.get('verdict'):<14} n {r.get('n')} ({r.get('n_dates')} tgl, "
                         f"{r.get('n_assets')} koin) · AR {r.get('mean_ar')}% · di atas median {r.get('beat')}% (CI "
                         f"{r.get('ci_lo')}..{r.get('ci_hi')}) · paruh {r.get('half_1')}/{r.get('half_2')} · null p95 "
                         f"{r.get('null_p95')} / p5 {r.get('null_p05')} · net {r.get('ret_net')}% · menang {r.get('hit')}%")
    g = data.get("goldcot")
    if g:
        lines.append(f"PANEL EMAS · COT hedge fund: {g.get('verdict')} · {g.get('n_reports')} laporan"
                     + (f" · {g['note']}" if g.get("note") else ""))
        for k, r in (g.get("results") or {}).items():
            lines.append(f"  pegang {r.get('h')} hari {r.get('verdict'):<14} n {r.get('n')} · naik {r.get('mean_up')}% "
                         f"({r.get('n_up')}) vs turun {r.get('mean_down')}% ({r.get('n_down')}) · selisih {r.get('diff')} "
                         f"(CI {r.get('ci_lo')}..{r.get('ci_hi')}) · paruh {r.get('half_1')}/{r.get('half_2')} · placebo "
                         f"p95 {r.get('placebo_p95')}")
    return lines


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.WARNING)
    cmd = (argv[1] if len(argv) > 1 else "SHOW").upper()
    extra = [a.upper() for a in argv[2:]]
    t0 = time.time()
    if cmd == "HORIZON":
        for cls in [c for c in extra if c in ("IDX", "CRYPTO")] or ["IDX"]:   # mis. HORIZON IDX CRYPTO
            run_horizon(cls, progress=_cli_progress)
    elif cmd == "INSIDER-DATA":
        print(json.dumps(fetch_insider_data(progress=_cli_progress), indent=1))
    elif cmd == "INSIDER":
        run_insider()
    elif cmd == "EXIT":
        for cls in [c for c in extra if c in ("IDX", "CRYPTO")] or ["IDX"]:
            run_exit(cls, progress=_cli_progress)
    elif cmd == "INTRADAY":
        run_intraday(progress=_cli_progress)
    elif cmd in ("SMALLQ", "TVL", "CRYPTOMOM", "SUBMENU"):
        if cmd in ("SMALLQ", "SUBMENU"):
            print("📈 Skor Kekuatan di saham kecil (histori dari cache radar) …")
            run_smallq(progress=_cli_progress)
        if cmd in ("TVL", "SUBMENU"):
            print("🏦 TVL naik (DefiLlama + candle Binance) …")
            run_tvl(progress=_cli_progress)
        if cmd in ("CRYPTOMOM", "SUBMENU"):
            print("🔥 Momentum 30 hari crypto (200 koin, candle Binance) …")
            run_cryptomom(progress=_cli_progress)
    elif cmd == "SQUEEZE":
        print("🧨 Short squeeze crypto — unduh arsip futures data.binance.vision (sekali, lalu cache) …")
        run_squeeze(progress=_cli_progress)
    elif cmd == "SQUEEZE-OOS":
        print("🧨 Konfirmasi 'short berjejal → tertinggal' di 2021–2023 (arsip lama, sekali unduh) …")
        run_squeeze(progress=_cli_progress, oos=True)
    elif cmd in ("FOREIGN", "VOLCONF", "NEXT"):
        if cmd in ("FOREIGN", "NEXT"):
            print("🌏 Asing akumulasi → 20 hari …")
            run_foreign(progress=_cli_progress)
        if cmd in ("VOLCONF", "NEXT"):
            for cls in [c for c in extra if c in ("IDX", "CRYPTO")] or ["IDX", "CRYPTO"]:
                print(f"Konfirmasi volume {cls} …")
                run_volconf(cls, progress=_cli_progress)
    elif cmd in ("SMALLCAP", "CRYPTOFEES", "GOLDCOT", "MENU"):
        if cmd in ("GOLDCOT", "MENU"):
            print("Panel emas · COT → emas …")
            run_goldcot()
        if cmd in ("CRYPTOFEES", "MENU"):
            print("Radar crypto · fees naik (DefiLlama + Binance) …")
            run_cryptofees(progress=_cli_progress)
        if cmd in ("SMALLCAP", "MENU"):
            print("Radar saham kecil · unduh histori ±700 saham (lama sekali jalan, berikutnya dari cache) …")
            run_smallcap(progress=_cli_progress)
    elif cmd != "SHOW":
        print(__doc__)
        return
    print("\n".join(_summary_lines(load_saved())) or "Belum ada hasil.")
    print(f"({time.time() - t0:.0f} detik)")


if __name__ == "__main__":
    main(sys.argv)
