"""
QuantPulse · confluence_lab.py
==============================
Uji historis KONFLUENSI 4 pilar (confluence.py) — apakah layak dipakai sebagai sinyal?

Jalankan di PC (Python yang sama dengan Streamlit):
    python confluence_lab.py IDX        → 104 saham IDX (universe model Skor Kekuatan)
    python confluence_lab.py CRYPTO     → 76 koin
Hasil: .qp_cache/confluence_lab.json (dibaca menu Lab di aplikasi).

ATURAN — DITETAPKAN SEBELUM TES (lihat juga claude/progress-notes.md)
--------------------------------------------------------------------
Skor konfluensi dihitung ulang tiap 5 hari bursa (kalender bersama semua aset) memakai HANYA data yang sudah ada saat itu, dengan rumus
yang sama dengan aplikasi: skor = faktor ✔ ÷ (faktor ✔ + faktor ✘) × 100 (50 bila tidak ada faktor berarah).
Target: masuk open t+1, keluar close t+20 (sama dengan Skor Kekuatan).

  A. MANDIRI — rank IC (Spearman) skor vs return 20 hari yang dinormalisasi volatilitas.
     LOLOS = penilaian yang sama dengan Skor Kekuatan (score_model._verdict): IC rata-rata ≥ target, batas bawah
     CI 90% (block bootstrap) > 0, ≥ 4/5 periode positif, Q5 − Q1 > 0. Plus uji acak: skor diacak per tanggal
     200×; IC asli harus di atas persentil 95 acak.
  B. NILAI TAMBAH — di antara ✅ Kandidat (Skor Kekuatan Q4/Q5, out-of-sample), konfluensi ≥ median tanggal itu
     vs di bawah median: selisih return 20 hari. BERGUNA = CI 90% batas bawah > 0 DAN ≥ 4/5 periode positif.
  R. ATURAN PRAKTIS — "lewati ✅ Kandidat yang konfluensinya < 40": rata-rata kandidat tersisa − semua kandidat.
     BERGUNA = CI 90% batas bawah > 0, ≥ 4/5 periode positif, DAN di atas persentil 95 dari 200 pembuangan
     acak dengan porsi yang sama (placebo).
  C. KONDISI PASAR (timing) — return rata-rata seluruh universe saat pilar pasar bersih > 0 vs < 0.
     BERGUNA = CI 95% batas bawah selisih > 0 DAN di atas persentil 95 placebo geser-melingkar. (Informasi; aturan pasar sebelumnya sudah diuji di Regime Lab.)

Faktor yang TIDAK bisa direkonstruksi (riwayat tidak tersedia) dikeluarkan dan dicatat: nada berita, suasana
risiko global (gabungan), dominasi BTC, rasio long/short. Aliran asing memakai fitur foreign flow BEI (ff_5,
ff_streak) dengan rumus bias yang didekati.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
import score_model as sm
import technical_engine as te

logger = logging.getLogger("quantpulse.conflab")

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
REPORT_FILE = CACHE_DIR / "confluence_lab.json"
HORIZON = 20
STEP = 5                     # sampel tiap 5 hari bursa
N_PERM = 200
SEED = 11
LOW_CONF = 40                # aturan R: lewati kandidat dengan konfluensi < 40
VERDICT_USEFUL, VERDICT_NOT, VERDICT_HARM, VERDICT_SMALL = "BERGUNA", "TIDAK TERBUKTI", "MERUGIKAN", "SAMPEL KURANG"

TECH = ("t_ema200", "t_ma", "t_rsi", "t_macd", "t_vol", "t_loc")
FACTOR_NAMES = {
    "t_ema200": "Tren EMA200", "t_ma": "MA20 vs MA50", "t_rsi": "RSI", "t_macd": "MACD", "t_vol": "Volume",
    "t_loc": "Lokasi S/R", "m_flow": "Aliran asing", "m_usdidr": "USD/IDR", "m_comm": "Komoditas",
    "m_funding": "Funding rate", "m_fng": "Fear & Greed (makro)", "k_buyback": "Buyback",
    "p_trend": "Tren indeks (EMA200)", "p_mom": "Momentum indeks 20h", "p_vix": "VIX", "p_fng": "Fear & Greed (pasar)",
}
EXCLUDED = ["Nada berita (riwayat tidak tersedia; di aplikasi hanya informasi)",
            "Suasana risiko global gabungan (tidak direkonstruksi)", "Dominasi BTC & rasio long/short (riwayat tidak tersedia)"]


def _st(b: Any) -> float:
    """bias [-1,1] → status seperti aplikasi (dukungan ≥ 60% / ≤ 40% ⇔ bias ≥ 0,2 / ≤ −0,2)."""
    return np.where(b >= 0.2, 1.0, np.where(b <= -0.2, -1.0, 0.0))


def _clip(x: Any, lo: float = -1.0, hi: float = 1.0) -> Any:
    return np.clip(x, lo, hi)


# =============================================================================
# DATA PASAR BERSAMA (seri harian, index tanggal tz-naive)
# =============================================================================

def _series(df_or_s: Any) -> Optional[pd.Series]:
    if df_or_s is None:
        return None
    s = df_or_s["Close"] if isinstance(df_or_s, pd.DataFrame) else df_or_s
    s = s.astype(float)
    s.index = sm._date_index(s.index)
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_common(asset_class: str, log: Callable[[str], None] = print) -> Dict[str, Optional[pd.Series]]:
    import regime_lab as rlab
    out: Dict[str, Optional[pd.Series]] = {}
    mk = rlab.load_market(asset_class)
    out["index"] = _series(mk.get("index"))
    out["fx"] = _series(mk.get("fx"))
    out["vix"] = rlab._yf_close(["^VIX"])
    if asset_class == "IDX":
        import macro_sentiment_fetcher as msf
        for com, syms in msf.COMMODITY_SYMBOLS.items():
            out[f"com_{com}"] = rlab._yf_close(syms) if syms else None
    if asset_class == "CRYPTO":
        out["fng"] = load_fng_history(log)
    for k, v in out.items():
        log(f"  data {k}: {'—' if v is None else f'{len(v)} hari'}")
    return out


def load_fng_history(log: Callable[[str], None] = print) -> Optional[pd.Series]:
    import macro_sentiment_fetcher as msf
    try:
        payload = msf._http_get_json(msf.URL_FEAR_GREED, "alternative.me", params={"limit": 0, "format": "json"})
        rows = payload.get("data") or []
        s = pd.Series({pd.Timestamp(int(r["timestamp"]), unit="s").normalize(): float(r["value"]) for r in rows})
        return s.sort_index()
    except Exception as exc:  # noqa: BLE001
        log(f"  Fear & Greed historis gagal: {exc}")
        return None


def market_status(common: Dict[str, Optional[pd.Series]], asset_class: str) -> pd.DataFrame:
    """Status pilar kondisi pasar per tanggal (sama untuk semua aset di tanggal itu)."""
    idx = common.get("index")
    if idx is None or idx.empty:
        return pd.DataFrame()
    ema = idx.ewm(span=200, adjust=False).mean()
    chg = (idx / idx.shift(20) - 1) * 100
    m = pd.DataFrame(index=idx.index)
    m["p_trend"] = np.sign(idx - ema)
    m["p_mom"] = np.where(chg > 2, 1.0, np.where(chg < -2, -1.0, 0.0))
    m.loc[chg.isna(), "p_mom"] = np.nan
    vix = common.get("vix")
    if vix is not None:
        v = vix.reindex(m.index, method="ffill")
        m["p_vix"] = np.where(v > 25, -1.0, np.where(v < 15, 1.0, 0.0))
        m.loc[v.isna(), "p_vix"] = np.nan
    fng = common.get("fng")
    if asset_class == "CRYPTO" and fng is not None:
        f = fng.reindex(m.index, method="ffill")
        m["p_fng"] = np.where(f < 25, 1.0, np.where(f > 75, -1.0, 0.0))
        m.loc[f.isna(), "p_fng"] = np.nan
        fb = np.where(f < 25, 1.0, np.where(f > 75, -1.0, _clip((50 - f) / 50)))
        m["m_fng"] = _st(fb)
        m.loc[f.isna(), "m_fng"] = np.nan
    if asset_class == "IDX":
        fx = common.get("fx")
        if fx is not None:
            x = fx.reindex(m.index, method="ffill")
            e20 = x.ewm(span=20, adjust=False).mean()
            chg5 = (x / x.shift(5) - 1) * 100
            b = np.where(x < e20, 0.5, -0.5) + _clip(-chg5 / 1.0, -0.5, 0.5)
            m["m_usdidr"] = _st(_clip(b))
            m.loc[chg5.isna(), "m_usdidr"] = np.nan
    return m


def commodity_bias(s: Optional[pd.Series]) -> Optional[pd.Series]:
    if s is None or s.empty:
        return None
    e20, e50 = s.ewm(span=20, adjust=False).mean(), s.ewm(span=50, adjust=False).mean()
    base = np.where((s > e20) & (e20 > e50), 0.7, np.where((s < e20) & (e20 < e50), -0.7, 0.0))
    chg20 = (s / s.shift(20) - 1) * 100
    b = pd.Series(_clip(base + _clip(chg20 / 10.0, -0.3, 0.3)), index=s.index)
    return pd.Series(_st(b), index=s.index).where(chg20.notna())


# =============================================================================
# FAKTOR PER ASET
# =============================================================================

def asset_frame(ticker: str, df: pd.DataFrame, asset_class: str, extra: Optional[pd.DataFrame],
                comm: Optional[pd.Series], buyback_dates: Sequence[date],
                cfg: te.EngineConfig = te.DEFAULT_CONFIG,
                sample_dates: Optional[pd.DatetimeIndex] = None) -> pd.DataFrame:
    """Status faktor teknikal/makro/katalis per tanggal sampel + target forward."""
    if df is None or len(df) < sm.WARMUP_BARS + HORIZON + 5:
        return pd.DataFrame()
    ind = te.compute_indicators(df, cfg)
    c, o = ind["Close"].astype(float), ind["Open"].astype(float)
    f = pd.DataFrame(index=ind.index)
    f["t_ema200"] = np.sign(c - ind["EMA_200"])
    f["t_ma"] = np.sign(ind["SMA_20"] - ind["SMA_50"])
    rsi = ind["RSI_14"]
    f["t_rsi"] = np.where(rsi >= 70, 0.0, np.where(rsi <= 30, 0.0, np.where(rsi >= 55, 1.0,
                                                                           np.where(rsi <= 45, -1.0, 0.0))))
    f["t_macd"] = np.sign(ind["MACD_HIST"])
    vr = ind["VOL_RATIO"]
    f["t_vol"] = np.where(vr >= 1.5, np.where(c >= o, 1.0, -1.0), 0.0)
    if ind.attrs.get("volume_proxy"):
        f["t_vol"] = 0.0
    # target
    logc = np.log(c.where(c > 0))
    vol20 = logc.diff().rolling(20, min_periods=20).std()
    fwd = np.log(c.shift(-HORIZON) / o.shift(-1))
    f["fwd_ret"] = np.expm1(fwd) * 100
    f["fwd_vadj"] = fwd / (vol20 * math.sqrt(HORIZON))
    # sampel
    # sampel pada KALENDER BERSAMA (tanggal yang sama untuk semua aset) agar tiap tanggal punya penampang lengkap
    if sample_dates is not None:
        dts = sm._date_index(ind.index)
        pos = np.flatnonzero(dts.isin(sample_dates))
        pos = pos[pos >= sm.WARMUP_BARS]
    else:
        pos = np.arange(sm.WARMUP_BARS, len(ind), STEP)
    f = f.iloc[pos].copy()
    # lokasi S/R memakai fungsi aplikasi pada data sampai tanggal itu
    atr = ind["ATR_14"].to_numpy(float)
    loc = []
    for i in pos:
        win = ind.iloc[max(0, i - cfg.sr_lookback - 10): i + 1]
        try:
            lv = te.find_support_resistance(win, cfg)
            sup, res, cl, a = lv.get("support"), lv.get("resistance"), float(c.iloc[i]), atr[i]
            room_up = (res - cl) / a if res and a and res > cl else None
            room_dn = (cl - sup) / a if sup and a and sup < cl else None
            loc.append(-1.0 if room_up is not None and room_up < 1 else 1.0 if room_dn is not None and room_dn < 1.5
                       else 0.0)
        except Exception:  # noqa: BLE001
            loc.append(np.nan)
    f["t_loc"] = loc
    f.index = sm._date_index(f.index)
    # makro & aliran per aset
    if extra is not None and not extra.empty:
        ex = extra.copy()
        ex.index = sm._date_index(ex.index)
        ex = ex[~ex.index.duplicated(keep="last")].reindex(f.index)
        if "ff_streak" in ex:
            streak = ex["ff_streak"]
            b = np.where(streak > 3, 1.0, np.where(streak < -3, -1.0,
                                                   0.6 * np.sign(ex.get("ff_5", 0.0)) + 0.4 * _clip(streak / 4.0)))
            f["m_flow"] = pd.Series(_st(b), index=f.index).where(streak.notna())
        if "fr_7" in ex:
            rate = ex["fr_7"] / 100.0
            b = _clip(-(rate - 0.0001) / (0.0005 - 0.0001))
            f["m_funding"] = pd.Series(_st(b), index=f.index).where(rate.notna())
    if comm is not None:
        f["m_comm"] = comm.reindex(f.index, method="ffill")
    # katalis: buyback 30 hari terakhir
    if asset_class == "IDX":
        bb = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in buyback_dates}))
        if len(bb):
            last = pd.Series(bb, index=bb).reindex(f.index, method="ffill")
            delta = (pd.Series(f.index, index=f.index) - last).dt.days
            f["k_buyback"] = np.where(delta.between(0, 30), -1.0, 0.0)
        else:
            f["k_buyback"] = 0.0
    f["ticker"] = ticker
    return f.reset_index(names="date")


def buyback_dates(codes: Sequence[str], since: date, log: Callable[[str], None] = print) -> Dict[str, List[date]]:
    import catalyst_engine as ce
    out: Dict[str, List[date]] = {}

    def _one(code: str):
        rows, _st_, _err = ce.load_announcements(code, since)
        return code, [date.fromisoformat(r["date"][:10]) for r in rows if ce.classify_title(r.get("title", "")) == "BUYBACK"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        for code, ds in pool.map(_one, codes):
            out[code] = ds
    log(f"  buyback: {sum(1 for v in out.values() if v)} emiten pernah mengumumkan")
    return out


def score_panel(panel: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    st = panel[list(cols)]
    plus = (st == 1).sum(axis=1)
    minus = (st == -1).sum(axis=1)
    n = plus + minus
    return pd.Series(np.where(n > 0, 100 * plus / n.where(n > 0, 1), 50.0), index=panel.index)


# =============================================================================
# STATISTIK
# =============================================================================

def _folds(dates: pd.Series, k: int = 5) -> pd.Series:
    u = np.sort(dates.unique())
    edges = np.array_split(u, k)
    m = {d: i for i, part in enumerate(edges) for d in part}
    return dates.map(m)


def _ci(x: np.ndarray, block: int = max(1, HORIZON // STEP)) -> Tuple[float, float]:
    return sm.block_bootstrap_ci(np.asarray(x, float), block)


def test_standalone(p: pd.DataFrame, score: str = "conf") -> Dict[str, Any]:
    d = p.dropna(subset=["fwd_vadj", "fwd_ret"])
    d = d[d.groupby("date")["ticker"].transform("count") >= sm.MIN_ASSETS].copy()
    d["n_valid"] = d.groupby("date")["fwd_vadj"].transform("count")
    ic = sm.daily_ic(d, score)
    if len(ic) < 30:
        return {"verdict": sm.VERDICT_SMALL, "n_dates": int(len(ic))}
    lo, hi = _ci(ic.to_numpy())
    fold = _folds(pd.Series(ic.index, index=ic.index))
    per = ic.groupby(fold.values).mean()
    q = sm._quintiles(d, score)
    spread = float(q.get(5, np.nan) - q.get(1, np.nan))
    excess = d.assign(ex=d["fwd_ret"] - d.groupby("date")["fwd_ret"].transform("mean"))
    qq = np.minimum(5, np.ceil(d.groupby("date")[score].rank(pct=True, method="first") * 5)).astype(int)
    q5_ex = float(excess[qq == 5].groupby("date")["ex"].mean().mean())
    # uji acak: skor diacak per tanggal
    rng = np.random.default_rng(SEED)
    perm = []
    for _ in range(N_PERM):
        sh = d[["date", "fwd_vadj"]].copy()
        sh["s"] = d.groupby("date")[score].transform(lambda s: rng.permutation(s.to_numpy()))
        perm.append(float(sm.daily_ic(sh, "s").mean()))
    p95 = float(np.percentile(perm, 95))
    verdict = sm._verdict(float(ic.mean()), lo, int((per > 0).sum()), int(per.notna().sum()), spread)
    if verdict == sm.VERDICT_PASS and float(ic.mean()) <= p95:
        verdict = sm.VERDICT_WEAK
    return {"verdict": verdict, "mean_ic": round(float(ic.mean()), 4), "ci": [round(lo, 4), round(hi, 4)],
            "folds_pos": int((per > 0).sum()), "folds": [round(float(x), 4) for x in per],
            "quintiles": {int(k): round(float(v), 3) for k, v in q.items()}, "q5_q1": round(spread, 3),
            "q5_excess": round(q5_ex, 3), "perm_p95": round(p95, 4), "n_dates": int(len(ic)),
            "from": str(ic.index.min().date()), "to": str(ic.index.max().date())}


def _diff_verdict(per_date: pd.Series, placebo_p95: Optional[float] = None) -> Dict[str, Any]:
    per_date = per_date.dropna()
    if len(per_date) < 30:
        return {"verdict": VERDICT_SMALL, "n_dates": int(len(per_date))}
    lo, hi = _ci(per_date.to_numpy())
    fold = _folds(pd.Series(per_date.index, index=per_date.index))
    per = per_date.groupby(fold.values).mean()
    mean = float(per_date.mean())
    ok = lo > 0 and int((per > 0).sum()) >= 4 and (placebo_p95 is None or mean > placebo_p95)
    harm = hi < 0
    return {"verdict": VERDICT_USEFUL if ok else VERDICT_HARM if harm else VERDICT_NOT,
            "mean": round(mean, 3), "ci": [round(lo, 3), round(hi, 3)], "folds_pos": int((per > 0).sum()),
            "folds": [round(float(x), 3) for x in per], "n_dates": int(len(per_date)),
            **({"placebo_p95": round(placebo_p95, 3)} if placebo_p95 is not None else {})}


def test_incremental(p: pd.DataFrame, oos: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if oos is None or oos.empty:
        return {"verdict": VERDICT_SMALL, "note": "Skor Kekuatan out-of-sample tidak tersedia"}, \
               {"verdict": VERDICT_SMALL}
    m = p.merge(oos[["date", "ticker", "q"]], on=["date", "ticker"], how="inner").dropna(subset=["fwd_ret"])
    m["ex"] = m["fwd_ret"] - m.groupby("date")["fwd_ret"].transform("mean")
    cand = m[m["q"] >= 4].copy()
    cand = cand[cand.groupby("date")["ticker"].transform("count") >= 4]
    if cand.empty:
        return {"verdict": VERDICT_SMALL}, {"verdict": VERDICT_SMALL}
    med = cand.groupby("date")["conf"].transform("median")
    hi_ = cand[cand["conf"] >= med].groupby("date")["ex"].mean()
    lo_ = cand[cand["conf"] < med].groupby("date")["ex"].mean()
    b = _diff_verdict(hi_ - lo_)
    b.update({"hi_mean": round(float(hi_.mean()), 3), "lo_mean": round(float(lo_.mean()), 3)})
    # aturan praktis: buang kandidat dengan konfluensi < LOW_CONF
    all_ = cand.groupby("date")["ex"].mean()
    kept = cand[cand["conf"] >= LOW_CONF].groupby("date")["ex"].mean()
    diff = (kept - all_).dropna()
    frac = float((cand["conf"] < LOW_CONF).mean())
    rng = np.random.default_rng(SEED)
    plac = []
    for _ in range(N_PERM):
        drop = rng.random(len(cand)) < frac
        kk = cand[~drop].groupby("date")["ex"].mean()
        plac.append(float((kk - all_).dropna().mean()))
    r = _diff_verdict(diff, float(np.percentile(plac, 95)))
    r.update({"dropped_pct": round(frac * 100, 1)})
    return b, r


def test_market(p: pd.DataFrame, mcols: Sequence[str]) -> Dict[str, Any]:
    cols = [c for c in mcols if c in p]
    if not cols:
        return {"verdict": VERDICT_SMALL}
    d = p.dropna(subset=["fwd_ret"]).copy()
    net = d.groupby("date")[cols].first().sum(axis=1)
    uni = d.groupby("date")["fwd_ret"].mean()
    pos, neg = uni[net > 0], uni[net < 0]
    if len(pos) < 20 or len(neg) < 20:
        return {"verdict": VERDICT_SMALL, "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    rng = np.random.default_rng(SEED)
    block = 3 * max(1, HORIZON // STEP)       # blok 60 hari: rezim pasar panjang → lebih konservatif
    diffs = []
    a, b = pos.to_numpy(), neg.to_numpy()
    for _ in range(2000):
        ia = (rng.integers(0, len(a), size=math.ceil(len(a) / block))[:, None] + np.arange(block)).ravel() % len(a)
        ib = (rng.integers(0, len(b), size=math.ceil(len(b) / block))[:, None] + np.arange(block)).ravel() % len(b)
        diffs.append(a[ia].mean() - b[ib].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])          # 95%: pilar pasar = satu seri, rezim panjang
    # placebo: geser melingkar seri status pasar (pola rezim tetap, kaitan waktu diputus) — seperti Regime Lab
    netv, univ = net.reindex(uni.index).to_numpy(), uni.to_numpy()
    shifts = rng.integers(len(univ) // 10, len(univ) - len(univ) // 10, size=N_PERM)
    plac = []
    for k in shifts:
        sh = np.roll(netv, int(k))
        if (sh > 0).sum() >= 20 and (sh < 0).sum() >= 20:
            plac.append(univ[sh > 0].mean() - univ[sh < 0].mean())
    p95 = float(np.percentile(plac, 95)) if plac else float("nan")
    p05 = float(np.percentile(plac, 5)) if plac else float("nan")
    diff = float(pos.mean() - neg.mean())
    useful = lo > 0 and (not np.isfinite(p95) or diff > p95)
    harm = hi < 0 and (not np.isfinite(p05) or diff < p05)
    return {"verdict": VERDICT_USEFUL if useful else VERDICT_HARM if harm else VERDICT_NOT,
            "placebo_p95": round(p95, 3),
            "pos_mean": round(float(pos.mean()), 3), "neg_mean": round(float(neg.mean()), 3),
            "diff": round(float(pos.mean() - neg.mean()), 3), "ci": [round(float(lo), 3), round(float(hi), 3)],
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}


def factor_ic(p: pd.DataFrame, cols: Sequence[str]) -> List[Dict[str, Any]]:
    """Eksplorasi: IC tiap faktor sendiri-sendiri (bukan dasar keputusan)."""
    out = []
    d = p.dropna(subset=["fwd_vadj"])
    for col in cols:
        if col not in d or d[col].nunique(dropna=True) < 2:
            continue
        x = d[["date", col, "fwd_vadj"]].dropna()
        x = x[x.groupby("date")[col].transform("nunique") > 1]
        if x["date"].nunique() < 30:
            continue
        ic = sm.daily_ic(x, col)
        lo, hi = _ci(ic.to_numpy())
        out.append({"factor": FACTOR_NAMES.get(col, col), "mean_ic": round(float(ic.mean()), 4),
                    "ci": [round(lo, 4), round(hi, 4)], "n_dates": int(len(ic))})
    return sorted(out, key=lambda r: r["mean_ic"], reverse=True)


# =============================================================================
# ORKESTRATOR
# =============================================================================

def run(asset_class: str = "IDX", log: Callable[[str], None] = print,
        loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None) -> Dict[str, Any]:
    started = time.time()
    loader = loader or bt.load_history
    model = sm.get_saved_model(asset_class, "1d") or {}
    universe = model.get("universe") or bt.LARGE_UNIVERSE.get(asset_class, [])
    log(f"1/6 Histori harga {len(universe)} aset…")
    frames: Dict[str, pd.DataFrame] = {}

    def _one(t: str):
        try:
            return t, loader(t, "1d")[0]
        except Exception:  # noqa: BLE001
            return t, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        for t, df in pool.map(_one, universe):
            if df is not None and len(df) >= sm.WARMUP_BARS + HORIZON + 5:
                frames[t] = df
    if len(frames) < sm.MIN_ASSETS:
        return {"error": f"Hanya {len(frames)} aset dengan histori cukup."}
    starts = [sm._date_index(df.index)[sm.WARMUP_BARS - 40] for df in frames.values()]
    ends = [sm._date_index(df.index)[-1] for df in frames.values()]
    log("2/6 Data aliran dana (foreign flow / funding)…")
    extras, notes = sm._load_extras(asset_class, list(frames), min(starts).date(), max(ends).date())
    extras = extras or {}
    log("3/6 Data pasar bersama…")
    common = load_common(asset_class, log)
    mstat = market_status(common, asset_class)
    bbs: Dict[str, List[date]] = {}
    comm_map: Dict[str, Optional[pd.Series]] = {}
    if asset_class == "IDX":
        import macro_sentiment_fetcher as msf
        log("4/6 Pengumuman buyback BEI…")
        bbs = buyback_dates([t.replace(".JK", "") for t in frames], min(starts).date(), log)
        for com in msf.COMMODITY_SYMBOLS:
            comm_map[com] = commodity_bias(common.get(f"com_{com}"))
    log("5/6 Menghitung konfluensi per tanggal…")
    parts = []
    all_dates = sm._date_index(pd.DatetimeIndex(sorted(set().union(*[set(sm._date_index(df.index))
                                                                     for df in frames.values()]))))
    grid = all_dates[::STEP]
    for i, (t, df) in enumerate(frames.items(), start=1):
        code = t.replace(".JK", "")
        com = None
        if asset_class == "IDX":
            import macro_sentiment_fetcher as msf
            com = comm_map.get(msf.IDX_COMMODITY_MAP.get(code, ""))
        fr = asset_frame(t, df, asset_class, extras.get(t), com, bbs.get(code, []), sample_dates=grid)
        if not fr.empty:
            parts.append(fr)
        if i % 20 == 0:
            log(f"    {i}/{len(frames)}")
    p = pd.concat(parts, ignore_index=True)
    if not mstat.empty:
        ms = mstat.copy()
        ms.index = sm._date_index(ms.index)
        p = p.merge(ms, left_on="date", right_index=True, how="left")
    mcols = [c for c in ("p_trend", "p_mom", "p_vix", "p_fng") if c in p]
    asset_cols = [c for c in (*TECH, "m_flow", "m_usdidr", "m_comm", "m_funding", "m_fng", "k_buyback") if c in p]
    p["conf"] = score_panel(p, asset_cols + mcols)
    log("6/6 Uji…")
    oos = pd.DataFrame()
    try:
        panel, feats = sm.build_panel(frames, HORIZON, extras=extras or None)
        oos = sm.oos_scores(panel, feats, HORIZON)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"Skor Kekuatan out-of-sample gagal dihitung: {exc}")
    a = test_standalone(p)
    b, r = test_incremental(p, oos)
    c = test_market(p, mcols)
    rep = {"asset_class": asset_class, "generated": datetime.now(timezone.utc).isoformat(),
           "n_assets": len(frames), "n_rows": int(len(p)), "step_days": STEP, "horizon": HORIZON,
           "factors_used": [FACTOR_NAMES.get(x, x) for x in asset_cols + mcols], "excluded": EXCLUDED,
           "notes": notes, "A_standalone": a, "B_incremental": b, "R_rule_low_conf": r, "C_market": c,
           "factor_ic": factor_ic(p, asset_cols), "elapsed_s": round(time.time() - started, 1)}
    try:
        store = json.loads(REPORT_FILE.read_text(encoding="utf-8")) if REPORT_FILE.exists() else {}
    except (OSError, ValueError):
        store = {}
    store[asset_class] = rep
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(store, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return rep


def print_report(r: Dict[str, Any]) -> None:
    if r.get("error"):
        print("GAGAL:", r["error"])
        return
    print(f"\n=== KONFLUENSI LAB · {r['asset_class']} · {r['n_assets']} aset · {r['n_rows']} sampel ===")
    a = r["A_standalone"]
    print(f"A. Mandiri: IC {a.get('mean_ic')} CI {a.get('ci')} · {a.get('folds_pos')}/5 periode · Q5−Q1 "
          f"{a.get('q5_q1')} · acak p95 {a.get('perm_p95')} → {a.get('verdict')}")
    b = r["B_incremental"]
    print(f"B. Nilai tambah di ✅ Kandidat: tinggi {b.get('hi_mean')} vs rendah {b.get('lo_mean')} · selisih "
          f"{b.get('mean')} CI {b.get('ci')} · {b.get('folds_pos')}/5 → {b.get('verdict')}")
    rr = r["R_rule_low_conf"]
    print(f"R. Lewati kandidat konfluensi < {LOW_CONF} ({rr.get('dropped_pct')}% dibuang): {rr.get('mean')} CI "
          f"{rr.get('ci')} · placebo p95 {rr.get('placebo_p95')} · {rr.get('folds_pos')}/5 → {rr.get('verdict')}")
    c = r["C_market"]
    print(f"C. Pilar pasar: positif {c.get('pos_mean')} vs negatif {c.get('neg_mean')} · selisih {c.get('diff')} "
          f"CI {c.get('ci')} → {c.get('verdict')}")
    print("Eksplorasi IC per faktor:", ", ".join(f"{x['factor']} {x['mean_ic']:+.3f}" for x in r["factor_ic"]))
    for n in r.get("notes", []):
        print("  catatan:", n)


if __name__ == "__main__":
    ac = (sys.argv[1] if len(sys.argv) > 1 else "IDX").upper()
    rep = run(ac)
    print_report(rep)
    print(f"\nLaporan: {REPORT_FILE} · {rep.get('elapsed_s', '?')} detik")
