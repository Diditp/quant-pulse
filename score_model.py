"""
score_model.py
==============

QuantPulse — Teknikal v2: skor screener yang DILATIH dari data (riset, timeframe 1d).

Kenapa ada modul ini
--------------------
Skor SOP lama menjumlahkan centang dengan bobot tebakan; backtest menunjukkan AUC ≈ 0.50.
Modul ini menguji pendekatan yang lebih jujur untuk tugas screener — MENGURUTKAN aset:

1. Fitur angka (bukan centang), semuanya kausal (hanya data s.d. close hari t):
   momentum 20/60/120 hari (disesuaikan volatilitas), reversal 5 hari, jarak ke EMA200 / SMA20
   dalam ATR, kemiringan EMA200, SMA50 vs EMA200, RSI, ADX, rasio volume, rezim ATR,
   posisi di range 20 hari, MACD histogram, volatilitas 20 hari, jarak ke high 250 hari.
2. Normalisasi lintas aset: tiap fitur di-ranking per tanggal di antara aset satu kelas → [-0.5, 0.5].
3. Target: return H hari ke depan (entry OPEN besok, exit CLOSE hari t+H), dibagi volatilitas →
   label 1 bila di atas median aset lain pada tanggal yang sama (outperform).
4. Model: regresi logistik L2 (numpy, tanpa dependensi baru), dilatih ulang tiap 63 hari secara
   walk-forward (expanding window) dengan PURGE H hari agar label train tidak bocor ke periode test.
5. Evaluasi HANYA out-of-sample:
     Rank IC  = korelasi Spearman skor vs return ke depan, per tanggal → rata-rata (+ CI 90% block bootstrap)
     Stabilitas = IC per 5 periode berurutan
     Quintile = rata-rata return 20% teratas vs 20% terbawah (net biaya untuk Q5)
     AUC      = skor vs label outperform
   Pembanding: momentum 120 hari sederhana (tanpa model). Model harus mengalahkan ini agar berarti.

Verdict:
    LOLOS        IC ≥ 0.03, batas bawah CI > 0, ≥4/5 periode positif, Q5 > Q1
    LEMAH        IC > 0 dan batas bawah CI > 0, tapi belum memenuhi target
    TIDAK LOLOS  selain itu
    SAMPEL KURANG  < 120 tanggal out-of-sample atau < 6 aset

Modul ini TIDAK mengubah skor screener. Hasil (koefisien + verdict) disimpan ke
.qp_cache/score_v2.json untuk dipakai nanti hanya bila LOLOS.

Kontrak publik:
    rep = run_score_model(tickers, "1d", horizon=20, progress=None, loader=None, save=True)
    panel = build_panel({ticker: df_ohlcv}, horizon)        # untuk pengujian
    model = get_saved_model("CRYPTO", "1d")
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
import technical_engine as te
from macro_sentiment_fetcher import normalize_ticker

logger = logging.getLogger("quantpulse.score_model")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

MODEL_VERSION = 1
MODEL_FILE = bt.CACHE_DIR / "score_v2.json"

# Fitur: (kolom, label UI)
FEATURES: Tuple[Tuple[str, str], ...] = (
    ("mom_20", "Momentum 20 hari"),
    ("mom_60", "Momentum 60 hari"),
    ("mom_120", "Momentum 120 hari (tanpa 5 hari terakhir)"),
    ("rev_5", "Return 5 hari (reversal)"),
    ("dist_ema200", "Jarak ke EMA200 (ATR)"),
    ("ema200_slope", "Kemiringan EMA200"),
    ("sma50_vs_200", "SMA50 vs EMA200 (ATR)"),
    ("dist_sma20", "Jarak ke SMA20 (ATR)"),
    ("rsi", "RSI 14"),
    ("adx", "ADX 14"),
    ("vol_ratio", "Rasio volume vs SMA20"),
    ("atr_regime", "ATR% vs rata-ratanya"),
    ("range_pos", "Posisi di range 20 hari"),
    ("macd_hist", "MACD histogram (ATR)"),
    ("vol_20", "Volatilitas 20 hari"),
    ("hi_250", "Jarak ke high 250 hari"),
)
FEATURE_COLS: List[str] = [f for f, _ in FEATURES]
FEATURE_LABELS: Dict[str, str] = dict(FEATURES)
# Fitur tambahan khusus kelas aset (disuntikkan lewat `extras`), mis. foreign flow IDX
EXTRA_FEATURE_LABELS: Dict[str, str] = {
    "ff_5": "Foreign net 5 hari (÷ nilai transaksi)",
    "ff_20": "Foreign net 20 hari (÷ nilai transaksi)",
    "ff_streak": "Streak net buy/sell asing",
}
EXTRA_FEATURE_LABELS.update({
    "fr_7": "Funding rate rata-rata 7 hari",
    "fr_30": "Funding rate rata-rata 30 hari",
    "fr_chg": "Perubahan funding (7h − 30h)",
})
FEATURE_LABELS.update(EXTRA_FEATURE_LABELS)
# Semua fitur tambahan (diuji dengan vs tanpa). Nama lama FLOW_COLS dipertahankan untuk kompatibilitas.
FLOW_COLS: Tuple[str, ...] = ("ff_5", "ff_20", "ff_streak", "fr_7", "fr_30", "fr_chg")
EXTRA_NAME: Dict[str, str] = {"IDX": "Foreign flow", "CRYPTO": "Funding rate"}
BASELINE_FEATURE = "mom_120"

WARMUP_BARS = 260
MIN_ASSETS = 6
MIN_OOS_DATES = 120
RETRAIN_EVERY = 63
INITIAL_TRAIN_FRACTION = 0.40
MIN_TRAIN_DATES = 250
N_FOLDS = 5
L2_STRENGTH = 0.01          # λ = L2_STRENGTH × n_baris (fitur sudah berskala unit)
TARGET_IC = 0.03
T90 = {2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943}   # t(0.95, df) → CI 90% dua sisi

VERDICT_PASS, VERDICT_WEAK, VERDICT_FAIL, VERDICT_SMALL = "LOLOS", "LEMAH", "TIDAK LOLOS", "SAMPEL KURANG"


# =============================================================================
# FITUR & TARGET
# =============================================================================

def _date_index(idx: pd.Index) -> pd.DatetimeIndex:
    di = pd.DatetimeIndex(idx)
    if di.tz is not None:
        di = di.tz_localize(None)
    return di.normalize()


def compute_features(df: pd.DataFrame, horizon: int, eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG,
                     extra: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Fitur kausal + target forward untuk satu ticker. Index = tanggal (tz-naive)."""
    if df is None or len(df) < WARMUP_BARS + horizon + 5:
        return pd.DataFrame()
    ind = te.compute_indicators(df, eng_cfg)
    c, o, h = ind["Close"].astype(float), ind["Open"].astype(float), ind["High"].astype(float)
    logc = np.log(c.where(c > 0))
    r1 = logc.diff()
    vol20 = r1.rolling(20, min_periods=20).std()
    vol60 = r1.rolling(60, min_periods=60).std()
    atr = ind["ATR_14"].replace(0, np.nan)
    ema = ind["EMA_200"]

    f = pd.DataFrame(index=ind.index)
    f["mom_20"] = (logc - logc.shift(20)) / (vol20 * math.sqrt(20))
    f["mom_60"] = (logc - logc.shift(60)) / (vol60 * math.sqrt(60))
    f["mom_120"] = (logc.shift(5) - logc.shift(120)) / (vol60 * math.sqrt(115))
    f["rev_5"] = (logc - logc.shift(5)) / (vol20 * math.sqrt(5))
    f["dist_ema200"] = (c - ema) / atr
    f["ema200_slope"] = (ema / ema.shift(20) - 1.0) / (ind["ATR_PCT"] / 100.0)
    f["sma50_vs_200"] = (ind["SMA_50"] - ema) / atr
    f["dist_sma20"] = (c - ind["SMA_20"]) / atr
    f["rsi"] = ind["RSI_14"]
    f["adx"] = ind["ADX_14"]
    vr = ind["VOL_RATIO"].where(ind["VOL_RATIO"] > 0)
    # Forex yfinance tanpa volume → engine memakai proxy True Range (duplikat atr_regime) → tidak dipakai
    f["vol_ratio"] = np.nan if ind.attrs.get("volume_proxy") else np.log(vr)
    f["atr_regime"] = np.log(ind["ATR_PCT"] / ind["ATR_PCT_AVG"])
    rng = (ind["HH_20"] - ind["LL_20"]).replace(0, np.nan)
    f["range_pos"] = (c - ind["LL_20"]) / rng
    f["macd_hist"] = ind["MACD_HIST"] / atr
    f["vol_20"] = np.log(vol20.where(vol20 > 0))
    f["hi_250"] = c / h.rolling(250, min_periods=200).max() - 1.0

    # Target: entry OPEN t+1, exit CLOSE t+H (tidak bisa dieksekusi di close t yang sama)
    entry = o.shift(-1)
    exit_ = c.shift(-horizon)
    fwd = np.log(exit_ / entry)
    f["fwd_ret"] = np.expm1(fwd) * 100.0                    # % sederhana
    f["fwd_vadj"] = fwd / (vol20 * math.sqrt(horizon))      # dinormalisasi volatilitas

    f = f.replace([np.inf, -np.inf], np.nan)
    f = f.iloc[WARMUP_BARS:]
    f.index = _date_index(f.index)
    f = f[~f.index.duplicated(keep="last")]
    if extra is not None and not extra.empty:
        ex = extra.copy()
        ex.index = _date_index(ex.index)
        ex = ex[~ex.index.duplicated(keep="last")]
        for col in ex.columns:
            f[col] = ex[col].reindex(f.index)     # tanggal yang sama (data flow hari t dirilis setelah close t)
    return f


def build_panel(frames: Dict[str, pd.DataFrame], horizon: int,
                eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG,
                extras: Optional[Dict[str, pd.DataFrame]] = None) -> Tuple[pd.DataFrame, List[str]]:
    """Gabung fitur semua ticker → panel long (date, ticker). Fitur di-ranking per tanggal ke [-0.5, 0.5]."""
    parts = []
    for t, df in frames.items():
        f = compute_features(df, horizon, eng_cfg, (extras or {}).get(t))
        if not f.empty:
            f["ticker"] = t
            parts.append(f.reset_index(names="date"))
    if not parts:
        return pd.DataFrame(), []
    panel = pd.concat(parts, ignore_index=True)
    # Buang fitur yang tidak tersedia untuk kelas ini (mis. volume Forex dari yfinance = 0)
    candidates = FEATURE_COLS + [c for c in EXTRA_FEATURE_LABELS if c in panel.columns]
    usable = [col for col in candidates if panel[col].notna().mean() >= 0.5]
    g = panel.groupby("date")
    for col in usable:
        n = g[col].transform("count")
        panel[col] = ((g[col].rank(pct=True) - 0.5 / n) - 0.5).where(n >= 2)   # ≈ [-0.5, 0.5]
        panel[col] = panel[col].fillna(0.0)
    panel["n_assets"] = g["ticker"].transform("count")
    return panel, usable


def _add_labels(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel[panel["fwd_vadj"].notna()].copy()
    g = p.groupby("date")
    p["n_valid"] = g["fwd_vadj"].transform("count")
    p["label"] = (p["fwd_vadj"] > g["fwd_vadj"].transform("median")).astype(float)
    return p


# =============================================================================
# MODEL (logistik L2, numpy)
# =============================================================================

def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = L2_STRENGTH, iters: int = 30) -> np.ndarray:
    """Newton–IRLS dengan penalti L2 (intercept tidak dipenalti). Return w (p+1,), w[0] = intercept."""
    n, p = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(p + 1)
    lam = l2 * n
    pen = np.full(p + 1, lam)
    pen[0] = 0.0
    for _ in range(iters):
        z = np.clip(Xb @ w, -30, 30)
        pr = 1.0 / (1.0 + np.exp(-z))
        W = pr * (1 - pr) + 1e-9
        grad = Xb.T @ (pr - y) + pen * w
        H = (Xb * W[:, None]).T @ Xb + np.diag(pen + 1e-8)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return w


def _design(panel: pd.DataFrame, feats: List[str]) -> np.ndarray:
    return panel[feats].to_numpy(dtype=float) * math.sqrt(12.0)   # rank seragam → varians ≈ 1


def predict(panel: pd.DataFrame, feats: List[str], w: np.ndarray) -> np.ndarray:
    return w[0] + _design(panel, feats) @ w[1:]


# =============================================================================
# METRIK
# =============================================================================

def daily_ic(df: pd.DataFrame, score_col: str, target_col: str = "fwd_vadj") -> pd.Series:
    """Spearman per tanggal (Pearson atas ranking)."""
    d = df[["date", score_col, target_col]].dropna()
    g = d.groupby("date")
    rs = g[score_col].rank()
    rt = g[target_col].rank()
    tmp = pd.DataFrame({"date": d["date"], "a": rs - g[score_col].transform(lambda s: (len(s) + 1) / 2),
                        "b": rt - g[target_col].transform(lambda s: (len(s) + 1) / 2)})
    tmp["ab"], tmp["aa"], tmp["bb"] = tmp.a * tmp.b, tmp.a ** 2, tmp.b ** 2
    s = tmp.groupby("date")[["ab", "aa", "bb"]].sum()
    ic = s["ab"] / np.sqrt(s["aa"] * s["bb"])
    return ic.replace([np.inf, -np.inf], np.nan).dropna()


def block_bootstrap_ci(x: np.ndarray, block: int, iters: int = 2000, level: float = 0.90,
                       seed: int = 42) -> Tuple[float, float]:
    """CI rata-rata dengan circular block bootstrap (deret IC berautokorelasi karena horizon tumpang-tindih)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return float("nan"), float("nan")
    block = int(max(1, min(block, n // 4)))
    n_blocks = int(math.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(iters, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = x[idx.reshape(iters, -1)[:, :n]].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def _quintiles(df: pd.DataFrame, score_col: str) -> pd.Series:
    d = df[df["n_valid"] >= 5][["date", score_col, "fwd_ret"]].dropna()
    q = d.groupby("date")[score_col].rank(pct=True, method="first")
    d = d.assign(q=np.minimum(5, np.ceil(q * 5)).astype(int))
    per_date = d.groupby(["date", "q"])["fwd_ret"].mean().unstack()
    return per_date.mean()


def calibration(oos: pd.DataFrame, score_col: str = "score_model", horizon: int = 20) -> Dict[str, Any]:
    """Peluang historis per kuintil (out-of-sample): seberapa sering di atas MEDIAN universe pada tanggal yang
    sama (acak = 50%), seberapa sering naik, selisih rata-rata vs universe, median & 10% terburuk return
    `horizon` hari (masuk open t+1, tanpa SL, sebelum biaya). `beat_mean` disimpan untuk referensi — return
    condong ke kanan (sedikit lonjakan besar) sehingga "kalahkan rata-rata" < 50% bahkan untuk aset acak."""
    d = oos[oos["n_valid"] >= 5][["date", score_col, "fwd_ret"]].dropna() if "n_valid" in oos else \
        oos[["date", score_col, "fwd_ret"]].dropna()
    if d.empty:
        return {}
    pct = d.groupby("date")[score_col].rank(pct=True, method="first")
    d = d.assign(q=np.minimum(5, np.ceil(pct * 5)).astype(int))
    d["excess"] = d["fwd_ret"] - d.groupby("date")["fwd_ret"].transform("mean")
    d["vs_med"] = d["fwd_ret"] - d.groupby("date")["fwd_ret"].transform("median")
    by_q: Dict[str, Dict[str, Any]] = {}
    for q, g in d.groupby("q"):
        by_q[str(int(q))] = {
            "beat": round(float((g["vs_med"] > 0).mean() * 100), 1),          # di atas median (acak = 50%)
            "beat_mean": round(float((g["excess"] > 0).mean() * 100), 1),
            "up": round(float((g["fwd_ret"] > 0).mean() * 100), 1),
            "excess": round(float(g.groupby("date")["excess"].mean().mean()), 2),
            "median": round(float(g["fwd_ret"].median()), 2),
            "p10": round(float(g["fwd_ret"].quantile(0.10)), 2),
            "n": int(len(g)),
        }
    return {"horizon": int(horizon), "by_q": by_q, "n_dates": int(d["date"].nunique()), "beat_basis": "median",
            "note": "out-of-sample walk-forward · masuk open t+1 · tanpa stop loss · sebelum biaya"}


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    return bt.score_auc(np.asarray(score, float), np.asarray(label, int))


def _verdict(mean_ic: float, ci_lo: float, folds_pos: int, folds_valid: int, spread: float) -> str:
    if not np.isfinite(mean_ic):
        return VERDICT_SMALL
    if (mean_ic >= TARGET_IC and ci_lo > 0 and folds_valid >= 4 and folds_pos >= min(4, folds_valid)
            and spread > 0):
        return VERDICT_PASS
    if mean_ic > 0 and ci_lo > 0:
        return VERDICT_WEAK
    return VERDICT_FAIL


# =============================================================================
# LAPORAN
# =============================================================================

@dataclass
class ScoreModelReport:
    key: str
    asset_class: str
    timeframe: str
    horizon: int
    summary: Dict[str, Dict[str, Any]]          # {"model": {...}, "baseline": {...}}
    folds: pd.DataFrame
    quintiles: pd.DataFrame
    features: pd.DataFrame
    recommended: Optional[str]
    errors: Dict[str, str]
    elapsed_s: float
    n_assets: int = 0
    oos_start: Optional[str] = None
    oos_end: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    model: Optional[Dict[str, Any]] = None


def _summary(oos: pd.DataFrame, score_col: str, horizon: int, cost: float, fold_ids: pd.Series) -> Dict[str, Any]:
    ic = daily_ic(oos, score_col)
    if len(ic) < MIN_OOS_DATES:
        return {"verdict": VERDICT_SMALL, "mean_ic": None, "n_dates": int(len(ic))}
    fold_of_date = fold_ids.reindex(ic.index)
    fold_ic = ic.groupby(fold_of_date).mean()
    # CI: ambil yang lebih lebar antara block bootstrap dan interval-t atas rata-rata periode.
    # (Uji data acak: bootstrap saja terlalu sempit karena IC berautokorelasi kuat.)
    lo, hi = block_bootstrap_ci(ic.to_numpy(), block=2 * horizon)
    fv = fold_ic.dropna().to_numpy()
    if len(fv) >= 3:
        half = T90.get(len(fv) - 1, 1.645) * float(np.std(fv, ddof=1)) / math.sqrt(len(fv))
        lo, hi = min(lo, float(fv.mean()) - half), max(hi, float(fv.mean()) + half)
    folds_valid = int(fold_ic.notna().sum())
    folds_pos = int((fold_ic > 0).sum())
    qs = _quintiles(oos, score_col)
    q1, q5 = float(qs.get(1, np.nan)), float(qs.get(5, np.nan))
    spread = q5 - q1
    universe = float(oos.groupby("date")["fwd_ret"].mean().mean())
    mean_ic = float(ic.mean())
    return {
        "verdict": _verdict(mean_ic, lo, folds_pos, folds_valid, spread),
        "mean_ic": round(mean_ic, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        "ic_pos_share": round(float((ic > 0).mean()), 3), "n_dates": int(len(ic)),
        "folds_pos": folds_pos, "folds_valid": folds_valid,
        "auc": round(_auc(oos[score_col].to_numpy(), oos["label"].to_numpy()), 4),
        "q1": round(q1, 3), "q5": round(q5, 3), "spread": round(spread, 3),
        "q5_net": round(q5 - cost, 3), "q5_excess": round(q5 - universe, 3), "universe": round(universe, 3),
        "fold_ic": {int(k): round(float(v), 4) for k, v in fold_ic.items() if np.isfinite(v)},
    }


def walk_forward(p: pd.DataFrame, feats: List[str], horizon: int, first_test: int) -> List[np.ndarray]:
    """Isi kolom p["score_model"] out-of-sample (in-place). Latih ulang tiap RETRAIN_EVERY tanggal;
    purge `horizon` tanggal sebelum test. `p` = panel berlabel (_add_labels)."""
    dates = np.sort(p["date"].unique())
    n = len(dates)
    date_pos = pd.Series(np.arange(n), index=pd.DatetimeIndex(dates))
    p["dpos"] = date_pos.reindex(pd.DatetimeIndex(p["date"])).to_numpy()
    p["score_model"] = np.nan
    coefs: List[np.ndarray] = []
    for s in range(first_test, n, RETRAIN_EVERY):
        tr = p[p["dpos"] < s - horizon]
        te_mask = (p["dpos"] >= s) & (p["dpos"] < s + RETRAIN_EVERY)
        if len(tr) < 200 or not te_mask.any():
            continue
        w = fit_logistic(_design(tr, feats), tr["label"].to_numpy())
        coefs.append(w)
        p.loc[te_mask, "score_model"] = predict(p[te_mask], feats, w)
    return coefs


def oos_scores(panel: pd.DataFrame, feats: List[str], horizon: int) -> pd.DataFrame:
    """Skor model out-of-sample per (date, ticker) — persis seperti evaluasi Skor Kekuatan.
    Kosong bila sampel kurang. Kolom: date, ticker, score_model, q (kuintil 1–5 per tanggal)."""
    if panel.empty or not feats:
        return pd.DataFrame()
    p = _add_labels(panel)
    p = p[p["n_valid"] >= MIN_ASSETS]
    n = p["date"].nunique()
    first_test = max(MIN_TRAIN_DATES, int(n * INITIAL_TRAIN_FRACTION))
    if n - first_test < MIN_OOS_DATES:
        return pd.DataFrame()
    walk_forward(p, feats, horizon, first_test)
    oos = p.loc[p["score_model"].notna(), ["date", "ticker", "score_model"]].copy()
    oos["q"] = _quintiles_of(oos)
    return oos.reset_index(drop=True)


def _quintiles_of(oos: pd.DataFrame) -> pd.Series:
    pct = oos.groupby("date")["score_model"].rank(pct=True, method="first")
    return np.minimum(5, np.ceil(pct * 5)).astype(int)


def evaluate_panel(panel: pd.DataFrame, feats: List[str], horizon: int, cost_pct: float,
                   asset_class: str = "?", timeframe: str = "1d") -> ScoreModelReport:
    """Walk-forward + evaluasi out-of-sample atas panel siap pakai (dipakai juga oleh tes sintetis)."""
    started = time.time()
    key = f"{asset_class}|{timeframe}"
    notes: List[str] = []
    empty = ScoreModelReport(key, asset_class, timeframe, horizon, {}, pd.DataFrame(), pd.DataFrame(),
                             pd.DataFrame(), None, {}, 0.0, notes=notes)
    if panel.empty or not feats:
        notes.append("Panel kosong — tidak ada histori yang cukup panjang.")
        return empty
    p = _add_labels(panel)
    p = p[p["n_valid"] >= MIN_ASSETS]
    dates = np.sort(p["date"].unique())
    n = len(dates)
    first_test = max(MIN_TRAIN_DATES, int(n * INITIAL_TRAIN_FRACTION))
    if n - first_test < MIN_OOS_DATES:
        notes.append(f"Hanya {n} tanggal dengan ≥{MIN_ASSETS} aset — butuh ≥{first_test + MIN_OOS_DATES}.")
        empty.summary = {"model": {"verdict": VERDICT_SMALL}, "baseline": {"verdict": VERDICT_SMALL}}
        empty.n_assets = int(p["ticker"].nunique())
        return empty

    coefs = walk_forward(p, feats, horizon, first_test)
    oos = p[p["score_model"].notna()].copy()
    oos["score_base"] = oos[BASELINE_FEATURE] if BASELINE_FEATURE in feats else np.nan

    oos_dates = np.sort(oos["date"].unique())
    edges = [oos_dates[int(len(oos_dates) * i / N_FOLDS)] for i in range(1, N_FOLDS)]
    fold_ids = pd.Series(np.searchsorted(np.array(edges), oos_dates, side="right"),
                         index=pd.DatetimeIndex(oos_dates))

    summ = {"model": _summary(oos, "score_model", horizon, cost_pct, fold_ids),
            "baseline": _summary(oos, "score_base", horizon, cost_pct, fold_ids)}

    # Tabel per periode
    fold_rows = []
    for k in range(N_FOLDS):
        ds = fold_ids.index[fold_ids.to_numpy() == k]
        if len(ds) == 0:
            continue
        fold_rows.append({"fold": k + 1, "start": str(ds.min().date()), "end": str(ds.max().date()),
                          "n_dates": int(len(ds)),
                          "ic_model": summ["model"].get("fold_ic", {}).get(k),
                          "ic_base": summ["baseline"].get("fold_ic", {}).get(k)})
    folds = pd.DataFrame(fold_rows)

    qm, qb = _quintiles(oos, "score_model"), _quintiles(oos, "score_base")
    quint = pd.DataFrame({"quintile": [f"Q{i}" for i in range(1, 6)],
                          "model": [round(float(qm.get(i, np.nan)), 3) for i in range(1, 6)],
                          "baseline": [round(float(qb.get(i, np.nan)), 3) for i in range(1, 6)]})

    # Model final (semua data) + IC univariat tiap fitur
    w_final = fit_logistic(_design(p, feats), p["label"].to_numpy())
    feat_rows = []
    for j, col in enumerate(feats):
        ic = daily_ic(oos, col)
        fi = ic.groupby(fold_ids.reindex(ic.index)).mean()
        feat_rows.append({"feature": col, "label": FEATURE_LABELS.get(col, col),
                          "ic_oos": round(float(ic.mean()), 4) if len(ic) else None,
                          "folds_pos": int((fi > 0).sum()), "folds_valid": int(fi.notna().sum()),
                          "coef": round(float(w_final[j + 1]), 4)})
    features = pd.DataFrame(feat_rows).sort_values("ic_oos", ascending=False, key=lambda s: s.abs(),
                                                    na_position="last").reset_index(drop=True)

    m, b = summ["model"], summ["baseline"]
    recommended = None
    if m.get("verdict") == VERDICT_PASS and (b.get("mean_ic") is None or m["mean_ic"] >= b["mean_ic"]):
        recommended = "model"
    elif b.get("verdict") == VERDICT_PASS:
        recommended = "baseline"
        notes.append("Momentum sederhana lebih baik dari model — pakai yang sederhana.")
    if m.get("mean_ic") is not None and b.get("mean_ic") is not None and m["mean_ic"] < b["mean_ic"]:
        notes.append("Model kalah dari pembanding momentum 120 hari.")
    if m.get("q5_net") is not None and m["q5_net"] <= 0:
        notes.append("Return 20% teratas tidak menutup biaya transaksi.")
    if len(coefs) > 1:
        sd = np.std(np.vstack(coefs)[:, 1:], axis=0)
        if float(np.median(sd)) > 0.15:
            notes.append("Bobot model berubah-ubah antar pelatihan ulang — sinyal tidak stabil.")

    model = {"version": MODEL_VERSION, "features": feats, "intercept": float(w_final[0]),
             "coef": [float(x) for x in w_final[1:]], "horizon": horizon, "baseline_feature": BASELINE_FEATURE,
             "trained_until": str(pd.Timestamp(dates[-1]).date())}
    cal = calibration(oos, "score_model", horizon)
    if cal:
        model["calibration"] = {**cal, "oos": [str(pd.Timestamp(oos_dates[0]).date()),
                                               str(pd.Timestamp(oos_dates[-1]).date())],
                                "computed": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return ScoreModelReport(key, asset_class, timeframe, horizon, summ, folds, quint, features, recommended,
                            {}, round(time.time() - started, 2), n_assets=int(p["ticker"].nunique()),
                            oos_start=str(pd.Timestamp(oos_dates[0]).date()),
                            oos_end=str(pd.Timestamp(oos_dates[-1]).date()), notes=notes, model=model)


# =============================================================================
# PERSISTENSI
# =============================================================================

def _read_store() -> Dict[str, Any]:
    try:
        data = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
        return data if data.get("version") == MODEL_VERSION else {"version": MODEL_VERSION, "models": {}}
    except Exception:
        return {"version": MODEL_VERSION, "models": {}}


def save_report(rep: ScoreModelReport) -> bool:
    if not rep.model:
        return False
    try:
        store = _read_store()
        store["models"][rep.key] = {
            **rep.model, "summary": {k: {kk: vv for kk, vv in v.items() if kk != "fold_ic"}
                                     for k, v in rep.summary.items()},
            "recommended": rep.recommended, "n_assets": rep.n_assets,
            "oos": [rep.oos_start, rep.oos_end],
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return _write_store(store)
    except Exception as exc:
        logger.warning("Gagal menyimpan score_v2: %s", exc)
        return False


def _write_store(store: Dict[str, Any]) -> bool:
    try:
        bt.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(store, indent=1), encoding="utf-8")
        tmp.replace(MODEL_FILE)
        return True
    except Exception as exc:
        logger.warning("Gagal menyimpan score_v2: %s", exc)
        return False


def get_calibration(asset_class: str) -> Optional[Dict[str, Any]]:
    """Kalibrasi peluang per kuintil untuk model aktif, atau None bila belum dihitung."""
    m = get_saved_model(asset_class, "1d")
    return (m or {}).get("calibration") or None


def calibrate_saved(asset_class: str, progress: Optional[Callable[[int, int, str], None]] = None,
                    loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None,
                    max_workers: int = 6, eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG) -> Dict[str, Any]:
    """
    Hitung ulang peluang historis per kuintil untuk model TERSIMPAN tanpa mengubah bobotnya (aturan beku):
    walk-forward yang sama dengan uji (fitur & horizon model), lalu simpan hanya `calibration`.
    Return {"ok": bool, "calibration"|"error", "notes"}. Tidak raise.
    """
    notes: List[str] = []
    try:
        model = get_saved_model(asset_class, "1d")
        if not model:
            return {"ok": False, "error": f"Belum ada model Skor Kekuatan {asset_class} tersimpan."}
        feats = list(model["features"])
        horizon = int(model.get("horizon", 20))
        universe = model.get("universe") or (bt.LARGE_UNIVERSE.get(asset_class) if (model.get("n_assets") or 0) > 60
                                             else bt.EXTENDED_UNIVERSE.get(asset_class, []))
        loader = loader or bt.load_history
        frames: Dict[str, pd.DataFrame] = {}

        def _one(t: str):
            try:
                return t, loader(t, "1d")[0]
            except Exception:
                return t, None

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-cal") as pool:
            for i, (t, df) in enumerate(pool.map(_one, universe), start=1):
                if df is not None and len(df) >= WARMUP_BARS + horizon + 5:
                    frames[t] = df
                if progress:
                    progress(i, len(universe), t)
        if len(frames) < MIN_ASSETS:
            return {"ok": False, "error": f"Histori cukup hanya untuk {len(frames)} aset."}
        extras = None
        if any(f in FLOW_COLS for f in feats):
            starts = [_date_index(df.index)[min(len(df) - 1, WARMUP_BARS - 40)] for df in frames.values()]
            ends = [_date_index(df.index)[-1] for df in frames.values()]
            extras, xn = _load_extras(asset_class, list(frames), min(starts).date(), max(ends).date())
            notes.extend(xn)
        panel, usable = build_panel(frames, horizon, eng_cfg, extras)
        if panel.empty:
            return {"ok": False, "error": "Panel kosong."}
        g = panel.groupby("date")
        for col in feats:
            if col not in panel.columns:
                panel[col] = 0.0
                notes.append(f"Fitur {col} tidak tersedia — dianggap netral.")
            elif col not in usable:                       # samakan transformasi dengan build_panel
                n = g[col].transform("count")
                panel[col] = (((g[col].rank(pct=True) - 0.5 / n) - 0.5).where(n >= 2)).fillna(0.0)
        p = _add_labels(panel)
        p = p[p["n_valid"] >= MIN_ASSETS]
        n = p["date"].nunique()
        first_test = max(MIN_TRAIN_DATES, int(n * INITIAL_TRAIN_FRACTION))
        if n - first_test < MIN_OOS_DATES:
            return {"ok": False, "error": f"Hanya {n} tanggal — sampel out-of-sample kurang."}
        walk_forward(p, feats, horizon, first_test)
        oos = p[p["score_model"].notna()]
        cal = calibration(oos, "score_model", horizon)
        if not cal:
            return {"ok": False, "error": "Kalibrasi kosong."}
        od = np.sort(oos["date"].unique())
        cal.update({"oos": [str(pd.Timestamp(od[0]).date()), str(pd.Timestamp(od[-1]).date())],
                    "computed": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "n_assets": len(frames), "method": "walk-forward ulang; bobot model tersimpan tidak diubah"})
        store = _read_store()
        key = f"{asset_class}|1d"
        if key not in store["models"]:
            return {"ok": False, "error": "Model hilang saat menyimpan."}
        store["models"][key]["calibration"] = cal
        if not _write_store(store):
            return {"ok": False, "error": "Gagal menulis score_v2.json."}
        return {"ok": True, "calibration": cal, "notes": notes}
    except Exception as exc:  # pragma: no cover - jaring pengaman
        logger.exception("kalibrasi gagal")
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "notes": notes}


def get_saved_model(asset_class: str, timeframe: str = "1d") -> Optional[Dict[str, Any]]:
    return _read_store()["models"].get(f"{asset_class}|{timeframe}")


# =============================================================================
# RUNNER
# =============================================================================

def run_score_model(tickers: Sequence[str], timeframe: str = "1d", horizon: Optional[int] = None,
                    progress: Optional[Callable[[int, int, str], None]] = None,
                    loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None,
                    save: bool = True, max_workers: int = 6,
                    eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG, use_flow: bool = True,
                    flow_progress: Optional[Callable[[int, int, str], None]] = None) -> ScoreModelReport:
    """Muat histori, bangun panel, walk-forward, evaluasi. Tidak raise."""
    started = time.time()
    horizon = int(horizon or bt.DEFAULT_HORIZON.get(timeframe, 20))
    loader = loader or bt.load_history
    tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    classes = {normalize_ticker(t).asset_class.value for t in tickers}
    asset_class = classes.pop() if len(classes) == 1 else "MIXED"
    errors: Dict[str, str] = {}
    if asset_class == "MIXED" or timeframe != "1d":
        rep = ScoreModelReport(f"{asset_class}|{timeframe}", asset_class, timeframe, horizon, {}, pd.DataFrame(),
                               pd.DataFrame(), pd.DataFrame(), None, {"*": "Hanya satu kelas aset, timeframe 1d."},
                               0.0)
        return rep

    frames: Dict[str, pd.DataFrame] = {}

    def _one(t: str) -> Tuple[str, Optional[pd.DataFrame], Optional[str]]:
        try:
            df, _src = loader(t, timeframe)
            return t, df, None
        except Exception as exc:
            return t, None, f"{type(exc).__name__}: {str(exc)[:160]}"

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-v2") as pool:
        futures = [pool.submit(_one, t) for t in tickers]
        for i, fut in enumerate(futures, start=1):
            t, df, err = fut.result()
            if err:
                errors[t] = err
            elif df is None or len(df) < WARMUP_BARS + horizon + 5:
                errors[t] = "Histori terlalu pendek."
            else:
                frames[t] = df
            if progress:
                progress(i, len(tickers), t)

    extras, flow_notes = None, []
    xname = EXTRA_NAME.get(asset_class)
    if xname and use_flow and frames:
        starts = [_date_index(df.index)[min(len(df) - 1, WARMUP_BARS - 40)] for df in frames.values()]
        ends = [_date_index(df.index)[-1] for df in frames.values()]
        extras, flow_notes = _load_extras(asset_class, list(frames), min(starts).date(), max(ends).date(),
                                          flow_progress)

    try:
        cost = bt.DEFAULT_COST_PCT.get(asset_class, 0.2)
        panel, feats = build_panel(frames, horizon, eng_cfg, extras)
        rep = evaluate_panel(panel, feats, horizon, cost, asset_class, timeframe)
        rep.notes.extend(flow_notes)
        flow_used = [c for c in feats if c in FLOW_COLS]
        if flow_used and rep.summary.get("model", {}).get("mean_ic") is not None:
            base = evaluate_panel(panel, [c for c in feats if c not in FLOW_COLS], horizon, cost,
                                  asset_class, timeframe)
            nf = base.summary.get("model", {})
            rep.summary["model_no_flow"] = nf
            if nf.get("mean_ic") is not None:
                d = rep.summary["model"]["mean_ic"] - nf["mean_ic"]
                rep.notes.append(f"{xname} {'menaikkan' if d > 0 else 'menurunkan'} rank IC model "
                                 f"{nf['mean_ic']:+.3f} → {rep.summary['model']['mean_ic']:+.3f} ({d:+.3f}). "
                                 + ("Tambahan < 0.005 = praktis tidak berpengaruh." if abs(d) < 0.005 else ""))
        elif xname and use_flow:
            rep.notes.append(f"Fitur {xname.lower()} tidak dipakai (data historis tidak cukup).")
    except Exception as exc:  # pragma: no cover - jaring pengaman
        logger.exception("score_model gagal")
        rep = ScoreModelReport(f"{asset_class}|{timeframe}", asset_class, timeframe, horizon, {}, pd.DataFrame(),
                               pd.DataFrame(), pd.DataFrame(), None, {"*": f"{type(exc).__name__}: {exc}"}, 0.0)
    rep.errors.update(errors)
    rep.elapsed_s = round(time.time() - started, 2)
    if rep.model:
        rep.model["universe"] = sorted(frames)
    if save and rep.model:
        save_report(rep)
    return rep


def _load_extras(asset_class: str, tickers: List[str], start: date, end: date,
                 progress: Optional[Callable[[int, int, str], None]] = None
                 ) -> Tuple[Optional[Dict[str, pd.DataFrame]], List[str]]:
    """Fitur tambahan per kelas aset: IDX = foreign flow BEI, CRYPTO = funding rate. Tidak raise."""
    notes: List[str] = []
    try:
        if asset_class == "IDX":
            import idx_flow  # lokal: hanya untuk IDX
            hist, info = idx_flow.load_flow_history(start, end, progress=progress)
            if info.get("error"):
                notes.append(f"Sebagian histori foreign flow gagal diunduh ({str(info['error'])[:80]}); "
                             "jalankan ulang untuk melanjutkan — yang sudah terunduh tersimpan.")
            if info.get("warning"):
                notes.append(str(info["warning"]))
            if hist.empty:
                return None, notes
            notes.append(f"Foreign flow BEI: cakupan {float(info.get('coverage', 0)) * 100:.0f}% hari bursa "
                         f"{start} → {end}.")
            return idx_flow.flow_features_for(tickers, hist), notes
        if asset_class == "CRYPTO":
            import crypto_flow  # lokal: hanya untuk crypto
            feats, errs = crypto_flow.funding_features_for(tickers, start, progress=progress)
            notes.append(f"Funding rate: {len(feats)}/{len(tickers)} koin punya data perpetual.")
            if errs:
                notes.append(f"Funding gagal untuk {len(errs)} koin (contoh: {next(iter(errs.values()))[:90]}).")
            return (feats or None), notes
    except Exception as exc:
        notes.append(f"{EXTRA_NAME.get(asset_class, 'Data tambahan')} tidak tersedia: "
                     f"{type(exc).__name__}: {str(exc)[:100]}")
    return None, notes


# =============================================================================
# SKOR LIVE (dipakai screener bila model LOLOS)
# =============================================================================

LIVE_TAIL_BARS = 1000
MODEL_MAX_AGE_DAYS = 120     # sarankan latih ulang bila model lebih tua dari ini


@dataclass
class LiveV2:
    """Skor Kekuatan (Skor v2) live untuk satu kelas aset: peringkat relatif terhadap universe model pada tanggal terakhir."""
    asset_class: str
    as_of: Optional[str]
    scores: Dict[str, Dict[str, Any]]           # ticker -> {pct, rank, n, quintile, raw}
    features: pd.DataFrame                      # fitur mentah baris terakhir per ticker (untuk ticker kustom)
    model: Dict[str, Any]
    age_days: Optional[int]
    notes: List[str] = field(default_factory=list)

    @property
    def stale(self) -> bool:
        return self.age_days is not None and self.age_days > MODEL_MAX_AGE_DAYS


def model_is_active(model: Optional[Dict[str, Any]]) -> bool:
    """Model hanya dipakai di screener bila verdict out-of-sample LOLOS dan direkomendasikan."""
    if not model:
        return False
    summ = (model.get("summary") or {}).get("model") or {}
    return summ.get("verdict") == VERDICT_PASS and model.get("recommended") == "model"


def _rank_cross_section(raw: pd.DataFrame, feats: List[str]) -> pd.DataFrame:
    """Transformasi identik dengan build_panel: rank pct − 0.5/n − 0.5, NaN → 0."""
    out = pd.DataFrame(index=raw.index)
    for col in feats:
        x = pd.to_numeric(raw[col], errors="coerce") if col in raw else pd.Series(np.nan, index=raw.index)
        n = int(x.notna().sum())
        out[col] = ((x.rank(pct=True) - 0.5 / n) - 0.5).fillna(0.0) if n >= 2 else 0.0
    return out


def _score_frame(raw: pd.DataFrame, model: Dict[str, Any]) -> pd.DataFrame:
    feats = list(model["features"])
    X = _rank_cross_section(raw, feats).to_numpy(float) * math.sqrt(12.0)
    eta = float(model["intercept"]) + X @ np.asarray(model["coef"], float)
    df = pd.DataFrame({"raw": eta}, index=raw.index)
    n = len(df)
    df["rank"] = df["raw"].rank(ascending=False, method="min").astype(int)
    df["pct"] = (df["raw"].rank(pct=True, method="average") * 100).round(0)
    df["quintile"] = np.minimum(5, np.ceil(df["raw"].rank(pct=True, method="first") * 5)).astype(int)
    df["n"] = n
    return df


def _latest_rows(frames: Dict[str, pd.DataFrame], horizon: int, extras: Optional[Dict[str, pd.DataFrame]],
                 eng_cfg: te.EngineConfig) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
    rows = {}
    for t, df in frames.items():
        try:
            # Hanya baris terakhir yang dipakai → cukup 1.000 bar (EMA200 & jendela 250 hari sudah konvergen)
            f = compute_features(df.tail(LIVE_TAIL_BARS), horizon, eng_cfg, (extras or {}).get(t))
        except Exception as exc:  # pragma: no cover - satu ticker rusak tidak menggagalkan semuanya
            logger.info("fitur live %s gagal: %s", t, exc)
            continue
        if not f.empty:
            rows[t] = f.iloc[-1].rename(t)
            rows[t]["_date"] = f.index[-1]
    if not rows:
        return pd.DataFrame(), None
    raw = pd.DataFrame(rows).T
    last = pd.to_datetime(raw["_date"]).max()
    # Hanya ticker dengan bar terakhir yang sama (±3 hari) — peringkat harus pada tanggal yang sama
    raw = raw[pd.to_datetime(raw["_date"]) >= last - pd.Timedelta(days=3)]
    return raw, last


def live_v2_scores(asset_class: str = "IDX", loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None,
                   progress: Optional[Callable[[int, int, str], None]] = None, max_workers: int = 6,
                   eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG) -> Optional[LiveV2]:
    """
    Hitung skor v2 terbaru untuk seluruh universe model. None bila tidak ada model aktif (LOLOS).
    Tidak raise.
    """
    model = get_saved_model(asset_class, "1d")
    if not model_is_active(model):
        return None
    loader = loader or bt.load_history
    horizon = int(model.get("horizon", 20))
    universe = model.get("universe") or (bt.LARGE_UNIVERSE.get(asset_class) if (model.get("n_assets") or 0) > 60
                                         else bt.EXTENDED_UNIVERSE.get(asset_class, []))
    notes: List[str] = []
    frames: Dict[str, pd.DataFrame] = {}

    def _one(t: str):
        try:
            return t, loader(t, "1d")[0]
        except Exception:
            return t, None

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-v2live") as pool:
        for i, (t, df) in enumerate(pool.map(_one, universe), start=1):
            if df is not None and len(df) >= WARMUP_BARS + horizon + 5:
                frames[t] = df
            if progress:
                progress(i, len(universe), t)
    if len(frames) < MIN_ASSETS:
        return None

    extras = None
    if any(f in FLOW_COLS for f in model["features"]):
        end = datetime.now(timezone(timedelta(hours=7))).date()
        extras, xnotes = _load_extras(asset_class, list(frames), end - timedelta(days=60), end)
        notes.extend(n for n in xnotes if "gagal" in n or "tidak tersedia" in n)

    raw, last = _latest_rows(frames, horizon, extras, eng_cfg)
    if raw.empty or len(raw) < MIN_ASSETS:
        return None
    scored = _score_frame(raw, model)
    scores = {t: {"pct": float(r["pct"]), "rank": int(r["rank"]), "n": int(r["n"]), "quintile": int(r["quintile"]),
                  "raw": float(r["raw"])} for t, r in scored.iterrows()}
    age = None
    try:
        age = (datetime.now().date() - date.fromisoformat(str(model.get("trained_until")))).days
    except Exception:
        pass
    return LiveV2(asset_class, str(last.date()) if last is not None else None, scores, raw, model, age, notes)


def score_custom(live: LiveV2, ticker: str, df: pd.DataFrame,
                 eng_cfg: te.EngineConfig = te.DEFAULT_CONFIG) -> Optional[Dict[str, Any]]:
    """Skor Kekuatan (Skor v2) untuk ticker di luar universe: disisipkan ke cross-section universe pada tanggal yang sama."""
    if ticker in live.scores:
        return live.scores[ticker]
    horizon = int(live.model.get("horizon", 20))
    extras = None
    if any(f in FLOW_COLS for f in live.model["features"]):
        end = datetime.now(timezone(timedelta(hours=7))).date()
        extras, _ = _load_extras(live.asset_class, [ticker], end - timedelta(days=60), end)
    row, last = _latest_rows({ticker: df}, horizon, extras, eng_cfg)
    if row.empty or live.as_of is None or last < pd.Timestamp(live.as_of) - pd.Timedelta(days=3):
        return None
    scored = _score_frame(pd.concat([live.features, row]), live.model)
    r = scored.loc[ticker]
    return {"pct": float(r["pct"]), "rank": int(r["rank"]), "n": int(r["n"]), "quintile": int(r["quintile"]),
            "raw": float(r["raw"]), "custom": True}



__all__ = ["walk_forward", "oos_scores", "FEATURES", "FEATURE_LABELS", "ScoreModelReport", "compute_features", "build_panel",
           "evaluate_panel", "fit_logistic", "daily_ic", "block_bootstrap_ci", "run_score_model",
           "save_report", "get_saved_model", "calibration", "calibrate_saved", "get_calibration", "LiveV2", "live_v2_scores", "score_custom", "model_is_active", "VERDICT_PASS", "VERDICT_WEAK", "VERDICT_FAIL", "VERDICT_SMALL"]


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1].upper() == "CALIBRATE":
        for cls in [a.upper() for a in sys.argv[2:]] or ["IDX", "CRYPTO"]:
            print(f"Kalibrasi peluang Skor Kekuatan · {cls} …")
            res = calibrate_saved(cls, progress=lambda i, n, t: print(f"  {i}/{n} {t}      ", end="\r"))
            print()
            if not res.get("ok"):
                print("  GAGAL:", res.get("error"))
                continue
            c = res["calibration"]
            print(f"  OOS {c['oos'][0]} → {c['oos'][1]} · {c['n_dates']} tanggal · {c['n_assets']} aset · {c['note']}")
            for q in "12345":
                r = c["by_q"].get(q)
                if r:
                    print(f"  Q{q}: di atas median {r['beat']:5.1f}% (acak 50) · naik {r['up']:5.1f}% · "
                          f"selisih {r['excess']:+6.2f}% · median {r['median']:+6.2f}% · 10% terburuk {r['p10']:+7.2f}%")
            for n_ in res.get("notes", []):
                print("  •", n_)
        sys.exit(0)
    cls = (sys.argv[1] if len(sys.argv) > 1 else "CRYPTO").upper()
    h = int(sys.argv[2]) if len(sys.argv) > 2 else None
    universe = bt.LARGE_UNIVERSE["IDX"] if cls == "IDX100" else bt.EXTENDED_UNIVERSE.get(cls, [])
    print(f"Skor Kekuatan · {cls} 1d · {len(universe)} ticker …")
    r = run_score_model(universe, "1d", h, progress=lambda i, n, t: print(f"  {i}/{n} {t}", end="\r"))
    print()
    for name, s in r.summary.items():
        print(f"{name:9s} {s}")
    if not r.folds.empty:
        print(r.folds.to_string(index=False))
    if not r.features.empty:
        print(r.features.to_string(index=False))
    for n_ in r.notes:
        print("•", n_)
    if r.errors:
        print("Error:", r.errors)
