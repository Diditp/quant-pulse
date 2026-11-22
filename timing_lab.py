"""
timing_lab.py
=============

QuantPulse — Timing Lab: apakah SETUP teknikal dan aturan STOP LOSS memperbaiki hasil saham pilihan
Skor Kekuatan (kuintil teratas, Q5)?

Pertanyaan (kriteria ditetapkan SEBELUM tes dijalankan):

Tes 1 · Timing masuk — dibanding "Langsung beli" (open hari berikutnya, jual close hari ke-H):
    PULLBACK   tunggu ≤5 hari sampai Trend Pullback menyala, masuk open berikutnya; tidak menyala = tidak beli
    BREAKOUT   sama, menunggu Breakout Momentum
    NEAR_SUPP  langsung beli, tetapi HANYA saham Q5 dengan jarak ke support terdekat (SMA20/SMA50/low 20 hari)
               ≤ 6% (aturan "stop dekat" dari panduan)
    Semua keluar di close hari ke-H yang sama dengan "Langsung" → periode putaran sama.

Tes 2 · Stop loss — beli langsung, dibanding "Tanpa SL":
    SL 1,5×ATR · SL 2×ATR · SL 3×ATR (ATR 14 hari sinyal) · SL di bawah support (low 20 hari − 0,5%).
    Kena stop: keluar di harga stop (atau open bila gap di bawah stop), sisa putaran = kas.

Tes 3 · Keunggulan Q5 vs ACAK per aturan SL (ditambahkan 2026-10-22, aturan keputusan ditetapkan sebelum tes):
    Untuk tiap aturan SL, keunggulan = rata-rata Q5 − rata-rata SEMUA saham universe di tanggal yang sama, dengan SL
    yang sama. Pertanyaan: apakah SL menghapus keunggulan Skor Kekuatan?
    MENJAGA      keunggulan ≥ 50% dari keunggulan tanpa SL DAN Q5 tetap terbukti mengalahkan acak (CI 90% bawah > 0)
    MELINDUNGI   5% putaran terburuk Q5 membaik ≥ 1 poin dibanding tanpa SL
    Pilihan SL = yang PALING KETAT di antara 1,5× / 2× / 3×ATR yang MENJAGA dan MELINDUNGI;
    bila tidak ada (atau Q5 tidak unggul tanpa SL) → 3×ATR dengan lot kecil (cadangan yang ditetapkan sebelumnya).

Metode:
    * Skor Kekuatan out-of-sample yang SAMA dengan uji modelnya (walk-forward, latih ulang 63 hari, purge H).
    * Setiap tanggal OOS = awal satu putaran (tumpang-tindih); return putaran = rata-rata bobot sama atas
      seluruh saham Q5 tanggal itu (saham yang tidak dibeli = 0%). Biaya transaksi per posisi dibuka.
    * Selisih (aturan − pembanding) per tanggal → rata-rata, CI 90% = yang lebih lebar dari block bootstrap
      (blok 2H) dan interval-t atas 5 periode; dihitung juga jumlah periode positif.

Vonis:
    Timing   LEBIH BAIK   : selisih > 0, CI bawah > 0, positif ≥ 4/5 periode
             LEBIH BURUK  : CI atas < 0
             TIDAK TERBUKTI: selain itu
    Stop     LEBIH BAIK   : seperti di atas
             MERUGIKAN    : CI atas < 0
             MELINDUNGI   : selisih tidak terbukti beda (CI memuat 0) DAN rata-rata 5% putaran terburuk
                            membaik ≥ 1 poin persen
             TIDAK BEDA   : selain itu

Kontrak publik:
    rep = run_timing_lab(tickers, progress=None)      # tidak raise
    rep.timing / rep.stops  -> DataFrame; rep.summary -> dict; disimpan ke .qp_cache/timing_lab.json
CLI:  python timing_lab.py IDX | CRYPTO
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
import score_model as sm
import setup_engine as se
import technical_engine as te
from macro_sentiment_fetcher import normalize_ticker

logger = logging.getLogger("quantpulse.timing")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(_h)
logger.setLevel(os.getenv("QP_LOG_LEVEL", "WARNING").upper())

STORE = bt.CACHE_DIR / "timing_lab.json"

WAIT_DAYS = 5                 # jendela menunggu setup (hari bursa setelah sinyal)
NEAR_SUPPORT_PCT = 6.0        # batas jarak ke support untuk aturan NEAR_SUPP
CVAR_SHARE = 0.05             # 5% putaran terburuk
PROTECT_PP = 1.0              # perbaikan minimal rata-rata putaran terburuk (poin persen) untuk "MELINDUNGI"
MIN_FOLDS_POS = 4

TIMING_RULES: Dict[str, str] = {
    "DIRECT": "Langsung beli (pembanding)",
    "PULLBACK": f"Tunggu Trend Pullback (≤{WAIT_DAYS} hari)",
    "BREAKOUT": f"Tunggu Breakout (≤{WAIT_DAYS} hari)",
    "NEAR_SUPP": f"Hanya jarak ke support ≤ {NEAR_SUPPORT_PCT:g}%",
}
STOP_RULES: Dict[str, str] = {
    "NONE": "Tanpa stop loss (pembanding)",
    "ATR15": "SL 1,5 × ATR",
    "ATR20": "SL 2 × ATR",
    "ATR30": "SL 3 × ATR",
    "SUPPORT": "SL di bawah low 20 hari",
}
V_BETTER, V_WORSE, V_NONE = "LEBIH BAIK", "LEBIH BURUK", "TIDAK TERBUKTI"
V_HURTS, V_PROTECT, V_SAME = "MERUGIKAN", "MELINDUNGI", "TIDAK BEDA"


# =============================================================================
# DATA PER TICKER
# =============================================================================

@dataclass
class _Series:
    o: np.ndarray
    h: np.ndarray
    lo: np.ndarray
    c: np.ndarray
    atr: np.ndarray
    sma20: np.ndarray
    sma50: np.ndarray
    ll20: np.ndarray
    pullback: np.ndarray
    breakout: np.ndarray
    pos: Dict[pd.Timestamp, int]


def _prepare(df: pd.DataFrame) -> Optional[_Series]:
    ind = te.compute_indicators(df)
    flags = se.detect_setups(ind)
    idx = sm._date_index(ind.index)
    keep = ~idx.duplicated(keep="last")
    ind, flags, idx = ind[keep], flags[keep], idx[keep]

    def a(col: str, frame: pd.DataFrame = ind) -> np.ndarray:
        return frame[col].to_numpy(dtype=float)

    return _Series(a("Open"), a("High"), a("Low"), a("Close"), a("ATR_14"), a("SMA_20"), a("SMA_50"), a("LL_20"),
                   flags["TREND_PULLBACK_LONG"].to_numpy(bool), flags["BREAKOUT_LONG"].to_numpy(bool),
                   {d: i for i, d in enumerate(idx)})


def _hold(s: _Series, k: int, e: int, stop: Optional[float]) -> float:
    """Return % beli open[k], jual close[e]; stop opsional (cek open gap lalu low tiap hari)."""
    entry = s.o[k]
    if not (entry > 0):
        return float("nan")
    if stop is not None:
        stop = min(stop, entry * 0.995)
        for m in range(k, e + 1):
            if m > k and s.o[m] <= stop:
                return (s.o[m] / entry - 1.0) * 100.0
            if s.lo[m] <= stop:
                return (stop / entry - 1.0) * 100.0
    return (s.c[e] / entry - 1.0) * 100.0


def _support_dist(s: _Series, i: int) -> float:
    c = s.c[i]
    lv = [x for x in (s.sma20[i], s.sma50[i], s.ll20[i]) if np.isfinite(x) and x < c]
    return (c - max(lv)) / c * 100.0 if lv else float("inf")


def _position_returns(s: _Series, i: int, horizon: int, cost: float) -> Optional[Dict[str, float]]:
    """Semua aturan untuk satu saham Q5 dengan sinyal di bar i. None bila data maju tidak cukup."""
    e = i + horizon
    if e >= len(s.c) or not np.isfinite(s.c[e]) or not np.isfinite(s.o[i + 1]):
        return None
    out: Dict[str, float] = {}
    direct = _hold(s, i + 1, e, None)
    if not np.isfinite(direct):
        return None
    out["DIRECT"] = direct - cost
    for key, flag in (("PULLBACK", s.pullback), ("BREAKOUT", s.breakout)):
        val = 0.0
        for j in range(i, min(i + WAIT_DAYS, e - 1)):
            if flag[j]:
                r = _hold(s, j + 1, e, None)
                val = (r - cost) if np.isfinite(r) else 0.0
                break
        out[key] = val
    out["_near"] = float(_support_dist(s, i) <= NEAR_SUPPORT_PCT)

    out["NONE"] = out["DIRECT"]
    atr, entry = s.atr[i], s.o[i + 1]
    for key, mult in (("ATR15", 1.5), ("ATR20", 2.0), ("ATR30", 3.0)):
        out[key] = (_hold(s, i + 1, e, entry - mult * atr) - cost) if np.isfinite(atr) else out["DIRECT"]
    ll = s.ll20[i]
    out["SUPPORT"] = (_hold(s, i + 1, e, ll * 0.995) - cost) if np.isfinite(ll) else out["DIRECT"]
    return out


ATR_STOPS = ("ATR15", "ATR20", "ATR30")       # urutan ketat → longgar; kandidat pilihan SL
SL_FALLBACK = "ATR30"
EDGE_KEEP_SHARE = 0.5


def _stop_returns(s: _Series, i: int, horizon: int, cost: float) -> Optional[Dict[str, float]]:
    """Hanya aturan SL (untuk seluruh universe — pembanding acak Tes 3)."""
    e = i + horizon
    if e >= len(s.c) or not np.isfinite(s.c[e]) or not np.isfinite(s.o[i + 1]):
        return None
    base = _hold(s, i + 1, e, None)
    if not np.isfinite(base):
        return None
    out = {"NONE": base - cost}
    atr, entry = s.atr[i], s.o[i + 1]
    for key, mult in (("ATR15", 1.5), ("ATR20", 2.0), ("ATR30", 3.0)):
        out[key] = (_hold(s, i + 1, e, entry - mult * atr) - cost) if np.isfinite(atr) else out["NONE"]
    ll = s.ll20[i]
    out["SUPPORT"] = (_hold(s, i + 1, e, ll * 0.995) - cost) if np.isfinite(ll) else out["NONE"]
    return out


def _edge_table(R: pd.DataFrame, horizon: int, folds: pd.Series) -> Tuple[pd.DataFrame, str, str]:
    """Tes 3: keunggulan Q5 vs acak per aturan SL + pilihan SL menurut aturan yang ditetapkan sebelum tes."""
    edge_none = R["NONE"] - R["RAND_NONE"]
    base_edge = float(edge_none.mean())
    base_cvar = _cvar(R["NONE"])
    rows = []
    for k, label in STOP_RULES.items():
        edge = R[k] - R[f"RAND_{k}"]
        st = _diff_stats(edge, horizon, folds)
        rec: Dict[str, Any] = {"rule": k, "label": label.replace(" (pembanding)", ""),
                               "q5_avg": round(float(R[k].mean()), 3), "rand_avg": round(float(R[f"RAND_{k}"].mean()), 3),
                               "edge": st.get("mean"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                               "folds": f"{st.get('folds_pos', 0)}/{st.get('folds_valid', 0)}",
                               "worst5": round(_cvar(R[k]), 2)}
        if k == "NONE":
            rec.update({"kept_pct": 100.0, "keeps": True, "protects": False, "status": "PEMBANDING"})
        else:
            loss = _diff_stats(edge - edge_none, horizon, folds)
            kept = (float(edge.mean()) / base_edge * 100) if base_edge > 0 else None
            keeps = bool(base_edge > 0 and kept is not None and kept >= EDGE_KEEP_SHARE * 100
                         and st.get("ci_lo") is not None and st["ci_lo"] > 0)
            protects = bool(rec["worst5"] - base_cvar >= PROTECT_PP)
            rec.update({"kept_pct": round(kept, 0) if kept is not None else None, "loss_ci_hi": loss.get("ci_hi"),
                        "keeps": keeps, "protects": protects,
                        "status": ("MENJAGA + MELINDUNGI" if keeps and protects else "MENJAGA" if keeps
                                   else "MELEMAHKAN KEUNGGULAN" if base_edge > 0 else "—")})
        rows.append(rec)
    table = pd.DataFrame(rows)
    ok = table[table["rule"].isin(ATR_STOPS) & table["keeps"] & table["protects"]]
    if base_edge <= 0:
        return table, SL_FALLBACK, ("Q5 tidak unggul atas saham acak di periode ini bahkan tanpa SL — pakai cadangan "
                                    "3×ATR dengan lot kecil.")
    if len(ok):
        pick = str(ok.iloc[0]["rule"])               # urutan ATR_STOPS = paling ketat dulu
        return table, pick, f"{STOP_RULES[pick]}: paling ketat yang masih menjaga keunggulan Q5 dan memotong kerugian terburuk."
    return table, SL_FALLBACK, ("Tidak ada SL ATR yang menjaga keunggulan sekaligus melindungi — pakai cadangan "
                                "3×ATR dengan lot kecil.")


# =============================================================================
# STATISTIK
# =============================================================================

def _diff_stats(diff: pd.Series, horizon: int, folds: pd.Series) -> Dict[str, Any]:
    x = diff.dropna()
    if len(x) < 60:
        return {"mean": None}
    lo, hi = sm.block_bootstrap_ci(x.to_numpy(), block=2 * horizon)
    fm = x.groupby(folds.reindex(x.index)).mean().dropna()
    if len(fm) >= 3:
        half = sm.T90.get(len(fm) - 1, 1.645) * float(np.std(fm.to_numpy(), ddof=1)) / math.sqrt(len(fm))
        lo, hi = min(lo, float(fm.mean()) - half), max(hi, float(fm.mean()) + half)
    return {"mean": round(float(x.mean()), 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
            "folds_pos": int((fm > 0).sum()), "folds_valid": int(len(fm))}


def _cvar(r: pd.Series) -> float:
    x = np.sort(r.dropna().to_numpy())
    k = max(1, int(len(x) * CVAR_SHARE))
    return float(x[:k].mean()) if len(x) else float("nan")


def _timing_verdict(st: Dict[str, Any]) -> str:
    if st.get("mean") is None:
        return "SAMPEL KURANG"
    if st["mean"] > 0 and st["ci_lo"] > 0 and st["folds_pos"] >= MIN_FOLDS_POS:
        return V_BETTER
    if st["ci_hi"] < 0:
        return V_WORSE
    return V_NONE


def _stop_verdict(st: Dict[str, Any], cvar_gain: float) -> str:
    if st.get("mean") is None:
        return "SAMPEL KURANG"
    if st["mean"] > 0 and st["ci_lo"] > 0 and st["folds_pos"] >= MIN_FOLDS_POS:
        return V_BETTER
    if st["ci_hi"] < 0:
        return V_HURTS
    if st["ci_lo"] <= 0 <= st["ci_hi"] and cvar_gain >= PROTECT_PP:
        return V_PROTECT
    return V_SAME


# =============================================================================
# EVALUASI
# =============================================================================

@dataclass
class TimingLabReport:
    asset_class: str
    horizon: int
    timing: pd.DataFrame
    stops: pd.DataFrame
    summary: Dict[str, Any]
    edge: pd.DataFrame = field(default_factory=pd.DataFrame)
    errors: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0


def evaluate(frames: Dict[str, pd.DataFrame], horizon: int, cost: float, asset_class: str = "?",
             oos: Optional[pd.DataFrame] = None) -> TimingLabReport:
    """Inti tes atas histori yang sudah dimuat (dipakai juga oleh tes sintetis)."""
    notes: List[str] = []
    empty = TimingLabReport(asset_class, horizon, pd.DataFrame(), pd.DataFrame(), {}, notes=notes)
    if oos is None:
        panel, feats = sm.build_panel(frames, horizon)
        oos = sm.oos_scores(panel, feats, horizon)
    if oos is None or oos.empty:
        notes.append("Skor Kekuatan out-of-sample tidak bisa dihitung (histori/aset kurang).")
        return empty
    series = {t: _prepare(df) for t, df in frames.items()}
    q5 = oos[oos["q"] == 5]
    rand: Dict[pd.Timestamp, Dict[str, float]] = {}
    for d, grp in oos.groupby("date"):
        vals = []
        for t in grp["ticker"]:
            s = series.get(t)
            i = s.pos.get(pd.Timestamp(d)) if s else None
            if i is not None:
                r = _stop_returns(s, i, horizon, cost)
                if r:
                    vals.append(r)
        if vals:
            rand[pd.Timestamp(d)] = pd.DataFrame(vals).mean().to_dict()

    rows: List[Dict[str, Any]] = []
    for d, grp in q5.groupby("date"):
        per = []
        for t in grp["ticker"]:
            s = series.get(t)
            i = s.pos.get(pd.Timestamp(d)) if s else None
            if i is None:
                continue
            r = _position_returns(s, i, horizon, cost)
            if r:
                per.append(r)
        if not per:
            continue
        df = pd.DataFrame(per)
        row: Dict[str, Any] = {"date": pd.Timestamp(d), "n": len(df)}
        for k in ("DIRECT", "PULLBACK", "BREAKOUT", *STOP_RULES):
            row[k] = float(df[k].mean())
        near = df[df["_near"] > 0]
        row["NEAR_SUPP"] = float(near["DIRECT"].mean()) if len(near) else 0.0
        for k in ("PULLBACK", "BREAKOUT"):
            row[f"{k}_in"] = float((df[k] != 0).mean())
        row["NEAR_SUPP_in"] = float(len(near) / len(df))
        for k, v in rand.get(pd.Timestamp(d), {}).items():
            row[f"RAND_{k}"] = v
        rows.append(row)
    if len(rows) < 60:
        notes.append(f"Hanya {len(rows)} tanggal putaran — terlalu sedikit.")
        return empty
    R = pd.DataFrame(rows).set_index("date").sort_index()

    dates = R.index
    edges = [dates[int(len(dates) * k / sm.N_FOLDS)] for k in range(1, sm.N_FOLDS)]
    folds = pd.Series(np.searchsorted(np.array(edges), dates, side="right"), index=dates)

    t_rows = []
    for k, label in TIMING_RULES.items():
        rec: Dict[str, Any] = {"rule": k, "label": label, "avg_round": round(float(R[k].mean()), 3),
                               "invested": round(float(R.get(f"{k}_in", pd.Series(1.0, index=R.index)).mean()) * 100, 1)}
        if k == "DIRECT":
            rec.update({"verdict": "PEMBANDING"})
        else:
            st = _diff_stats(R[k] - R["DIRECT"], horizon, folds)
            rec.update({"diff": st.get("mean"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                        "folds": f"{st.get('folds_pos', 0)}/{st.get('folds_valid', 0)}",
                        "verdict": _timing_verdict(st)})
        t_rows.append(rec)
    timing = pd.DataFrame(t_rows)

    base_cvar = _cvar(R["NONE"])
    s_rows = []
    for k, label in STOP_RULES.items():
        cv = _cvar(R[k])
        rec = {"rule": k, "label": label, "avg_round": round(float(R[k].mean()), 3),
               "worst5": round(cv, 2), "hit_share": round(float((R[k] > 0).mean()) * 100, 1)}
        if k == "NONE":
            rec["verdict"] = "PEMBANDING"
        else:
            st = _diff_stats(R[k] - R["NONE"], horizon, folds)
            gain = cv - base_cvar
            rec.update({"diff": st.get("mean"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                        "folds": f"{st.get('folds_pos', 0)}/{st.get('folds_valid', 0)}",
                        "worst5_gain": round(gain, 2), "verdict": _stop_verdict(st, gain)})
        s_rows.append(rec)
    stops = pd.DataFrame(s_rows)

    better_t = timing[timing["verdict"] == V_BETTER].sort_values("diff", ascending=False)
    rec_t = str(better_t.iloc[0]["rule"]) if len(better_t) else "DIRECT"
    good_s = stops[stops["verdict"].isin([V_BETTER, V_PROTECT])]
    if len(good_s):
        good_s = good_s.assign(_o=good_s["verdict"].map({V_BETTER: 0, V_PROTECT: 1}))
        rec_s = str(good_s.sort_values(["_o", "worst5"], ascending=[True, False]).iloc[0]["rule"])
    else:
        rec_s = "NONE"
    edge = pd.DataFrame()
    sl_choice, sl_reason = None, None
    if all(f"RAND_{k}" in R.columns for k in STOP_RULES):
        edge, sl_choice, sl_reason = _edge_table(R.dropna(subset=[f"RAND_{k}" for k in STOP_RULES]), horizon, folds)
    summary = {"asset_class": asset_class, "horizon": horizon, "cost_pct": cost, "n_rounds": int(len(R)),
               "sl_choice": sl_choice, "sl_reason": sl_reason,
               "avg_q5_per_round": round(float(R["n"].mean()), 1),
               "start": str(dates[0].date()), "end": str(dates[-1].date()),
               "recommended_timing": rec_t, "recommended_stop": rec_s}
    if R["n"].mean() < 3:
        notes.append("Rata-rata < 3 saham Q5 per tanggal — hasil sangat berisik.")
    return TimingLabReport(asset_class, horizon, timing, stops, summary, edge=edge, notes=notes)


def run_timing_lab(tickers: Sequence[str], progress: Optional[Callable[[int, int, str], None]] = None,
                   loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None,
                   save: bool = True, max_workers: int = 6) -> TimingLabReport:
    """Muat histori 1d, hitung Skor Kekuatan OOS, jalankan kedua tes. Tidak raise."""
    started = time.time()
    loader = loader or bt.load_history
    tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    classes = {normalize_ticker(t).asset_class.value for t in tickers}
    asset_class = classes.pop() if len(classes) == 1 else "MIXED"
    horizon = int(bt.DEFAULT_HORIZON["1d"])
    if asset_class == "MIXED" or not tickers:
        return TimingLabReport(asset_class, horizon, pd.DataFrame(), pd.DataFrame(), {},
                               errors={"*": "Pilih satu kelas aset."})
    frames: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    def _one(t: str):
        try:
            df, _src = loader(t, "1d")
            return t, df, None
        except Exception as exc:
            return t, None, f"{type(exc).__name__}: {str(exc)[:160]}"

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-timing") as pool:
        for i, (t, df, err) in enumerate(pool.map(_one, tickers), start=1):
            if err:
                errors[t] = err
            elif df is None or len(df) < sm.WARMUP_BARS + horizon + 5:
                errors[t] = "Histori terlalu pendek."
            else:
                frames[t] = df
            if progress:
                progress(i, len(tickers), t)
    try:
        rep = evaluate(frames, horizon, bt.DEFAULT_COST_PCT.get(asset_class, 0.2), asset_class)
    except Exception as exc:  # pragma: no cover - jaring pengaman
        logger.exception("timing_lab gagal")
        rep = TimingLabReport(asset_class, horizon, pd.DataFrame(), pd.DataFrame(), {},
                              errors={"*": f"{type(exc).__name__}: {exc}"})
    rep.errors.update(errors)
    rep.elapsed_s = round(time.time() - started, 2)
    if save and rep.summary:
        _save(rep)
    return rep


# =============================================================================
# PERSISTENSI
# =============================================================================

def _save(rep: TimingLabReport) -> None:
    try:
        data = json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else {}
    except Exception:
        data = {}
    data[rep.asset_class] = {"summary": rep.summary, "timing": rep.timing.to_dict("records"),
                             "stops": rep.stops.to_dict("records"), "edge": rep.edge.to_dict("records"),
                             "notes": rep.notes,
                             "created": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    try:
        STORE.parent.mkdir(parents=True, exist_ok=True)
        STORE.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as exc:
        logger.warning("Gagal menyimpan timing_lab: %s", exc)


def load_saved(asset_class: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(STORE.read_text(encoding="utf-8")).get(asset_class)
    except Exception:
        return None


__all__ = ["run_timing_lab", "evaluate", "load_saved", "TimingLabReport", "TIMING_RULES", "STOP_RULES"]


if __name__ == "__main__":
    import sys
    cls = (sys.argv[1] if len(sys.argv) > 1 else "IDX").upper()
    uni = bt.LARGE_UNIVERSE.get(cls, [])
    print(f"Timing Lab · {cls} · {len(uni)} ticker …")
    r = run_timing_lab(uni, progress=lambda i, n, t: print(f"\r  {i}/{n} {t:12s}", end=""))
    print()
    pd.set_option("display.width", 200)
    print(r.summary)
    print(r.timing.to_string(index=False))
    print(r.stops.to_string(index=False))
    if not r.edge.empty:
        print(r.edge.to_string(index=False))
    print("Pilihan SL:", r.summary.get("sl_choice"), "—", r.summary.get("sl_reason"))
    for n in r.notes:
        print("•", n)
