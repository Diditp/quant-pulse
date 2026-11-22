"""
regime_lab.py
=============

QuantPulse — Regime Lab: apakah "pegang kas saat pasar buruk" atau "hindari/tunda beli menjelang FOMC & rapat BI"
memperbaiki strategi swing yang sekarang?

Strategi pembanding (= aturan teruji saat ini): setiap tanggal out-of-sample, beli SEMUA saham Q5 Skor Kekuatan di
open hari berikutnya, SL 1,5×ATR, jual close hari ke-20. Return putaran = rata-rata bobot sama, setelah biaya.

Aturan yang diuji (DITETAPKAN SEBELUM TES; kondisi dibaca di close hari sinyal, tanpa melihat masa depan):
  Saham IDX
    KAS_TREND     pegang kas bila IHSG < SMA 200 hari
    KAS_DROP      pegang kas bila IHSG turun ≥ 5% dalam 20 hari bursa
    KAS_RUPIAH    pegang kas bila USD/IDR naik ≥ 2% dalam 20 hari bursa (rupiah melemah tajam)
    SKIP_FOMC     tidak beli bila ada keputusan FOMC dalam 3 hari bursa ke depan
    DELAY_FOMC    tunda beli sampai open setelah keputusan FOMC (jual tetap hari ke-20)
    SKIP_BI       tidak beli bila ada keputusan RDG Bank Indonesia dalam 3 hari bursa ke depan
    DELAY_BI      tunda beli sampai open setelah keputusan RDG BI
  Crypto
    KAS_TREND     pegang kas bila BTC < SMA 200 hari
    KAS_DROP      pegang kas bila BTC turun ≥ 10% dalam 20 hari
    SKIP_FOMC / DELAY_FOMC   seperti di atas

Vonis (sama dengan Timing Lab · stop loss):
    LEBIH BAIK  : selisih rata-rata > 0, CI 90% bawah > 0, positif ≥ 4/5 periode — DAN (aturan kas/skip) juga
                  lebih baik daripada melewatkan putaran ACAK dengan porsi yang sama (CI bawah > 0)
    MERUGIKAN   : CI 90% atas < 0
    MELINDUNGI  : rata-rata tidak terbukti berubah DAN rata-rata 5% putaran terburuk membaik ≥ 1 poin — DAN
                  (aturan kas/skip) lebih baik daripada melewatkan putaran ACAK dengan porsi yang sama
    TIDAK BEDA  : selain itu

Sumber tanggal: FOMC = daftar resmi federalreserve.gov (2022–2025 di bawah + cb_engine untuk 2026);
RDG BI = tabel BI-Rate di bi.go.id (setiap baris = satu pengumuman RDG). Bila BI tidak terbaca, aturan BI dilewati.

Kontrak publik:
    rep = run_regime_lab(tickers, progress=None)     # RegimeReport (tidak raise); disimpan ke .qp_cache/regime_lab.json
CLI:  python regime_lab.py IDX | CRYPTO
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
import score_model as sm
import timing_lab as tl
from macro_sentiment_fetcher import normalize_ticker

logger = logging.getLogger("quantpulse.regime")

STORE = bt.CACHE_DIR / "regime_lab.json"
STOP_ATR = 1.5
EVENT_WINDOW = 3                       # hari bursa ke depan

# Keputusan FOMC (hari kedua rapat) — federalreserve.gov
FOMC_HISTORY: Tuple[str, ...] = (
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
)

RULE_LABELS: Dict[str, str] = {
    "BASE": "Strategi sekarang (pembanding)",
    "KAS_TREND": "Kas bila indeks < SMA 200",
    "KAS_DROP": "Kas bila indeks turun tajam 20 hari",
    "KAS_RUPIAH": "Kas bila rupiah melemah ≥ 2% / 20 hari",
    "SKIP_FOMC": "Tidak beli ≤ 3 hari sebelum FOMC",
    "DELAY_FOMC": "Tunda beli sampai setelah FOMC",
    "SKIP_BI": "Tidak beli ≤ 3 hari sebelum RDG BI",
    "DELAY_BI": "Tunda beli sampai setelah RDG BI",
}
DROP_THRESHOLD = {"IDX": -5.0, "CRYPTO": -10.0}


# =============================================================================
# DATA PASAR & KALENDER
# =============================================================================

def _yf_close(symbols: Sequence[str]) -> Optional[pd.Series]:
    import technical_engine as te
    for sym in symbols:
        try:
            df = te._yf_download.__wrapped__(sym, "1d", "max")       # type: ignore[attr-defined]
            if df is not None and len(df) > 250:
                s = df["Close"].astype(float)
                s.index = sm._date_index(s.index)
                return s[~s.index.duplicated(keep="last")]
        except Exception as exc:
            logger.warning("%s gagal: %s", sym, exc)
    return None


def load_market(asset_class: str, loader: Optional[Callable] = None) -> Dict[str, Optional[pd.Series]]:
    """Seri harga penutupan untuk kondisi pasar: {"index": IHSG/BTC, "fx": USD/IDR (IDX saja)}."""
    if asset_class == "CRYPTO":
        loader = loader or bt.load_history
        try:
            df, _ = loader("BTC/USDT", "1d")
            s = df["Close"].astype(float)
            s.index = sm._date_index(s.index)
            return {"index": s[~s.index.duplicated(keep="last")], "fx": None}
        except Exception as exc:
            logger.warning("BTC gagal: %s", exc)
            return {"index": None, "fx": None}
    return {"index": _yf_close(["^JKSE"]), "fx": _yf_close(["USDIDR=X", "IDR=X"])}


def load_events(asset_class: str) -> Tuple[Dict[str, List[date]], List[str]]:
    """{"FOMC": [...], "BI": [...]} + catatan sumber."""
    notes: List[str] = []
    try:
        import cb_engine as cbe
        fomc_2026 = list(getattr(cbe, "FOMC_DECISION_DATES", ()))
    except Exception:
        fomc_2026 = []
    events: Dict[str, List[date]] = {"FOMC": sorted({date.fromisoformat(d) for d in (*FOMC_HISTORY, *fomc_2026)})}
    if asset_class == "IDX":
        try:
            import cb_engine as cbe
            rows = cbe._bi()                                           # [(iso, rate), …] dari bi.go.id
            bi = sorted({date.fromisoformat(d) for d, _ in rows if d >= "2021-01-01"})
            if len(bi) >= 30:                      # ±12 RDG per tahun → harus ada ≥ 30 sejak 2021
                events["BI"] = bi
                notes.append(f"Tanggal RDG BI: {len(bi)} pengumuman dari bi.go.id.")
            else:
                notes.append(f"Tabel bi.go.id hanya memuat {len(bi)} tanggal sejak 2021 (sepertinya hanya saat suku "
                             "bunga berubah, bukan setiap RDG) — aturan BI dilewati agar tidak menyesatkan.")
        except Exception as exc:
            notes.append(f"Tanggal RDG BI tidak terbaca ({type(exc).__name__}) — aturan BI dilewati.")
    return events, notes


# =============================================================================
# EVALUASI
# =============================================================================

@dataclass
class RegimeReport:
    asset_class: str
    horizon: int
    table: pd.DataFrame
    summary: Dict[str, Any]
    errors: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0


def _entry_after(s: tl._Series, dates: pd.DatetimeIndex, i: int, e: int, ev: date, cost: float) -> float:
    """Beli di open hari bursa pertama SETELAH tanggal event, jual close hari e (SL 1,5×ATR). 0 bila tidak sempat."""
    j = int(dates.searchsorted(pd.Timestamp(ev), side="right"))
    if j <= i or j >= e:
        return 0.0
    atr = s.atr[j - 1]
    stop = s.o[j] - STOP_ATR * atr if np.isfinite(atr) else None
    r = tl._hold(s, j, e, stop)
    return (r - cost) if np.isfinite(r) else 0.0


def evaluate(frames: Dict[str, pd.DataFrame], horizon: int, cost: float, asset_class: str,
             market: Dict[str, Optional[pd.Series]], events: Dict[str, List[date]],
             oos: Optional[pd.DataFrame] = None) -> RegimeReport:
    notes: List[str] = []
    empty = RegimeReport(asset_class, horizon, pd.DataFrame(), {}, notes=notes)
    if oos is None:
        panel, feats = sm.build_panel(frames, horizon)
        oos = sm.oos_scores(panel, feats, horizon)
    if oos is None or oos.empty:
        notes.append("Skor Kekuatan out-of-sample tidak bisa dihitung.")
        return empty
    series = {t: tl._prepare(df) for t, df in frames.items()}
    dates_by_t = {t: pd.DatetimeIndex(sorted(s.pos, key=s.pos.get)) for t, s in series.items() if s}

    # Kondisi pasar per tanggal (dibaca di close hari sinyal)
    cond: Dict[str, pd.Series] = {}
    idx = market.get("index")
    if idx is not None and len(idx) > 220:
        cond["KAS_TREND"] = idx < idx.rolling(200, min_periods=200).mean()
        cond["KAS_DROP"] = (idx / idx.shift(20) - 1) * 100 <= DROP_THRESHOLD.get(asset_class, -5.0)
    else:
        notes.append("Seri indeks pasar tidak tersedia — aturan KAS_TREND/KAS_DROP dilewati.")
    fx = market.get("fx")
    if asset_class == "IDX":
        if fx is not None and len(fx) > 30:
            cond["KAS_RUPIAH"] = (fx / fx.shift(20) - 1) * 100 >= 2.0
        else:
            notes.append("Seri USD/IDR tidak tersedia — aturan KAS_RUPIAH dilewati.")

    q5 = oos[oos["q"] == 5]
    all_dates = pd.DatetimeIndex(sorted(oos["date"].unique()))
    rows: List[Dict[str, Any]] = []
    ev_names = [k for k in ("FOMC", "BI") if events.get(k)]
    for d, grp in q5.groupby("date"):
        d = pd.Timestamp(d)
        pos_d = int(all_dates.searchsorted(d))
        window = all_dates[pos_d + 1: pos_d + 1 + EVENT_WINDOW]
        upcoming: Dict[str, Optional[date]] = {}
        for k in ev_names:
            hit = [ev for ev in events[k] if len(window) and window[0].date() <= ev <= window[-1].date()]
            upcoming[k] = hit[0] if hit else None
        base, delayed = [], {k: [] for k in ev_names}
        for t in grp["ticker"]:
            s = series.get(t)
            i = s.pos.get(d) if s else None
            if i is None or i + horizon >= len(s.c):
                continue
            e = i + horizon
            atr = s.atr[i]
            stop = s.o[i + 1] - STOP_ATR * atr if np.isfinite(atr) else None
            r = tl._hold(s, i + 1, e, stop)
            if not np.isfinite(r):
                continue
            base.append(r - cost)
            for k in ev_names:
                delayed[k].append(_entry_after(s, dates_by_t[t], i, e, upcoming[k], cost)
                                  if upcoming[k] else r - cost)
        if not base:
            continue
        b = float(np.mean(base))
        row: Dict[str, Any] = {"date": d, "BASE": b}
        for k, c in cond.items():
            v = c.asof(d) if len(c) else None
            flag = bool(v) if v is not None and v == v else False      # NaN / sebelum data → tidak kas
            row[k] = 0.0 if flag else b
            row[f"{k}_cash"] = flag
        for k in ev_names:
            row[f"SKIP_{k}"] = 0.0 if upcoming[k] else b
            row[f"SKIP_{k}_cash"] = bool(upcoming[k])
            row[f"DELAY_{k}"] = float(np.mean(delayed[k]))
            row[f"DELAY_{k}_cash"] = bool(upcoming[k])
        rows.append(row)
    if len(rows) < 60:
        notes.append(f"Hanya {len(rows)} tanggal putaran — terlalu sedikit.")
        return empty
    R = pd.DataFrame(rows).set_index("date").sort_index()
    dates = R.index
    edges = [dates[int(len(dates) * k / sm.N_FOLDS)] for k in range(1, sm.N_FOLDS)]
    folds = pd.Series(np.searchsorted(np.array(edges), dates, side="right"), index=dates)

    base_cvar = tl._cvar(R["BASE"])
    out = [{"rule": "BASE", "label": RULE_LABELS["BASE"], "avg_round": round(float(R["BASE"].mean()), 3),
            "worst5": round(base_cvar, 2), "cash_share": 0.0, "verdict": "PEMBANDING"}]
    for k in [c for c in RULE_LABELS if c != "BASE" and c in R.columns]:
        st = tl._diff_stats(R[k] - R["BASE"], horizon, folds)
        cv = tl._cvar(R[k])
        gain = cv - base_cvar
        verdict = tl._stop_verdict(st, gain)
        if verdict == tl.V_BETTER and not k.startswith("DELAY"):
            # Pembanding acak: melewatkan putaran ACAK dengan porsi yang sama juga "membaik" bila rata-rata
            # strategi negatif. Wajib lebih baik daripada pembanding acak itu (kondisi benar-benar informatif).
            flag = R[f"{k}_cash"].astype(float)
            adj = (R[k] - R["BASE"]) + flag * float(R["BASE"].mean())
            st_adj = tl._diff_stats(adj, horizon, folds)
            fl = flag.to_numpy(bool)
            bv = R["BASE"].to_numpy(float)
            rng0 = np.random.default_rng(11)
            sh_means = [float(np.where(np.roll(fl, int(sh)), 0.0, bv).mean())
                        for sh in rng0.integers(20, max(21, len(fl) - 20), 300)]
            beats_shift = float(R[k].mean()) > float(np.quantile(sh_means, 0.95))
            if not (st_adj.get("ci_lo") is not None and st_adj["ci_lo"] > 0 and beats_shift):
                verdict = tl.V_SAME
                notes.append(f"{RULE_LABELS[k]}: lebih baik dari strategi, tetapi tidak lebih baik dari melewatkan "
                             "putaran secara acak → TIDAK BEDA.")
        if verdict == tl.V_PROTECT and not k.startswith("DELAY"):
            # Melewatkan X% putaran secara ACAK juga memperkecil kerugian terburuk (setara posisi lebih kecil).
            # MELINDUNGI hanya bila 5% terburuknya lebih baik daripada 95% dari 300 pembanding acak (geser melingkar).
            flag = R[f"{k}_cash"].to_numpy(bool)
            base_v = R["BASE"].to_numpy(float)
            rng = np.random.default_rng(7)
            # geser melingkar (bukan acak per hari) agar pola blok kondisi pasar tetap sama
            shifts = rng.integers(20, max(21, len(flag) - 20), 300)
            plac = [tl._cvar(pd.Series(np.where(np.roll(flag, int(sh)), 0.0, base_v))) for sh in shifts]
            plac_cv = float(np.quantile(plac, 0.95))          # harus lebih baik dari 95% pembanding acak
            if not cv > plac_cv:
                verdict = tl.V_SAME
                notes.append(f"{RULE_LABELS[k]}: kerugian terburuk mengecil ({base_cvar:.2f}% → {cv:.2f}%), tetapi "
                             f"melewatkan {flag.mean() * 100:.0f}% putaran secara acak bisa memberi {plac_cv:.2f}% (persentil 95) "
                             "→ tidak lebih melindungi daripada sekadar memperkecil ukuran posisi → TIDAK BEDA.")
        out.append({"rule": k, "label": RULE_LABELS[k], "avg_round": round(float(R[k].mean()), 3),
                    "worst5": round(cv, 2), "cash_share": round(float(R[f"{k}_cash"].mean()) * 100, 1),
                    "diff": st.get("mean"), "ci_lo": st.get("ci_lo"), "ci_hi": st.get("ci_hi"),
                    "folds": f"{st.get('folds_pos', 0)}/{st.get('folds_valid', 0)}",
                    "worst5_gain": round(gain, 2), "verdict": verdict})
    table = pd.DataFrame(out)
    good = table[table["verdict"].isin([tl.V_BETTER, tl.V_PROTECT])]
    rec = "BASE"
    if len(good):
        good = good.assign(_o=good["verdict"].map({tl.V_BETTER: 0, tl.V_PROTECT: 1}))
        rec = str(good.sort_values(["_o", "avg_round"], ascending=[True, False]).iloc[0]["rule"])
    summary = {"asset_class": asset_class, "horizon": horizon, "cost_pct": cost, "n_rounds": int(len(R)),
               "start": str(dates[0].date()), "end": str(dates[-1].date()), "recommended": rec,
               "stop_atr": STOP_ATR}
    return RegimeReport(asset_class, horizon, table, summary, notes=notes)


def run_regime_lab(tickers: Sequence[str], progress: Optional[Callable[[int, int, str], None]] = None,
                   loader: Optional[Callable[[str, str], Tuple[pd.DataFrame, str]]] = None,
                   market: Optional[Dict[str, Optional[pd.Series]]] = None,
                   events: Optional[Dict[str, List[date]]] = None, save: bool = True,
                   max_workers: int = 6) -> RegimeReport:
    """Muat histori, kondisi pasar & kalender, jalankan uji. Tidak raise."""
    started = time.time()
    loader = loader or bt.load_history
    tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    classes = {normalize_ticker(t).asset_class.value for t in tickers}
    asset_class = classes.pop() if len(classes) == 1 else "MIXED"
    horizon = int(bt.DEFAULT_HORIZON["1d"])
    if asset_class not in ("IDX", "CRYPTO"):
        return RegimeReport(asset_class, horizon, pd.DataFrame(), {}, {"*": "Pilih Saham IDX atau Crypto."})
    frames: Dict[str, pd.DataFrame] = {}
    errors: Dict[str, str] = {}

    def _one(t: str):
        try:
            df, _src = loader(t, "1d")
            return t, df, None
        except Exception as exc:
            return t, None, f"{type(exc).__name__}: {str(exc)[:160]}"

    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qp-regime") as pool:
        for i, (t, df, err) in enumerate(pool.map(_one, tickers), start=1):
            if err:
                errors[t] = err
            elif df is None or len(df) < sm.WARMUP_BARS + horizon + 5:
                errors[t] = "Histori terlalu pendek."
            else:
                frames[t] = df
            if progress:
                progress(i, len(tickers), t)
    notes: List[str] = []
    try:
        if market is None:
            market = load_market(asset_class, loader)
        if events is None:
            events, ev_notes = load_events(asset_class)
            notes.extend(ev_notes)
        rep = evaluate(frames, horizon, bt.DEFAULT_COST_PCT.get(asset_class, 0.2), asset_class, market, events)
    except Exception as exc:  # pragma: no cover - jaring pengaman
        logger.exception("regime_lab gagal")
        rep = RegimeReport(asset_class, horizon, pd.DataFrame(), {}, {"*": f"{type(exc).__name__}: {exc}"})
    rep.notes = notes + rep.notes
    rep.errors.update(errors)
    rep.elapsed_s = round(time.time() - started, 2)
    if save and rep.summary:
        _save(rep)
    return rep


def _save(rep: RegimeReport) -> None:
    try:
        data = json.loads(STORE.read_text(encoding="utf-8")) if STORE.exists() else {}
    except Exception:
        data = {}
    data[rep.asset_class] = {"summary": rep.summary, "table": rep.table.to_dict("records"), "notes": rep.notes,
                             "created": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    try:
        STORE.parent.mkdir(parents=True, exist_ok=True)
        STORE.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as exc:
        logger.warning("Gagal menyimpan regime_lab: %s", exc)


def load_saved(asset_class: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(STORE.read_text(encoding="utf-8")).get(asset_class)
    except Exception:
        return None


__all__ = ["run_regime_lab", "evaluate", "load_saved", "load_market", "load_events", "RegimeReport",
           "RULE_LABELS", "FOMC_HISTORY"]


if __name__ == "__main__":
    import sys
    cls = (sys.argv[1] if len(sys.argv) > 1 else "IDX").upper()
    uni = bt.LARGE_UNIVERSE.get(cls, [])
    print(f"Regime Lab · {cls} · {len(uni)} ticker …")
    r = run_regime_lab(uni, progress=lambda i, n, t: print(f"\r  {i}/{n} {t:12s}", end=""))
    print()
    pd.set_option("display.width", 220)
    print(r.summary)
    if not r.table.empty:
        print(r.table.drop(columns=["ci_lo", "ci_hi"], errors="ignore").to_string(index=False))
    for n in r.notes:
        print("•", n)
    if r.errors:
        print(f"{len(r.errors)} ticker gagal, mis.: {list(r.errors.items())[:2]}")
