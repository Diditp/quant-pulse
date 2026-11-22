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

CLI (pakai python di venv):
    python edge_lab.py HORIZON IDX CRYPTO      # keduanya sekaligus (atau salah satu)
    python edge_lab.py SHOW
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    return {k: v for k, v in _read().items() if k.startswith("horizon_")}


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
# CLI
# =============================================================================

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
    return lines


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.WARNING)
    cmd = (argv[1] if len(argv) > 1 else "SHOW").upper()
    extra = [a.upper() for a in argv[2:]]
    t0 = time.time()
    if cmd == "HORIZON":
        for cls in [c for c in extra if c in ("IDX", "CRYPTO")] or ["IDX"]:   # mis. HORIZON IDX CRYPTO
            run_horizon(cls, progress=_cli_progress)
    elif cmd != "SHOW":
        print(__doc__)
        return
    print("\n".join(_summary_lines(load_saved())) or "Belum ada hasil.")
    print(f"({time.time() - t0:.0f} detik)")


if __name__ == "__main__":
    main(sys.argv)
