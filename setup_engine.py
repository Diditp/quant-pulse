"""
setup_engine.py
===============

QuantPulse — Setup Lab: regime filter + setup trading yang koheren.

Latar belakang
--------------
Backtest skor gabungan (Technical SOP) menunjukkan AUC ≈ 0.50 di IDX, Crypto, dan Forex.
Penyebab utamanya: skor menjumlahkan logika yang saling bertentangan (trend-following + mean-reversion).
Modul ini memecahnya menjadi SETUP terpisah, masing-masing dengan satu logika yang jelas:

    TREND_PULLBACK   Trend sehat (Close > EMA200, SMA50 > EMA200, ADX ≥ 18, HTF searah),
                     harga pullback ke area SMA20, RSI turun ke ≤50 lalu kembali naik (40–60),
                     candle konfirmasi searah trend.
    BREAKOUT         Close menembus high/low 20 bar sebelumnya, volume ≥ 1.5× SMA20,
                     ATR% mengembang di atas rata-ratanya, searah SMA50.
    RANGE_REVERSAL   Pasar sideways (ADX < 20), RSI keluar dari zona ekstrem (≤35 / ≥65, ambang SOP),
                     harga dalam 1 ATR dari tepi range 20 bar, candle pembalikan.

Regime (ADX 14): TRENDING ≥ 22 · RANGING < 18 · TRANSITION di antaranya.

Semua deteksi kausal (hanya memakai data s.d. bar t) dan tervektorisasi — dipakai identik oleh
engine live (bar terakhir) dan backtest (seluruh histori).

Kontrak publik:
    flags = detect_setups(indicators, htf_sign=None)   # DataFrame boolean per setup×arah + REGIME
    active = active_setups(indicators, htf_trend)       # list setup yang menyala di bar terakhir
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# Ambang regime
ADX_TRENDING = 22.0
ADX_RANGING = 18.0


@dataclass(frozen=True)
class SetupInfo:
    setup_id: str
    name: str
    icon: str
    logic: str
    best_for: str


SETUPS: Dict[str, SetupInfo] = {
    "TREND_PULLBACK": SetupInfo(
        "TREND_PULLBACK", "Trend Pullback", "🎯",
        "Searah trend EMA200 + HTF, pullback ke SMA20, RSI pulih dari ≤50, candle konfirmasi.",
        "Pasar trending (IDX, Crypto 4h/1d)"),
    "BREAKOUT": SetupInfo(
        "BREAKOUT", "Breakout Momentum", "🚀",
        "Tembus high/low 20 bar, volume ≥1.5× SMA20, ATR mengembang, searah SMA50.",
        "Momentum kuat (Crypto, saham likuid)"),
    "RANGE_REVERSAL": SetupInfo(
        "RANGE_REVERSAL", "Range Reversal", "🔄",
        "ADX < 20, RSI keluar dari ≤35/≥65 di tepi range 20 bar, candle pembalikan.",
        "Pasar sideways (Forex)"),
}

SETUP_COLUMNS: Dict[str, Dict[str, str]] = {
    sid: {"LONG": f"{sid}_LONG", "SHORT": f"{sid}_SHORT"} for sid in SETUPS
}


def classify_regime(adx: pd.Series) -> pd.Series:
    regime = pd.Series("TRANSITION", index=adx.index, dtype=object)
    regime[adx >= ADX_TRENDING] = "TRENDING"
    regime[adx < ADX_RANGING] = "RANGING"
    regime[adx.isna()] = "UNKNOWN"
    return regime


def detect_setups(ind: pd.DataFrame, htf_sign: Optional[np.ndarray] = None) -> pd.DataFrame:
    """
    Deteksi setup di setiap bar (vektor). `ind` = output technical_engine.compute_indicators.
    `htf_sign`: array sejajar index (+1 HTF up, −1 down, 0 tidak diketahui) untuk filter Trend Pullback.
    """
    c, o, h, l = ind["Close"], ind["Open"], ind["High"], ind["Low"]
    ema200, sma20, sma50 = ind["EMA_200"], ind["SMA_20"], ind["SMA_50"]
    rsi, atr, adx = ind["RSI_14"], ind["ATR_14"], ind["ADX_14"]
    hh20, ll20 = ind["HH_20"], ind["LL_20"]
    vol_ratio, atr_pct, atr_avg = ind["VOL_RATIO"], ind["ATR_PCT"], ind["ATR_PCT_AVG"]

    rsi_prev = rsi.shift(1)
    rsi_min5, rsi_max5 = rsi.rolling(5, min_periods=5).min(), rsi.rolling(5, min_periods=5).max()
    low_min5, high_max5 = l.rolling(5, min_periods=5).min(), h.rolling(5, min_periods=5).max()
    bull, bear = c > o, c < o
    rsi_mid = (rsi >= 40) & (rsi <= 60)

    htf = pd.Series(htf_sign if htf_sign is not None else np.zeros(len(ind)), index=ind.index)

    tp_long = ((c > ema200) & (sma50 > ema200) & (adx >= ADX_RANGING) & (htf >= 0)
               & (low_min5 <= sma20 + 0.25 * atr) & rsi_mid & (rsi > rsi_prev) & (rsi_min5 <= 50)
               & bull & (c > sma20))
    tp_short = ((c < ema200) & (sma50 < ema200) & (adx >= ADX_RANGING) & (htf <= 0)
                & (high_max5 >= sma20 - 0.25 * atr) & rsi_mid & (rsi < rsi_prev) & (rsi_max5 >= 50)
                & bear & (c < sma20))

    expanding = atr_pct > atr_avg
    bo_long = (c > hh20) & (vol_ratio >= 1.5) & expanding & (c > sma50) & bull
    bo_short = (c < ll20) & (vol_ratio >= 1.5) & expanding & (c < sma50) & bear

    rr_long = (adx < 20) & (rsi_prev <= 35) & (rsi > rsi_prev) & (l <= ll20 + 1.0 * atr) & bull
    rr_short = (adx < 20) & (rsi_prev >= 65) & (rsi < rsi_prev) & (h >= hh20 - 1.0 * atr) & bear

    out = pd.DataFrame({
        "TREND_PULLBACK_LONG": tp_long, "TREND_PULLBACK_SHORT": tp_short,
        "BREAKOUT_LONG": bo_long, "BREAKOUT_SHORT": bo_short,
        "RANGE_REVERSAL_LONG": rr_long, "RANGE_REVERSAL_SHORT": rr_short,
    }, index=ind.index).fillna(False).astype(bool)
    out["REGIME"] = classify_regime(adx)
    return out


def active_setups(ind: pd.DataFrame, htf_trend: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Setup yang menyala di bar terakhir (untuk engine live)."""
    if ind is None or len(ind) < 30:
        return []
    sign = np.zeros(len(ind))
    if htf_trend:
        sign[-1] = 1 if htf_trend.get("trend") == "UP" else -1
    flags = detect_setups(ind.tail(260), sign[-min(len(ind), 260):])
    last = flags.iloc[-1]
    out: List[Dict[str, Any]] = []
    for sid, info in SETUPS.items():
        for direction, col in SETUP_COLUMNS[sid].items():
            if bool(last[col]):
                out.append({"setup_id": sid, "name": info.name, "icon": info.icon, "direction": direction,
                            "regime": str(last["REGIME"]), "logic": info.logic})
    return out


def current_regime(ind: pd.DataFrame) -> str:
    if ind is None or "ADX_14" not in ind or ind["ADX_14"].dropna().empty:
        return "UNKNOWN"
    return str(classify_regime(ind["ADX_14"].tail(1)).iloc[-1])


__all__ = ["SETUPS", "SETUP_COLUMNS", "SetupInfo", "ADX_TRENDING", "ADX_RANGING",
           "classify_regime", "detect_setups", "active_setups", "current_regime"]
