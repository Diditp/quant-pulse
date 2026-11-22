"""
QuantPulse · position_sizing.py
===============================
Kalkulator ukuran posisi (lot) berbasis risiko untuk Saham IDX, Crypto, dan Forex/emas.

Prinsip: tentukan dulu berapa rupiah/dolar yang rela hilang bila stop loss kena (risiko % modal),
lalu ukuran posisi = uang risiko ÷ (jarak entry ke stop loss per unit). Biaya transaksi ikut dihitung.

Semua fungsi murni (tanpa Streamlit) dan memvalidasi input → mengembalikan SizingResult dengan pesan error
yang jelas, tidak pernah melempar exception untuk input yang salah.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

IDX_LOT_SHARES = 100
IDX_FEE_BUY = 0.0015       # ±0,15% (umum di broker Indonesia, sudah termasuk pajak/levy)
IDX_FEE_SELL = 0.0025      # ±0,25% (termasuk PPh final 0,1%)
CRYPTO_FEE = 0.001         # ±0,1% per sisi (spot)
FX_CONTRACT = 100_000      # 1 lot standar
XAU_CONTRACT = 100         # 1 lot emas = 100 troy ounce


@dataclass
class SizingResult:
    ok: bool
    error: str = ""
    units: float = 0.0              # lembar / koin / lot forex
    unit_label: str = ""
    lots: float = 0.0               # lot saham (100 lembar) atau lot forex
    position_value: float = 0.0     # nilai posisi (mata uang akun)
    risk_amount: float = 0.0        # rugi bila kena SL, termasuk biaya
    risk_pct: float = 0.0           # % modal
    margin: Optional[float] = None
    reward_amount: Optional[float] = None
    rr: Optional[float] = None
    currency: str = ""
    notes: List[str] = field(default_factory=list)


def _bad(msg: str) -> SizingResult:
    return SizingResult(ok=False, error=msg)


def _check(capital: float, risk_pct: float, entry: float, stop: float) -> Optional[str]:
    vals = (capital, risk_pct, entry, stop)
    if any(v is None or not isinstance(v, (int, float)) or math.isnan(v) for v in vals):
        return "Isi semua angka (modal, risiko, entry, stop loss)."
    if capital <= 0 or entry <= 0 or stop <= 0:
        return "Modal, entry, dan stop loss harus lebih dari 0."
    if not 0 < risk_pct <= 10:
        return "Risiko per posisi sebaiknya 0,1–10% modal (umumnya 1%)."
    if entry == stop:
        return "Stop loss tidak boleh sama dengan entry."
    return None


def size_idx(capital: float, risk_pct: float, entry: float, stop: float, target: Optional[float] = None,
             max_alloc_pct: float = 25.0, fee_buy: float = IDX_FEE_BUY, fee_sell: float = IDX_FEE_SELL) -> SizingResult:
    """Saham IDX (long saja). 1 lot = 100 lembar."""
    err = _check(capital, risk_pct, entry, stop)
    if err:
        return _bad(err)
    if stop >= entry:
        return _bad("Saham IDX hanya bisa beli (long): stop loss harus di bawah harga beli.")
    risk_budget = capital * risk_pct / 100
    loss_per_share = (entry - stop) + entry * fee_buy + stop * fee_sell
    lots_risk = math.floor(risk_budget / (loss_per_share * IDX_LOT_SHARES))
    lots_cap = math.floor(capital * max_alloc_pct / 100 / (entry * (1 + fee_buy) * IDX_LOT_SHARES))
    lots = max(0, min(lots_risk, lots_cap))
    res = SizingResult(ok=True, currency="Rp", unit_label="lembar")
    if lots_cap < lots_risk:
        res.notes.append(f"Dibatasi alokasi maks {max_alloc_pct:.0f}% modal per saham.")
    if lots == 0:
        res.notes.append("Modal atau risiko terlalu kecil untuk 1 lot dengan stop loss ini.")
    shares = lots * IDX_LOT_SHARES
    res.lots, res.units = lots, shares
    res.position_value = shares * entry * (1 + fee_buy)
    res.risk_amount = shares * loss_per_share
    res.risk_pct = res.risk_amount / capital * 100
    if target and target > entry and shares:
        res.reward_amount = shares * ((target - entry) - entry * fee_buy - target * fee_sell)
        res.rr = res.reward_amount / res.risk_amount if res.risk_amount else None
    return res


def size_crypto(capital: float, risk_pct: float, entry: float, stop: float, target: Optional[float] = None,
                leverage: float = 1.0, fee: float = CRYPTO_FEE, min_notional: float = 5.0) -> SizingResult:
    """Crypto spot (leverage 1) atau futures (leverage >1). Long bila stop < entry, short bila stop > entry."""
    err = _check(capital, risk_pct, entry, stop)
    if err:
        return _bad(err)
    if not 1 <= leverage <= 125:
        return _bad("Leverage 1–125×.")
    long = stop < entry
    risk_budget = capital * risk_pct / 100
    loss_per_coin = abs(entry - stop) + (entry + stop) * fee
    qty = risk_budget / loss_per_coin
    notional = qty * entry
    res = SizingResult(ok=True, currency="USDT", unit_label="koin")
    max_notional = capital * leverage
    if notional > max_notional:
        qty = max_notional / entry * 0.98
        notional = qty * entry
        res.notes.append(f"Dibatasi modal × leverage ({leverage:g}×).")
    if notional < min_notional:
        res.notes.append(f"Nilai order < {min_notional:g} USDT — biasanya di bawah minimum bursa.")
    res.units = qty
    res.position_value = notional
    res.margin = notional / leverage
    res.risk_amount = qty * loss_per_coin
    res.risk_pct = res.risk_amount / capital * 100
    if leverage > 1:
        liq_move = 1 / leverage * 100
        stop_move = abs(entry - stop) / entry * 100
        if stop_move >= liq_move * 0.8:
            res.notes.append(f"Bahaya: stop loss ({stop_move:.1f}%) mendekati jarak likuidasi (±{liq_move:.1f}%). "
                             "Kecilkan leverage.")
    if target and ((target > entry) == long) and target != entry:
        res.reward_amount = qty * (abs(target - entry) - (entry + target) * fee)
        res.rr = res.reward_amount / res.risk_amount if res.risk_amount else None
    res.notes.append("Posisi " + ("beli (long)" if long else "jual (short)") + ".")
    return res


def pip_size(pair: str) -> float:
    p = pair.upper().replace("/", "").replace("=X", "")
    if p.startswith("XAU"):
        return 0.01
    return 0.01 if p.endswith("JPY") else 0.0001


def size_forex(capital: float, risk_pct: float, pair: str, entry: float, stop: float,
               target: Optional[float] = None, leverage: float = 100.0, quote_to_account: Optional[float] = None,
               account_ccy: str = "USD") -> SizingResult:
    """Forex & XAU/USD. Akun dalam USD (default) — nilai pip dikonversi otomatis untuk pair XXX/USD dan USD/XXX.
    Pair silang (mis. EUR/JPY) butuh `quote_to_account` = kurs mata uang quote → USD (mis. JPY→USD 0.0067)."""
    err = _check(capital, risk_pct, entry, stop)
    if err:
        return _bad(err)
    p = pair.upper().replace("/", "").replace("=X", "")
    if len(p) != 6:
        return _bad("Tulis pair 6 huruf, mis. EURUSD, USDJPY, XAUUSD.")
    base, quote = p[:3], p[3:]
    contract = XAU_CONTRACT if base == "XAU" else FX_CONTRACT
    pip = pip_size(p)
    pips = abs(entry - stop) / pip
    if account_ccy != "USD":
        return _bad("Saat ini akun dihitung dalam USD.")
    if quote == "USD":
        conv = 1.0
    elif base == "USD":
        conv = 1.0 / entry
    elif quote_to_account:
        conv = quote_to_account
    else:
        return _bad(f"Pair silang {base}/{quote}: isi kurs {quote}→USD agar nilai pip bisa dihitung.")
    pip_value_lot = contract * pip * conv           # USD per pip per 1 lot standar
    risk_budget = capital * risk_pct / 100
    lots = risk_budget / (pips * pip_value_lot)
    lots_rounded = math.floor(lots * 100) / 100       # kelipatan 0,01 lot (micro)
    res = SizingResult(ok=True, currency="USD", unit_label="lot")
    if lots_rounded <= 0:
        res.notes.append("Modal/risiko terlalu kecil — di bawah 0,01 lot.")
    res.lots = res.units = lots_rounded
    notional_usd = lots_rounded * contract * entry * conv
    res.position_value = notional_usd
    res.margin = notional_usd / leverage if leverage else None
    res.risk_amount = lots_rounded * pips * pip_value_lot
    res.risk_pct = res.risk_amount / capital * 100
    long = stop < entry
    if target and ((target > entry) == long):
        res.reward_amount = lots_rounded * abs(target - entry) / pip * pip_value_lot
        res.rr = res.reward_amount / res.risk_amount if res.risk_amount else None
    res.notes.append(f"Jarak stop {pips:,.1f} pip · nilai pip ±{pip_value_lot:,.2f} USD per 1 lot · "
                     f"{'beli' if long else 'jual'}.")
    if res.margin and res.margin > capital * 0.5:
        res.notes.append("Margin terpakai > 50% modal — terlalu besar.")
    res.notes.append("Spread & komisi broker belum dihitung (biasanya 0,5–3 pip).")
    return res
