"""
gold_cme.py — panel emas gaya CME (INFO, BELUM teruji sebagai sinyal)
====================================================================

* COT emas (CFTC, resmi & gratis): posisi Managed Money (hedge fund) net, perubahan mingguan & 4 minggu
  (laporan Disaggregated; cadangan: Legacy non-commercial).
* Basis futures − spot: harga GC=F (futures COMEX bulan aktif, sama dengan chart XAUUSD di aplikasi) dikurangi harga
  XAUUSD di MetaTrader Anda (diisi manual — harga broker berbeda-beda) → semua strike CME dikonversi ke harga MT.
* Level opsi: disalin manual dari CME QuikStrike (butuh login; situs CME tidak boleh diambil otomatis) → tabel strike,
  Call OI, Put OI. Aplikasi menghitung level terbesar, "max pain", dan menggambar strike di chart XAUUSD.

Kenapa tidak otomatis dari cmegroup.com: halaman CME memakai data internal yang dilindungi anti-bot dan ketentuan
penggunaannya membatasi pengambilan otomatis; data resmi per strike = CME DataMine (berbayar).

CLI: python gold_cme.py PROBE   # cek COT & harga GC=F
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

import backtest_engine as bt

logger = logging.getLogger("quantpulse.gold_cme")

LEVELS_FILE = bt.CACHE_DIR / "research" / "gold_levels.json"
CFTC_DISAGG = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
CFTC_LEGACY = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
GOLD_CODE = "088691"                       # COMEX Gold (100 oz)


def _get_json(url: str, params: Dict[str, Any]) -> Any:
    import macro_sentiment_fetcher as msf
    return msf._http_get_json(url, "cftc", params=params, timeout=25)


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


# =============================================================================
# COT
# =============================================================================

def fetch_cot_gold(weeks: int = 9) -> Dict[str, Any]:
    """Managed Money net (long − short) emas beberapa minggu terakhir. Cadangan: Legacy non-commercial."""
    params = {"cftc_contract_market_code": GOLD_CODE, "$order": "report_date_as_yyyy_mm_dd DESC", "$limit": weeks}
    rows, kind, err = None, "Managed Money (hedge fund)", None
    try:
        rows = _get_json(CFTC_DISAGG, params)
        if not rows or "m_money_positions_long_all" not in rows[0]:
            raise ValueError("kolom managed money tidak ada")
        series = [{"date": r["report_date_as_yyyy_mm_dd"][:10], "long": _f(r.get("m_money_positions_long_all")),
                   "short": _f(r.get("m_money_positions_short_all")), "oi": _f(r.get("open_interest_all"))}
                  for r in rows]
    except Exception as exc:  # noqa: BLE001
        err = f"Disaggregated: {type(exc).__name__}: {str(exc)[:80]}"
        try:
            rows = _get_json(CFTC_LEGACY, params)
            kind = "Non-commercial (spekulan besar)"
            series = [{"date": r["report_date_as_yyyy_mm_dd"][:10], "long": _f(r.get("noncomm_positions_long_all")),
                       "short": _f(r.get("noncomm_positions_short_all")), "oi": _f(r.get("open_interest_all"))}
                      for r in rows or []]
        except Exception as exc2:  # noqa: BLE001
            return {"ok": False, "error": f"{err} | Legacy: {type(exc2).__name__}: {str(exc2)[:80]}"}
    if not series:
        return {"ok": False, "error": err or "kosong"}
    for s in series:
        s["net"] = s["long"] - s["short"]
    cur = series[0]
    wk = cur["net"] - series[1]["net"] if len(series) > 1 else None
    m4 = cur["net"] - series[4]["net"] if len(series) > 4 else None
    long4 = cur["long"] - series[4]["long"] if len(series) > 4 else None
    short4 = cur["short"] - series[4]["short"] if len(series) > 4 else None

    def _move(x: Optional[float], base: float, up: str, down: str) -> str:
        if x is None or base <= 0:
            return ""
        pct = x / base * 100
        return up if pct > 3 else down if pct < -3 else "tetap"
    lw = _move(long4, series[4]["long"] if len(series) > 4 else 0, "beli bertambah", "beli berkurang")
    sw = _move(short4, series[4]["short"] if len(series) > 4 else 0, "jual bertambah", "jual berkurang")
    reading = (f"4 minggu: posisi {lw.replace('tetap', 'beli tetap')}, {sw.replace('tetap', 'jual tetap')}"
               if lw and sw else ("menambah posisi beli" if (m4 or 0) > 0 else "net turun" if (m4 or 0) < 0 else "tetap"))
    return {"ok": True, "kind": kind, "date": cur["date"], "net": cur["net"], "long": cur["long"], "short": cur["short"],
            "oi": cur["oi"], "chg_1w": wk, "chg_4w": m4, "long_chg_4w": long4, "short_chg_4w": short4,
            "reading": reading,
            "series": list(reversed(series)), "note": err}


# =============================================================================
# LEVEL OPSI (manual)
# =============================================================================

_LINE = re.compile(r"(\d{3,5}(?:[.,]\d+)?)\D+?(\d[\d.,]*)\D+?(\d[\d.,]*)")


def _num(s: str) -> float:
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):        # 1.075 = seribu tujuh puluh lima
        s = s.replace(".", "")
    return float(s.replace(",", ""))


def parse_levels(text: str) -> List[Dict[str, float]]:
    """Baris tempelan → [{strike, call, put}]. Format longgar: '3650 175 151', '3650 C175 P151', '3650;175;151'."""
    out: Dict[float, Dict[str, float]] = {}
    for line in str(text or "").splitlines():
        m = _LINE.search(line.replace("C", " ").replace("P", " ").replace("c", " ").replace("p", " "))
        if not m:
            continue
        try:
            k, c, p = float(m.group(1).replace(",", ".")), _num(m.group(2)), _num(m.group(3))
        except ValueError:
            continue
        if 500 <= k <= 20000:
            row = out.setdefault(k, {"strike": k, "call": 0.0, "put": 0.0})
            row["call"] += c
            row["put"] += p
    return sorted(out.values(), key=lambda r: r["strike"])


def max_pain(rows: List[Dict[str, float]]) -> Optional[float]:
    """Strike yang membuat total nilai opsi pada kedaluwarsa paling kecil (konsep populer, belum teruji)."""
    if len(rows) < 3:
        return None
    strikes = [r["strike"] for r in rows]

    def pain(x: float) -> float:
        return sum(r["call"] * max(0.0, x - r["strike"]) + r["put"] * max(0.0, r["strike"] - x) for r in rows)
    return min(strikes, key=pain)


def summarize_levels(rows: List[Dict[str, float]], fut: Optional[float], basis: Optional[float]) -> Dict[str, Any]:
    if not rows:
        return {}
    top = sorted(rows, key=lambda r: r["call"] + r["put"], reverse=True)[:4]
    out = []
    for r in sorted(top, key=lambda r: r["strike"]):
        tot = r["call"] + r["put"]
        side = ("di atas harga" if fut and r["strike"] > fut else "di bawah harga" if fut else "")
        dom = "Call lebih banyak" if r["call"] > r["put"] * 1.3 else "Put lebih banyak" if r["put"] > r["call"] * 1.3 \
            else "seimbang"
        out.append({**r, "total": tot, "mt": r["strike"] - basis if basis is not None else None, "side": side, "dom": dom})
    mp = max_pain(rows)
    return {"top": out, "max_pain": mp, "max_pain_mt": (mp - basis) if mp is not None and basis is not None else None,
            "pcr": round(sum(r["put"] for r in rows) / max(sum(r["call"] for r in rows), 1.0), 2)}


def load_levels() -> Dict[str, Any]:
    try:
        return json.loads(LEVELS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def save_levels(text: str, mt_price: Optional[float], expiry: str) -> Dict[str, Any]:
    data = {"saved": datetime.now(timezone.utc).isoformat(timespec="minutes"), "date": date.today().isoformat(),
            "text": text, "rows": parse_levels(text), "mt_price": mt_price, "expiry": expiry}
    try:
        LEVELS_FILE.parent.mkdir(parents=True, exist_ok=True)
        LEVELS_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.warning("level emas gagal disimpan: %s", exc)
    return data


def chart_levels(max_age_days: int = 3) -> List[Dict[str, Any]]:
    """Strike terbesar dari tempelan terakhir (≤ max_age_days) untuk digambar di chart (harga futures = chart)."""
    d = load_levels()
    try:
        age = (date.today() - date.fromisoformat(d.get("date", "1900-01-01"))).days
    except ValueError:
        return []
    if age > max_age_days or not d.get("rows"):
        return []
    s = summarize_levels(d["rows"], None, None)
    lv = [{"y": r["strike"], "label": f"Opsi {r['strike']:.0f} · " + f"{r['total']:,.0f}".replace(",", ".") + " kontrak"} for r in s.get("top", [])]
    if s.get("max_pain"):
        lv.append({"y": s["max_pain"], "label": f"Max pain {s['max_pain']:.0f}"})
    return lv


def futures_price() -> Optional[float]:
    import technical_engine as te
    try:
        df = te._yf_download.__wrapped__("GC=F", "1d", "5d")  # type: ignore[attr-defined]
        return float(df["Close"].dropna().iloc[-1]) if df is not None and len(df) else None
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    if len(sys.argv) > 1 and sys.argv[1].upper() == "PROBE":
        t = time.time()
        cot = fetch_cot_gold()
        print("COT:", {k: v for k, v in cot.items() if k != "series"})
        print("GC=F:", futures_price())
        print(parse_levels("3600 554 521\n3650 C175 P151\n3675;139;162\n3700 300 266"))
        print(f"({time.time() - t:.1f} dtk)")
    else:
        print(__doc__)
