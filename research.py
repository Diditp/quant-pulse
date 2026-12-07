"""
research.py — riset jangka panjang per pasar (INFO, BELUM teruji sebagai sinyal)
================================================================================

Kerangka 6 pertanyaan (fundamental · struktur suplai · valuasi · adopsi/kinerja · risiko · nilai untuk pemegang)
diterjemahkan ke tiap pasar. Tidak mengubah Keputusan (Skor Kekuatan) — hanya penyaring risiko & alasan.

Saham IDX  : dilusi (perubahan jumlah saham dari laporan BEI), riwayat dividen & rasio dividen (Yahoo + EPS BEI),
             PER/PBV pembanding sesektor (harga dari cache fundamental, EPS & nilai buku dari BEI).
Crypto     : valuasi vs koin sekategori (CoinGecko: MC, FDV, FDV/MC, % beredar), adopsi (DefiLlama: fees & revenue
             30 hari + tren, MC ÷ fees setahun), catatan manual "nilai token".
Forex      : rapor ekonomi per mata uang — suku bunga (menu Bank sentral), inflasi tahunan (OECD; cadangan ECB untuk
             EUR), suku bunga riil, dan selisihnya per pair.

Semua pengambilan jaringan disimpan di .qp_cache/research/ dan dipanggil lewat tombol (tidak otomatis).

CLI (venv):  python research.py PROBE        # cek semua sumber → .qp_cache/research_probe.txt
             python research.py COIN UNI     # bedah satu koin
             python research.py CPI          # inflasi semua mata uang
             python research.py DIV BBCA     # dividen satu saham
"""
from __future__ import annotations

import json
import logging
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import backtest_engine as bt

logger = logging.getLogger("quantpulse.research")

CACHE = bt.CACHE_DIR / "research"
PROBE_FILE = bt.CACHE_DIR / "research_probe.txt"
NOTES_FILE = CACHE / "coin_notes.json"

Getter = Callable[[str, Optional[Dict[str, Any]]], Any]


def _default_get(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    import macro_sentiment_fetcher as msf   # session + circuit breaker yang sama dengan modul lain
    return msf._http_get_json(url, url.split("/")[2], params=params, timeout=20)


def _get_text(url: str) -> str:
    import cb_engine as cb                   # requests → cadangan curl_cffi
    return cb._get(url, "text/csv")


def _cache_read(name: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads((CACHE / f"{name}.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _cache_write(name: str, data: Any) -> None:
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = CACHE / f"{name}.tmp"
        tmp.write_text(json.dumps({"at": time.time(), "data": data}, ensure_ascii=False, default=str), encoding="utf-8")
        tmp.replace(CACHE / f"{name}.json")
    except Exception as exc:  # noqa: BLE001
        logger.warning("cache riset gagal ditulis: %s", exc)


def cached(name: str) -> Tuple[Any, Optional[float]]:
    """(data, umur jam) dari cache riset, atau (None, None)."""
    c = _cache_read(name)
    if not c:
        return None, None
    return c.get("data"), (time.time() - float(c.get("at", 0))) / 3600


# =============================================================================
# SAHAM IDX
# =============================================================================

def shares_series(stmts: List[Dict[str, Any]]) -> List[Tuple[str, int, float]]:
    """[(label, tahun, jumlah saham)] dari laba ÷ EPS tiap laporan (terbaru dulu). Perkiraan: EPS dibulatkan."""
    import fin_report
    out = []
    for s in stmts:
        c = s.get("cur") or {}
        ni, eps = c.get("net_income"), c.get("eps")
        if ni and eps and ni > 0 and eps > 0:
            out.append((f"{fin_report.PERIOD_LABEL.get(s['period'], s['period'])} {s['year']}", int(s["year"]), ni / eps))
    return out


def dilution(stmts: List[Dict[str, Any]], min_pct: float = 5.0) -> Optional[Dict[str, Any]]:
    """Perubahan jumlah saham ±2 tahun. ≥ min_pct = tanda dilusi (right issue, waran, konversi, ESOP)."""
    ser = shares_series(stmts)
    if len(ser) < 2:
        return None
    lab0, y0, sh0 = ser[0]
    old = [x for x in ser if x[1] <= y0 - 2] or [ser[-1]]
    lab1, _y1, sh1 = old[0]
    pct = (sh0 / sh1 - 1) * 100
    return {"pct": pct, "from": lab1, "to": lab0, "shares": sh0, "flag": pct >= min_pct, "buyback": pct <= -min_pct}


def fetch_dividends(code: str) -> Dict[str, Any]:
    """Riwayat dividen tunai per tahun (Yahoo). Disimpan ke cache riset."""
    import yfinance as yf
    s = yf.Ticker(f"{code}.JK").dividends
    by_year: Dict[str, float] = {}
    last12 = 0.0
    if s is not None and len(s):
        cutoff = datetime.now(timezone.utc).timestamp() - 365 * 86400
        for ts, v in s.items():
            by_year[str(ts.year)] = by_year.get(str(ts.year), 0.0) + float(v)
            if ts.timestamp() >= cutoff:
                last12 += float(v)
    data = {"by_year": by_year, "ttm": last12, "src": "Yahoo Finance"}
    _cache_write(f"div_{code}", data)
    return data


def dividend_view(code: str, stmts: List[Dict[str, Any]], price: Optional[float]) -> Optional[Dict[str, Any]]:
    """Dividen per tahun + rasio dividen (dibayar tahun t+1 ÷ EPS tahunan t, perkiraan) + yield 12 bulan."""
    data, age = cached(f"div_{code}")
    if data is None:
        return None
    eps_fy = {int(s["year"]): (s.get("cur") or {}).get("eps") for s in stmts if s.get("months") == 12}
    rows = []
    for y in sorted((int(k) for k in data["by_year"]), reverse=True)[:6]:
        dps = data["by_year"][str(y)]
        eps = eps_fy.get(y - 1)
        rows.append({"year": y, "dps": dps, "eps_prev": eps,
                     "payout": dps / eps * 100 if eps and eps > 0 else None})
    yld = data["ttm"] / price * 100 if price and data.get("ttm") else None
    return {"rows": rows, "yield": yld, "ttm": data.get("ttm"), "age_h": age, "src": data.get("src")}


def peer_valuation(codes: Sequence[str]) -> Dict[str, Dict[str, Optional[float]]]:
    """PER & PBV tiap kode: harga dari cache fundamental (tanpa jaringan), EPS 12 bln & nilai buku dari BEI."""
    import fin_report
    import fundamental_engine as fe
    fund = fe._read_cache()
    out = {}
    for c in codes:
        px = (fund.get(f"{c}.JK") or {}).get("price")
        if not px:                                       # cadangan: close terakhir dari cache histori Skor Kekuatan
            h = bt._hist_read(f"{c}.JK")
            try:
                px = float(h["df"]["Close"].dropna().iloc[-1]) if h else None
            except Exception:  # noqa: BLE001
                px = None
        sts = fin_report.cached_statements(c)
        tt = fin_report.ttm(sts) if sts else {}
        usd = "USD" in str((sts[0].get("info") or {}).get("currency", "")).upper() if sts else False
        pe = px / tt["eps_ttm"] if px and not usd and tt.get("eps_ttm") and tt["eps_ttm"] > 0 else None
        pbv = px / tt["bvps"] if px and not usd and tt.get("bvps") and tt["bvps"] > 0 else None
        out[c] = {"price": px, "pe": pe, "pbv": pbv}
    return out


# =============================================================================
# CRYPTO
# =============================================================================

COINGECKO_MARKETS = "https://api.coingecko.com/api/v3/coins/markets"
LLAMA_OVERVIEW = "https://api.llama.fi/overview/fees"


def fetch_markets(bases: Sequence[str], get: Getter = _default_get) -> Dict[str, Dict[str, Any]]:
    """{BASE: name, id, rank, price, mcap, fdv, fdv_mc, circ_pct, chg_30d, chg_1y} — simbol ganda → MC terbesar."""
    rows = get(COINGECKO_MARKETS, {"vs_currency": "usd", "symbols": ",".join(sorted({b.lower() for b in bases})),
                                   "per_page": 250, "price_change_percentage": "30d,1y"}) or []
    out: Dict[str, Dict[str, Any]] = {}
    for r in sorted(rows, key=lambda x: x.get("market_cap") or 0):
        b = str(r.get("symbol", "")).upper()
        circ, cap = r.get("circulating_supply"), r.get("max_supply") or r.get("total_supply")
        mc, fdv = r.get("market_cap"), r.get("fully_diluted_valuation")
        out[b] = {"name": r.get("name"), "id": r.get("id"), "rank": r.get("market_cap_rank"), "price": r.get("current_price"),
                  "mcap": mc, "fdv": fdv, "fdv_mc": (fdv / mc) if fdv and mc else None,
                  "circ_pct": (circ / cap * 100) if circ and cap else None,
                  "chg_30d": r.get("price_change_percentage_30d_in_currency"),
                  "chg_1y": r.get("price_change_percentage_1y_in_currency")}
    return out


def fetch_llama(kind: str = "dailyFees", get: Getter = _default_get) -> List[Dict[str, Any]]:
    """Daftar protokol & chain dengan fees / revenue (DefiLlama). Disimpan ke cache riset."""
    res = get(LLAMA_OVERVIEW, {"excludeTotalDataChart": "true", "excludeTotalDataChartBreakdown": "true",
                               "dataType": kind}) or {}
    keep = ("name", "displayName", "slug", "parentProtocol", "category", "protocolType", "gecko_id",
            "total24h", "total7d", "total30d", "total60dto30d", "total1y", "change_1m", "chains")
    rows = [{k: p.get(k) for k in keep} for p in (res.get("protocols") or []) if isinstance(p, dict)]
    _cache_write(f"llama_{kind}", rows)
    return rows


def _norm(s: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def match_llama(rows: List[Dict[str, Any]], name: str, gecko_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Gabungkan semua entri milik satu koin: chain bernama sama, protokol bernama sama / versinya (Uniswap V2, V3),
    atau ber-parentProtocol sama. Tidak cocok → None (koin tanpa pendapatan protokol, mis. memecoin)."""
    n = _norm(name)
    if not n:
        return None
    hits = []
    for r in rows:
        names = {_norm(r.get("name")), _norm(r.get("displayName")), _norm(r.get("slug"))}
        parent = _norm(str(r.get("parentProtocol") or "").replace("parent#", ""))
        if (gecko_id and r.get("gecko_id") == gecko_id) or n in names or parent == n or \
                any(x.startswith(n) and re.fullmatch(r"v\d+|amm|dex|perps?|lending|chain", x[len(n):] or "chain")
                    for x in names if x):
            hits.append(r)
    if not hits:
        return None
    tot = lambda k: sum(float(h.get(k) or 0) for h in hits)  # noqa: E731
    t30, prev = tot("total30d"), tot("total60dto30d")
    return {"30d": t30, "7d": tot("total7d"), "1y": tot("total1y"), "prev30d": prev,
            "trend": (t30 / prev - 1) * 100 if prev > 0 else None,
            "entries": sorted({str(h.get("displayName") or h.get("name")) for h in hits})[:6],
            "slugs": sorted({str(h["slug"]) for h in hits if h.get("slug")})}


def coin_research(base: str, peers: Sequence[str], refresh: bool = False,
                  get: Getter = _default_get) -> Dict[str, Any]:
    """Valuasi vs sekategori + fees/revenue. refresh=False → hanya dari cache (tanpa jaringan)."""
    key = f"coin_{base}"
    if not refresh:
        data, age = cached(key)
        return {**data, "age_h": age} if data else {}
    errors = []
    try:
        mk = fetch_markets([base, *peers], get)
    except Exception as exc:  # noqa: BLE001
        mk, _ = cached(key)
        mk = (mk or {}).get("markets", {})
        errors.append(f"CoinGecko: {exc}")
    adoption: Dict[str, Any] = {}
    for kind in ("dailyFees", "dailyRevenue"):
        rows, age = cached(f"llama_{kind}")
        if rows is None or (age or 99) > 12:
            try:
                rows = fetch_llama(kind, get)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"DefiLlama {kind}: {exc}")
        if rows:
            m = mk.get(base, {})
            adoption[kind] = match_llama(rows, m.get("name") or base, m.get("id"))
    data = {"base": base, "markets": mk, "adoption": adoption, "errors": errors,
            "fetched": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    _cache_write(key, data)
    return {**data, "age_h": 0.0}


def load_notes() -> Dict[str, str]:
    try:
        return json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def save_note(base: str, text: str) -> None:
    notes = load_notes()
    if text.strip():
        notes[base] = text.strip()
    else:
        notes.pop(base, None)
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        NOTES_FILE.write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.warning("catatan koin gagal disimpan: %s", exc)


# =============================================================================
# FOREX — rapor ekonomi
# =============================================================================

CCY_AREA = {"USD": "USA", "EUR": "EA21", "GBP": "GBR", "JPY": "JPN", "CAD": "CAN", "AUD": "AUS", "CHF": "CHE",
            "NZD": "NZL"}
OECD_CPI = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
            "{areas}.M+Q.N.CPI.PA._T.N.GY?startPeriod={start}&dimensionAtObservation=AllDimensions"
            "&format=csvfilewithlabels")
ECB_HICP = ("https://data-api.ecb.europa.eu/service/data/ICP/M.U2.N.000000.4.ANR?format=csvdata"
            "&startPeriod={start}")


def parse_oecd_csv(txt: str) -> Dict[str, List[Tuple[str, float]]]:
    """{AREA: [(periode, inflasi % yoy), …]} — bulanan dipakai bila ada, kuartalan untuk AUS/NZL."""
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO(txt.lstrip("﻿"))))
    out: Dict[Tuple[str, str], List[Tuple[str, float]]] = {}
    for r in rows:
        area, freq, per, val = r.get("REF_AREA"), r.get("FREQ"), r.get("TIME_PERIOD"), r.get("OBS_VALUE")
        if not area or not per or val in (None, "", "NaN"):
            continue
        try:
            out.setdefault((area, freq or "M"), []).append((per, float(val)))
        except ValueError:
            continue
    best: Dict[str, List[Tuple[str, float]]] = {}
    for (area, freq), ser in out.items():
        if area not in best or freq == "M":
            best[area] = sorted(ser)
    return best


def fetch_cpi(start: str = "2024-01") -> Dict[str, Any]:
    """Inflasi tahunan terbaru per mata uang. OECD (satu panggilan), cadangan ECB HICP untuk EUR."""
    errors: Dict[str, str] = {}
    series: Dict[str, List[Tuple[str, float]]] = {}
    try:
        txt = _get_text(OECD_CPI.format(areas="+".join([*CCY_AREA.values(), "EA20"]), start=start))
        by_area = parse_oecd_csv(txt)
        for ccy, area in CCY_AREA.items():
            if by_area.get(area):
                series[ccy] = by_area[area]
        # Kawasan euro: EA21 sejak Bulgaria bergabung (Jan 2026); EA20 berhenti di Des 2025 → ambil yang terbaru
        if by_area.get("EA20") and (not series.get("EUR") or by_area["EA20"][-1][0] > series["EUR"][-1][0]):
            series["EUR"] = by_area["EA20"]
        if not series:
            errors["OECD"] = "kosong (awal respons: " + re.sub(r"\s+", " ", txt[:80]) + ")"
    except Exception as exc:  # noqa: BLE001
        errors["OECD"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    stale = lambda ser: not ser or ser[-1][0][:7] < (date.today().replace(day=1) - timedelta(days=150)).isoformat()[:7]  # noqa: E731
    if stale(series.get("EUR")):                       # ECB HICP: rilis resmi zona euro, biasanya lebih baru
        try:
            import csv
            import io
            rows = list(csv.DictReader(io.StringIO(_get_text(ECB_HICP.format(start=start)))))
            ser = sorted((r["TIME_PERIOD"], float(r["OBS_VALUE"])) for r in rows if r.get("OBS_VALUE") not in (None, ""))
            if ser and (not series.get("EUR") or ser[-1][0] > series["EUR"][-1][0]):
                series["EUR"] = ser
        except Exception as exc:  # noqa: BLE001
            errors["ECB"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    data = {}
    for ccy, ser in series.items():
        per, val = ser[-1]
        back = ser[-4][1] if len(ser) >= 4 else None
        data[ccy] = {"cpi": val, "period": per, "cpi_3back": back, "stale": stale(ser),
                     "trend": None if back is None else ("naik" if val > back + 0.2 else "turun" if val < back - 0.2 else "datar")}
    out = {"cpi": data, "errors": errors, "fetched": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    if data:
        _cache_write("cpi", out)
    return out


def rate_map(cb_snapshot: Any) -> Dict[str, Dict[str, Any]]:
    """{CCY: rate, last_change, as_of} dari snapshot bank sentral aplikasi."""
    out = {}
    for ri in getattr(cb_snapshot, "rates", []) or []:
        ccy = getattr(ri.bank, "currency", None)
        if ccy and ri.rate is not None:
            out[ccy] = {"rate": float(ri.rate), "last_change": ri.last_change, "as_of": ri.as_of, "bank": ri.bank.name}
    return out


def fx_scorecard(ccys: Sequence[str], cb_snapshot: Any) -> List[Dict[str, Any]]:
    """Baris per mata uang: suku bunga, inflasi, suku bunga riil (bunga − inflasi), arah inflasi & bunga."""
    cpi, age = cached("cpi")
    cpi = (cpi or {}).get("cpi", {})
    rates = rate_map(cb_snapshot)
    rows = []
    for c in ccys:
        r, i = rates.get(c, {}), cpi.get(c, {})
        real = r["rate"] - i["cpi"] if r.get("rate") is not None and i.get("cpi") is not None else None
        lc = r.get("last_change")
        rows.append({"ccy": c, "bank": r.get("bank"), "rate": r.get("rate"), "cpi": i.get("cpi"),
                     "cpi_period": i.get("period"), "cpi_trend": i.get("trend"), "real": real, "cpi_stale": i.get("stale"),
                     "last_change": f"{lc[1]:+.0f} bp ({lc[0]})" if lc else None, "cpi_age_h": age})
    return rows


def pair_reading(base: str, quote: str, rows: List[Dict[str, Any]]) -> Optional[str]:
    by = {r["ccy"]: r for r in rows}
    b, q = by.get(base, {}), by.get(quote, {})
    if b.get("real") is None or q.get("real") is None:
        return None
    d = b["real"] - q["real"]
    lean = (f"{base} lebih menarik untuk disimpan" if d > 0.5 else f"{quote} lebih menarik untuk disimpan" if d < -0.5
            else "tidak ada yang jelas lebih menarik")
    return (f"Selisih suku bunga riil {base} − {quote} = {d:+.1f}".replace(".", ",") + f" poin → {lean}. Konteks saja: strategi carry "
            f"(selisih bunga) sudah diuji 2014–2026 dan tidak menguntungkan.")


# =============================================================================
# PROBE & CLI
# =============================================================================

def probe() -> str:
    lines = [f"research PROBE · {datetime.now().isoformat(timespec='seconds')}"]

    def step(name: str, fn: Callable[[], str]) -> None:
        t = time.time()
        try:
            lines.append(f"[OK]   {name}: {fn()} ({time.time() - t:.1f}s)")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"[GAGAL] {name}: {type(exc).__name__}: {str(exc)[:200]}")

    step("CoinGecko markets", lambda: json.dumps({k: {kk: v.get(kk) for kk in ("name", "mcap", "fdv_mc", "chg_1y")}
                                                  for k, v in fetch_markets(["BTC", "UNI", "AAVE"]).items()}, default=str)[:400])

    def _llama() -> str:
        rows = fetch_llama("dailyFees")
        keys = sorted(set().union(*(r.keys() for r in rows[:5]))) if rows else []
        sample = {n: match_llama(rows, n) for n in ("Uniswap", "Aave", "Ethereum", "Solana", "Tron", "Hyperliquid")}
        return f"{len(rows)} entri, kolom {keys}; contoh " + json.dumps(
            {k: (round(v['30d']) if v else None, (v or {}).get('entries')) for k, v in sample.items()})[:600]
    step("DefiLlama fees", _llama)
    step("DefiLlama revenue", lambda: f"{len(fetch_llama('dailyRevenue'))} entri")

    def _cpi() -> str:
        res = fetch_cpi()
        return json.dumps({k: (v["cpi"], v["period"]) for k, v in res["cpi"].items()}) + f" · error {res['errors']}"
    step("Inflasi (OECD/ECB)", _cpi)
    step("Dividen Yahoo BBCA", lambda: json.dumps(fetch_dividends("BBCA"))[:300])
    txt = "\n".join(lines)
    try:
        PROBE_FILE.parent.mkdir(parents=True, exist_ok=True)
        PROBE_FILE.write_text(txt, encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return txt


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.WARNING)
    cmd = (argv[1] if len(argv) > 1 else "PROBE").upper()
    if cmd == "PROBE":
        print(probe())
        print(f"\nTersimpan: {PROBE_FILE}")
    elif cmd == "COIN" and len(argv) > 2:
        import learn_content as lc
        base = argv[2].upper()
        cat = lc.CRYPTO_CATEGORY_OF.get(base)
        peers = [c for c, k in lc.CRYPTO_CATEGORY_OF.items() if k == cat and c != base][:8]
        print(json.dumps(coin_research(base, peers, refresh=True), indent=1, default=str)[:3000])
    elif cmd == "CPI":
        print(json.dumps(fetch_cpi(), indent=1))
    elif cmd == "DIV" and len(argv) > 2:
        print(json.dumps(fetch_dividends(argv[2].upper()), indent=1))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
