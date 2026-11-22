"""
fin_report.py — laporan keuangan kuartalan emiten IDX dari BEI (tahap 1: PROBE akses data).

BEI menerbitkan laporan keuangan per kuartal (TW1, TW2, TW3) dan tahunan (audit) di halaman Laporan Keuangan &
Tahunan. Selain PDF biasanya ada lampiran Excel "FinancialStatement-<tahun>-<periode>-<KODE>.xlsx" berisi angka
terstruktur (neraca, laba rugi, arus kas). Tujuan akhir: pertumbuhan laba per kuartal, arus kas, dan untuk bank
NIM / NPL / CASA terisi otomatis di Analisa.

    venv\\Scripts\\python.exe fin_report.py PROBE                 # 6 emiten contoh
    venv\\Scripts\\python.exe fin_report.py PROBE BBCA ASII       # kode pilihan
Hasil: .qp_cache/fin_probe/ (respons JSON mentah, daftar lampiran, contoh file .xlsx) + ringkasan probe.txt
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import backtest_engine as bt
import idx_client

PROBE_DIR = bt.CACHE_DIR / "fin_probe"
BASE = idx_client.IDX_BASE
REFERER = f"{BASE}/id/perusahaan-tercatat/laporan-keuangan-dan-tahunan/"
DEFAULT_CODES = ["BBCA", "BBRI", "ASII", "TLKM", "ADRO", "UNVR"]
PERIODS = ["tw1", "tw2", "tw3", "audit"]


def _list_url(code: str, year: int, period: str) -> str:
    return (f"{BASE}/primary/ListedCompany/GetFinancialReport?periode={period}&year={year}&indexFrom=0&pageSize=12"
            f"&reportType=rdf&EmitenType=s&kodeEmiten={code}&SortColumn=KodeEmiten&SortOrder=asc")


def _rows(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, dict):
        for k in ("Results", "Replies", "Data", "data", "Items"):
            if isinstance(data.get(k), list):
                return data[k]
    return data if isinstance(data, list) else []


def _attachments(row: Dict[str, Any]) -> List[Dict[str, str]]:
    out = []
    for a in row.get("Attachments") or row.get("attachments") or []:
        if not isinstance(a, dict):
            continue
        path = a.get("File_Path") or a.get("FilePath") or a.get("FullSavePath") or ""
        name = a.get("File_Name") or a.get("FileName") or Path(str(path)).name
        if path:
            url = path if str(path).startswith("http") else BASE + quote(str(path), safe="/:._-()")
            out.append({"name": str(name), "url": url, "type": str(a.get("File_Type") or Path(str(name)).suffix),
                        "modified": str(a.get("File_Modified") or row.get("File_Modified") or "")[:10]})
    return out


def list_reports(code: str, year: int, period: str) -> Any:
    """Daftar laporan (dengan lampiran) satu emiten-tahun-periode. Raise IdxUnavailable bila BEI gagal."""
    data = idx_client.get_json(_list_url(code, year, period), referer=REFERER)
    return [{"period": period, "year": year, "row_keys": sorted(r.keys()) if isinstance(r, dict) else [],
             "attachments": _attachments(r)} for r in _rows(data) if isinstance(r, dict)], data


def _xlsx_summary(data: bytes) -> str:
    """Nama sheet & beberapa baris pertama tiap sheet (tanpa openpyxl: baca XML di dalam zip)."""
    import io
    import re
    import zipfile
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        return f"<<bukan xlsx: {exc}>>"
    names = z.namelist()
    wb = z.read("xl/workbook.xml").decode("utf-8", "ignore") if "xl/workbook.xml" in names else ""
    sheets = re.findall(r'<sheet [^>]*name="([^"]+)"', wb)
    shared = []
    if "xl/sharedStrings.xml" in names:
        ss = z.read("xl/sharedStrings.xml").decode("utf-8", "ignore")
        shared = [re.sub(r"<[^>]+>", "", s) for s in re.findall(r"<si>(.*?)</si>", ss, re.S)]
    lines = [f"Sheets ({len(sheets)}): " + " | ".join(sheets)]
    for i, sname in enumerate(sheets[:12], start=1):
        path = f"xl/worksheets/sheet{i}.xml"
        if path not in names:
            continue
        xml = z.read(path).decode("utf-8", "ignore")
        lines.append(f"\n=== {sname} ===")
        for row in re.findall(r"<row [^>]*>(.*?)</row>", xml, re.S)[:45]:
            cells = []
            for attrs, inner in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
                v = re.search(r"<v>(.*?)</v>", inner or "", re.S)
                t = re.findall(r"<t[^>]*>(.*?)</t>", inner or "", re.S)
                val = v.group(1) if v else ""
                if 't="s"' in attrs and val.isdigit() and int(val) < len(shared):
                    cells.append(shared[int(val)][:70])
                elif t:
                    cells.append("".join(t)[:70])
                elif val:
                    cells.append(val[:20])
            if cells:
                lines.append(" | ".join(cells))
    return "\n".join(lines)


# =============================================================================
# PARSER — file "FinancialStatement-<tahun>-<periode>-<KODE>.xlsx" (taksonomi XBRL IDX)
# Sheet 1000000 = info umum; kode sheet digit ke-2: 2 = posisi keuangan, 3 = laba rugi, 5 = arus kas.
# Tiap baris: label Indonesia | nilai periode ini | nilai pembanding | label Inggris (dipakai sebagai kunci).
# =============================================================================

def _read_xlsx(data: bytes) -> Dict[str, List[List[Any]]]:
    """{nama sheet: baris[sel]} dari xlsx tanpa openpyxl (zip + XML). Sel angka → float, teks → str."""
    import io
    import re
    import zipfile
    from html import unescape
    z = zipfile.ZipFile(io.BytesIO(data))
    names = set(z.namelist())
    wb = z.read("xl/workbook.xml").decode("utf-8", "ignore")
    rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8", "ignore") if "xl/_rels/workbook.xml.rels" in names else ""
    rid_target = dict(re.findall(r'<Relationship [^>]*Id="([^"]+)"[^>]*Target="([^"]+)"', rels))
    rid_target.update({a: b for b, a in re.findall(r'<Relationship [^>]*Target="([^"]+)"[^>]*Id="([^"]+)"', rels)})
    shared: List[str] = []
    if "xl/sharedStrings.xml" in names:
        ss = z.read("xl/sharedStrings.xml").decode("utf-8", "ignore")
        shared = [unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S)))
                  for si in re.findall(r"<si>(.*?)</si>", ss, re.S)]
    out: Dict[str, List[List[Any]]] = {}
    for i, (attrs) in enumerate(re.findall(r"<sheet ([^>]*)/?>", wb), start=1):
        nm = re.search(r'name="([^"]+)"', attrs)
        rid = re.search(r'r:id="([^"]+)"', attrs)
        target = rid_target.get(rid.group(1)) if rid else None
        path = ("xl/" + target.lstrip("/").replace("xl/", "")) if target else f"xl/worksheets/sheet{i}.xml"
        if not nm or path not in names:
            continue
        xml = z.read(path).decode("utf-8", "ignore")
        rows: List[List[Any]] = []
        for row in re.findall(r"<row[^>]*>(.*?)</row>", xml, re.S):
            cells: List[Any] = []
            for cattrs, inner in re.findall(r"<c ([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
                v = re.search(r"<v>(.*?)</v>", inner or "", re.S)
                t = re.findall(r"<t[^>]*>(.*?)</t>", inner or "", re.S)
                val = v.group(1) if v else None
                if 't="s"' in cattrs and val is not None and val.isdigit() and int(val) < len(shared):
                    cells.append(shared[int(val)])
                elif t:
                    cells.append(unescape("".join(t)))
                elif val is not None and ('t="str"' in cattrs or 't="b"' in cattrs):
                    cells.append(unescape(val))
                elif val is not None:
                    try:
                        cells.append(float(val))
                    except ValueError:
                        cells.append(unescape(val))
            if cells:
                rows.append(cells)
        out[unescape(nm.group(1))] = rows
    return out


_UNIT = (("miliar", 1e9), ("billion", 1e9), ("juta", 1e6), ("million", 1e6), ("ribu", 1e3), ("thousand", 1e3),
         ("penuh", 1.0), ("full", 1.0))


def parse_statement(data: bytes) -> Dict[str, Any]:
    """xlsx → {info, unit, bs, is, cf}; bs/is/cf = {label Inggris: (nilai kini, nilai pembanding)} dalam satuan file."""
    sheets = _read_xlsx(data)
    info: Dict[str, Any] = {}
    for r in sheets.get("1000000", []):
        if len(r) >= 3 and isinstance(r[-1], str):
            info[r[-1].strip()] = r[1]
    unit = 1.0
    rnd = str(next((v for k, v in info.items() if k.lower().startswith("level of rounding")), "")).lower()
    for key, mult in _UNIT:
        if key in rnd:
            unit = mult
            break
    blocks: Dict[str, Dict[str, Tuple[Optional[float], Optional[float]]]] = {"bs": {}, "is": {}, "cf": {}}
    kind = {"2": "bs", "3": "is", "5": "cf"}
    for name, rows in sheets.items():
        if len(name) != 7 or not name.isdigit() or name[1] not in kind:
            continue
        dst = blocks[kind[name[1]]]
        for r in rows:
            label = r[-1] if r and isinstance(r[-1], str) else None
            nums = [v for v in r[1:-1] if isinstance(v, float)]
            if not label or not nums:
                continue
            cur = nums[0]
            prev = nums[1] if len(nums) > 1 else None
            if label not in dst or (not dst[label][0] and cur):
                dst[label.strip()] = (cur, prev)
    g = lambda k: next((v for kk, v in info.items() if kk.lower().startswith(k)), None)  # noqa: E731
    meta = {"name": g("entity name"), "code": g("entity code"), "sector": g("sector"), "subsector": g("subsector"),
            "start": str(g("current period start date") or "")[:10], "end": str(g("current period end date") or "")[:10],
            "currency": str(g("description of presentation currency") or ""), "rounding": rnd, "unit": unit,
            "audited": str(g("type of report on financial statements") or "")}
    return {"info": meta, **blocks}


def _val(block: Dict[str, Tuple], *labels: str, prefix: bool = False, col: int = 0) -> Optional[float]:
    for lab in labels:
        for k, v in block.items():
            if (k.lower().startswith(lab.lower()) if prefix else k.lower() == lab.lower()) and v[col] is not None:
                return float(v[col])
    return None


def _sum(block: Dict[str, Tuple], pred, col: int = 0) -> Optional[float]:
    vals = [float(v[col]) for k, v in block.items() if pred(k.lower()) and v[col] is not None]
    return sum(vals) if vals else None


def key_figures(st: Dict[str, Any], col: int = 0) -> Dict[str, Any]:
    """Angka kunci (dalam satuan mata uang penuh). col 0 = periode ini, 1 = pembanding (neraca: akhir tahun lalu;
    laba rugi & arus kas: periode yang sama tahun lalu)."""
    u = st["info"]["unit"]
    bs, is_, cf = st["bs"], st["is"], st["cf"]
    m = lambda x: None if x is None else x * u  # noqa: E731
    bank = _val(bs, "Loans third parties") is not None and _val(is_, "Interest income") is not None
    out: Dict[str, Any] = {"bank": bank}
    out["revenue"] = m(_val(is_, "Sales and revenue", "Revenue", "Revenues", "Total revenue", "Net revenue", col=col)
                       if not bank else _val(is_, "Interest income", col=col))
    out["gross_profit"] = m(_val(is_, "Total gross profit", col=col))
    out["pretax"] = m(_val(is_, "Total profit (loss) before tax", col=col))
    out["net_income"] = m(_val(is_, "Profit (loss) attributable to parent entity", "Total profit (loss)", col=col))
    eps = _val(is_, "Basic earnings (loss) per share from continuing operations", prefix=True, col=col)
    out["eps"] = eps * u if eps is not None and 0 < abs(eps) < 1 and u > 1 else eps   # sebagian emiten ikut satuan file
    out["total_assets"] = m(_val(bs, "Total assets", col=col))
    out["total_liab"] = m(_val(bs, "Total liabilities", col=col))
    out["equity"] = m(_val(bs, "Total equity attributable to equity owners of parent entity", "Total equity",
                           prefix=True, col=col))
    out["cash"] = m(_val(bs, "Cash and cash equivalents", col=col))
    out["cfo"] = m(_val(cf, "Total net cash flows received from (used in) operating activities", prefix=True, col=col))
    capex = _sum(cf, lambda k: ("acquisition of property" in k or "acquisition of fixed assets" in k)
                 and k.startswith(("payment", "acquisition")), col=col)
    if capex is None:
        net = _val(cf, "Proceeds from disposal (acquisition) of property", prefix=True, col=col)
        capex = -net if net is not None and net < 0 else None
    out["capex"] = m(abs(capex)) if capex is not None else None
    if not bank:
        debt = _sum(bs, lambda k: any(w in k for w in ("bank loans", "bonds payable", "other borrowings", "notes payable",
                                                        "medium term notes", "loans received", "borrowings"))
                    and not k.startswith(("proceeds", "payments", "total")), col=col)
        out["debt"] = m(debt)
    else:
        loans = _sum(bs, lambda k: k.startswith("loans third parties") or k.startswith("loans related parties"), col=col)
        giro = _sum(bs, lambda k: k in ("current accounts third parties", "current accounts related parties"), col=col)
        sav = _sum(bs, lambda k: k in ("savings third parties", "savings related parties"), col=col)
        dep = _sum(bs, lambda k: k in ("time deposits third parties", "time deposits related parties"), col=col)
        ii, ie = _val(is_, "Interest income", col=col), _val(is_, "Interest expenses", col=col)
        imp = None
        for k, v in is_.items():
            kl = k.lower()
            if v[col] is not None and "non-financial" not in kl and (
                    ("impairment loss" in kl and "financial assets" in kl)
                    or kl.startswith("allowances for impairment losses on") or kl.startswith("impairment losses on")):
                imp = -float(v[col]) if kl.startswith("recovery") else float(v[col])
                break
        out.update({"loans": m(loans), "allowance": m(_val(bs, "Allowance for impairment losses for loans", col=col)),
                    "giro": m(giro), "savings": m(sav), "time_dep": m(dep),
                    "nii": m(ii - ie) if ii is not None and ie is not None else None,
                    "impairment": m(imp)})
    return out


def period_months(st: Dict[str, Any]) -> int:
    try:
        s, e = date.fromisoformat(st["info"]["start"]), date.fromisoformat(st["info"]["end"])
        return max(1, round((e - s).days / 30.4))
    except Exception:  # noqa: BLE001
        return 12


def bank_ratios(cur: Dict[str, Any], prev_bs: Dict[str, Any], months: int) -> Dict[str, Optional[float]]:
    """CASA, LDR, NIM (perkiraan: NII disetahunkan ÷ rata-rata total aset), CKPN/kredit, cost of credit."""
    ann = 12.0 / months
    dpk = sum(x for x in (cur.get("giro"), cur.get("savings"), cur.get("time_dep")) if x) or None
    avg = lambda a, b: (a + b) / 2 if a and b else (a or b)  # noqa: E731
    ta, loans = avg(cur.get("total_assets"), prev_bs.get("total_assets")), avg(cur.get("loans"), prev_bs.get("loans"))
    r = {"casa": ((cur.get("giro") or 0) + (cur.get("savings") or 0)) / dpk * 100 if dpk else None,
         "ldr": cur["loans"] / dpk * 100 if dpk and cur.get("loans") else None,
         "nim_est": cur["nii"] * ann / ta * 100 if cur.get("nii") and ta else None,
         "allow_ratio": cur["allowance"] / cur["loans"] * 100 if cur.get("allowance") and cur.get("loans") else None,
         "coc": cur["impairment"] * ann / loans * 100 if cur.get("impairment") is not None and loans else None}
    return r


# =============================================================================
# PENGAMBILAN + CACHE + RANGKUMAN KUARTALAN
# =============================================================================
FIN_DIR = bt.CACHE_DIR / "fin"
PERIOD_ORDER = ("audit", "tw3", "tw2", "tw1")          # terbaru dulu dalam satu tahun
PERIOD_LABEL = {"tw1": "Kuartal I", "tw2": "Kuartal II", "tw3": "Kuartal III", "audit": "Tahunan (audit)"}
LISTING_TTL = 3 * 86400                                # daftar laporan yang belum terbit dicek ulang tiap 3 hari


def _cache_path(code: str) -> Path:
    return FIN_DIR / f"{code}.json"


def _read_cache(code: str) -> Dict[str, Any]:
    try:
        return json.loads(_cache_path(code).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"listing": {}, "statements": {}}


def _write_cache(code: str, data: Dict[str, Any]) -> None:
    try:
        FIN_DIR.mkdir(parents=True, exist_ok=True)
        tmp = _cache_path(code).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(_cache_path(code))
    except Exception:  # noqa: BLE001
        pass


def cached_statements(code: str) -> List[Dict[str, Any]]:
    """Laporan yang sudah tersimpan (tanpa akses jaringan), terbaru dulu."""
    st = list(_read_cache(code.upper().replace(".JK", "")).get("statements", {}).values())
    return sorted(st, key=lambda x: (x["year"], x["months"]), reverse=True)


def load_statements(code: str, n: int = 9, max_listing_calls: int = 12,
                    progress: Optional[Any] = None, years: int = 3) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """n laporan terbaru (YTD) satu emiten dari BEI, dengan cache per file. Tidak raise.
    Return (laporan terbaru dulu, info {calls, downloads, errors})."""
    code = code.upper().replace(".JK", "")
    cache = _read_cache(code)
    info = {"calls": 0, "downloads": 0, "errors": []}
    today = date.today()
    seq = [(y, p) for y in range(today.year, today.year - years, -1) for p in PERIOD_ORDER]
    found = 0
    for k, (year, period) in enumerate(seq):
        if found >= n:
            break
        key = f"{year}-{period}"
        if key in cache["statements"]:
            found += 1
            continue
        lst = cache["listing"].get(key)
        fresh = lst is not None and (lst.get("url") or time.time() - lst.get("at", 0) < LISTING_TTL)
        if not fresh:
            if info["calls"] >= max_listing_calls:
                break
            try:
                reps, _raw = list_reports(code, year, period)
                info["calls"] += 1
                att = next((a for r in reps for a in r["attachments"] if a["type"].lower().endswith("xlsx")), None)
                lst = {"at": time.time(), "url": att["url"] if att else None,
                       "published": att.get("modified") if att else None}
                cache["listing"][key] = lst
            except Exception as exc:  # noqa: BLE001
                info["errors"].append(f"{key}: {exc}")
                break
        if not lst.get("url"):
            continue
        if progress:
            progress(found + 1, n, f"{PERIOD_LABEL[period]} {year}")
        try:
            data = idx_client.get_bytes(lst["url"], referer=REFERER, timeout=90)
            info["downloads"] += 1
            st = parse_statement(data)
            months = period_months(st)
            cache["statements"][key] = {"year": year, "period": period, "months": months, "end": st["info"]["end"],
                                        "info": st["info"], "cur": key_figures(st, 0), "prev": key_figures(st, 1),
                                        "url": lst["url"], "published": lst.get("published")}
            found += 1
        except Exception as exc:  # noqa: BLE001
            info["errors"].append(f"{key}: {type(exc).__name__}: {str(exc)[:100]}")
    _write_cache(code, cache)
    return cached_statements(code)[:n], info     # 9 laporan ≈ 2 tahun → YoY tiap kuartal terakhir


FLOW_KEYS = ("revenue", "gross_profit", "pretax", "net_income", "cfo", "nii", "impairment")


def quarterly(stmts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ubah laporan kumulatif (YTD) menjadi angka per kuartal. Kuartal tanpa laporan sebelumnya dilewati."""
    by = {(s["year"], s["months"]): s for s in stmts}
    rows = []
    for s in stmts:
        q = {3: 1, 6: 2, 9: 3, 12: 4}.get(s["months"])
        if not q:
            continue
        prev = by.get((s["year"], s["months"] - 3)) if q > 1 else None
        if q > 1 and prev is None:
            continue
        row = {"label": f"K{q} {s['year']}", "year": s["year"], "q": q, "end": s["end"]}
        for k in FLOW_KEYS:
            a = s["cur"].get(k)
            b = prev["cur"].get(k) if prev else 0.0
            row[k] = (a - b) if a is not None and b is not None else None
        rows.append(row)
    idx = {(r["year"], r["q"]): r for r in rows}
    for r in rows:
        ly = idx.get((r["year"] - 1, r["q"]))
        for k in ("revenue", "net_income"):
            a, b = r.get(k), (ly or {}).get(k)
            r[f"{k}_yoy"] = (a / b - 1) * 100 if a is not None and b and b > 0 else None
    return rows


def summary(stmts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Angka kunci laporan terbaru: pertumbuhan YTD vs tahun lalu, margin, ROE disetahunkan, kualitas laba, utang,
    rasio bank."""
    if not stmts:
        return {}
    s = stmts[0]
    c, p, m = s["cur"], s["prev"], s["months"]
    ann = 12.0 / m
    g = lambda a, b: (a / b - 1) * 100 if a is not None and b and b > 0 else None  # noqa: E731
    prev_bs = next((x["cur"] for x in stmts if x["months"] == 12 and x["year"] == s["year"] - 1), None) or {}
    avg_eq = (c["equity"] + prev_bs["equity"]) / 2 if c.get("equity") and prev_bs.get("equity") else c.get("equity")
    out = {"period": f"{PERIOD_LABEL.get(s['period'], s['period'])} {s['year']}", "end": s["end"], "months": m,
           "currency": s["info"].get("currency", ""), "sector": s["info"].get("sector"),
           "subsector": s["info"].get("subsector"), "bank": c.get("bank"),
           "rev_yoy": g(c.get("revenue"), p.get("revenue")), "ni_yoy": g(c.get("net_income"), p.get("net_income")),
           "revenue": c.get("revenue"), "net_income": c.get("net_income"), "eps": c.get("eps"),
           "npm": c["net_income"] / c["revenue"] * 100 if c.get("net_income") is not None and c.get("revenue") else None,
           "gpm": c["gross_profit"] / c["revenue"] * 100 if c.get("gross_profit") and c.get("revenue") else None,
           "roe_ann": c["net_income"] * ann / avg_eq * 100 if c.get("net_income") is not None and avg_eq else None,
           "cfo_ni": c["cfo"] / c["net_income"] if c.get("cfo") is not None and c.get("net_income") else None,
           "fcf": (c["cfo"] - (c.get("capex") or 0)) if c.get("cfo") is not None else None,
           "der": c["debt"] / c["equity"] if c.get("debt") is not None and c.get("equity") else None,
           "net_debt": (c["debt"] - (c.get("cash") or 0)) if c.get("debt") is not None else None}
    if c.get("bank"):
        out.update(bank_ratios(c, prev_bs or p, m))
    return out


def ttm(stmts: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Laba & EPS 12 bulan terakhir (tahunan terakhir + YTD kini − YTD tahun lalu), nilai buku per saham."""
    if not stmts:
        return {}
    s = stmts[0]
    c, p = s["cur"], s["prev"]
    out: Dict[str, Optional[float]] = {"ni_ttm": None, "eps_ttm": None, "bvps": None}
    if s["months"] == 12:
        out["ni_ttm"], out["eps_ttm"] = c.get("net_income"), c.get("eps")
    else:
        fy = next((x for x in stmts if x["months"] == 12 and x["year"] == s["year"] - 1), None)
        if fy:
            f = fy["cur"]
            if None not in (f.get("net_income"), c.get("net_income"), p.get("net_income")):
                out["ni_ttm"] = f["net_income"] + c["net_income"] - p["net_income"]
            if None not in (f.get("eps"), c.get("eps"), p.get("eps")):
                out["eps_ttm"] = f["eps"] + c["eps"] - p["eps"]
    out["basis"] = "12 bulan terakhir"
    if out["eps_ttm"] is None and c.get("eps") is not None and s["months"]:
        out["eps_ttm"] = c["eps"] * 12.0 / s["months"]          # tahunan belum tersimpan → YTD disetahunkan
        out["basis"] = "YTD disetahunkan"
    if c.get("equity") and c.get("eps") and c.get("net_income") and c["eps"] > 0:
        shares = c["net_income"] / c["eps"]
        out["bvps"] = c["equity"] / shares if shares > 0 else None
    return out


def peer_rows(codes: List[str]) -> List[Dict[str, Any]]:
    """Ringkasan dari cache (tanpa jaringan) untuk daftar emiten — dipakai tabel pembanding sesektor."""
    rows = []
    for code in codes:
        sts = cached_statements(code)
        if not sts:
            continue
        sm_ = summary(sts)
        rows.append({"code": code, **sm_})
    return rows


def probe(codes: List[str], years: Optional[List[int]] = None, max_files: int = 2) -> None:
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    years = years or [date.today().year, date.today().year - 1]
    lines: List[str] = [f"Probe {time.strftime('%Y-%m-%d %H:%M')} · tahun {years}"]
    raw_saved = False
    for code in [c.upper().replace(".JK", "") for c in codes]:
        got = 0
        for year in years:
            for period in PERIODS:
                try:
                    reps, raw = list_reports(code, year, period)
                except Exception as exc:  # noqa: BLE001
                    lines.append(f"{code} {year} {period}: GAGAL — {exc}")
                    continue
                if not raw_saved:
                    (PROBE_DIR / "raw_example.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1)[:200000],
                                                                encoding="utf-8")
                    raw_saved = True
                n_att = sum(len(r["attachments"]) for r in reps)
                lines.append(f"{code} {year} {period}: {len(reps)} laporan, {n_att} lampiran")
                for r in reps:
                    for a in r["attachments"]:
                        lines.append(f"    {a['type']:6s} {a['name'][:90]}")
                        if a["type"].lower().endswith("xlsx") and got < max_files:
                            try:
                                data = idx_client.get_bytes(a["url"], referer=REFERER, timeout=90)
                            except Exception as exc:  # noqa: BLE001
                                lines.append(f"      unduh GAGAL: {exc}")
                                continue
                            fn = PROBE_DIR / f"{code}_{year}_{period}.xlsx"
                            fn.write_bytes(data)
                            fn.with_suffix(".txt").write_text(_xlsx_summary(data), encoding="utf-8")
                            lines.append(f"      → tersimpan {fn.name} ({len(data) // 1024} KB)")
                            got += 1
    (PROBE_DIR / "probe.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nTersimpan di {PROBE_DIR}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0].upper() == "PROBE":
        probe(args[1:] or DEFAULT_CODES)
    elif args and args[0].upper() == "SHOW":
        for c in args[1:] or ["BBCA"]:
            sts, inf = load_statements(c, progress=lambda i, n, t: print(f"  {c}: {t} ({i}/{n})"))
            print(f"{c}: {len(sts)} laporan · {inf}")
            for k, v in summary(sts).items():
                print(f"   {k}: {v}")
            for q in quarterly(sts):
                print(f"   {q['label']}: pendapatan {q.get('revenue')} · laba {q.get('net_income')} · "
                      f"YoY laba {q.get('net_income_yoy')}")
    else:
        print(__doc__)
