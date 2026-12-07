"""
insider_feed.py — transaksi insider / pemegang ≥5% saham IDX dari lampiran PDF Keterbukaan Informasi BEI.

Tahap 1 (sekarang): PROBE — unduh contoh lampiran asli untuk menyusun parser yang benar.
    python insider_feed.py PROBE                 # 12 saham besar, 180 hari
    python insider_feed.py PROBE BBRI ADRO GOTO  # kode pilihan
Hasil: .qp_cache/insider_probe/ (PDF, teks hasil ekstraksi, probe.json, ringkasan probe.txt)

Tahap 2: parser formulir KSEI AKSes (POJK 4/2024): nama, jabatan, pengendali, saham sebelum/sesudah, tiap transaksi
(beli/jual/lainnya, repo, jumlah, harga, tanggal, tujuan) → `auto_notes(events)` mengisi langkah Insider otomatis.
    python insider_feed.py TEST                  # uji parser pada hasil PROBE
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import backtest_engine as bt
import catalyst_engine as ce
import idx_client

PROBE_DIR = bt.CACHE_DIR / "insider_probe"
DEFAULT_CODES = ["BBCA", "BBRI", "BMRI", "ASII", "TLKM", "ADRO", "ANTM", "GOTO", "AMMN", "BREN", "MDKA", "PANI"]
_INSIDER = [re.compile(p, re.IGNORECASE) for p in ce.TYPE_BY_KEY["INSIDER"].patterns]
REFERER = f"{ce.IDX_BASE}/id/perusahaan-tercatat/keterbukaan-informasi/"


def _rows(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, dict):
        for k in ("Replies", "Results", "Items", "data", "Data"):
            if isinstance(data.get(k), list):
                return data[k]
    return data if isinstance(data, list) else []


def _attachments(item: Dict[str, Any]) -> List[Dict[str, str]]:
    out = []
    for a in item.get("attachments") or item.get("Attachments") or []:
        if not isinstance(a, dict):
            continue
        url = ce._ci_get(a, "FullSavePath", "Url", "Link")
        if not url:
            continue
        url = ce.IDX_BASE + url if str(url).startswith("/") else str(url)
        out.append({"url": url, "name": str(ce._ci_get(a, "OriginalFilename", "PDFFilename", "FileName") or "")})
    return out


def insider_announcements(code: str, days: int = 180) -> List[Dict[str, Any]]:
    """Pengumuman bertipe insider (judul cocok) beserta SEMUA lampiran. Raise IdxUnavailable bila BEI gagal."""
    end = date.today()
    start = end - timedelta(days=days)
    url = (f"{ce.IDX_BASE}/primary/ListedCompany/GetAnnouncement?kodeEmiten={code}&emitenType=*&indexFrom=0"
           f"&pageSize={ce.PAGE_SIZE}&dateFrom={start:%Y%m%d}&dateTo={end:%Y%m%d}&lang=id&keyword=")
    out = []
    for it in _rows(idx_client.get_json(url, referer=REFERER)):
        if not isinstance(it, dict):
            continue
        ann = it.get("pengumuman") if isinstance(it.get("pengumuman"), dict) else it
        title = " ".join(str(ce._ci_get(ann, "JudulPengumuman", "Judul", "Title") or "").split())
        perihal = " ".join(str(ce._ci_get(ann, "PerihalPengumuman", "Perihal") or "").split())
        text = f"{title} {perihal}"
        if not any(p.search(text) for p in _INSIDER):
            continue
        out.append({"date": str(ce._ci_get(ann, "TglPengumuman", "Tanggal", "PublishDate") or ""),
                    "title": title, "perihal": perihal, "no": ce._ci_get(ann, "NoPengumuman", "Id"),
                    "attachments": _attachments(it), "raw_keys": sorted(it.keys())})
    return out


def _pdf_text(data: bytes) -> str:
    try:
        import io
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(io.BytesIO(data)).pages)
    except Exception as exc:  # noqa: BLE001
        return f"<<gagal membaca PDF: {type(exc).__name__}: {exc}>>"


def probe(codes: List[str], per_code: int = 3) -> Dict[str, Any]:
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"run": time.strftime("%Y-%m-%d %H:%M"), "codes": {}}
    lines: List[str] = []
    for code in codes:
        code = code.upper().replace(".JK", "")
        try:
            anns = insider_announcements(code)
        except Exception as exc:  # noqa: BLE001
            report["codes"][code] = {"error": str(exc)}
            lines.append(f"{code}: GAGAL daftar pengumuman — {exc}")
            continue
        lines.append(f"{code}: {len(anns)} pengumuman insider (180 hari)")
        saved = []
        for k, a in enumerate(anns[:per_code]):
            lines.append(f"  [{k}] {a['date'][:10]} · {a['title'][:110]}")
            for j, att in enumerate(a["attachments"][:4]):
                base = PROBE_DIR / f"{code}_{k}_{j}"
                try:
                    data = idx_client.get_bytes(att["url"], referer=REFERER)
                except Exception as exc:  # noqa: BLE001
                    lines.append(f"      lampiran {j} GAGAL: {exc}")
                    continue
                is_pdf = data[:4] == b"%PDF"
                (base.with_suffix(".pdf" if is_pdf else ".bin")).write_bytes(data)
                txt = _pdf_text(data) if is_pdf else ""
                base.with_suffix(".txt").write_text(txt, encoding="utf-8")
                lines.append(f"      lampiran {j}: {att['name'][:60]} · {len(data) // 1024} KB · "
                             f"{'PDF' if is_pdf else 'bukan PDF'} · teks {len(txt.strip())} huruf")
                saved.append({"file": base.name, "pdf": is_pdf, "chars": len(txt.strip()), **att})
            a["saved"] = saved
        report["codes"][code] = {"n": len(anns), "items": anns[:per_code]}
    (PROBE_DIR / "probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (PROBE_DIR / "probe.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nTersimpan di {PROBE_DIR}")
    return report


# =============================================================================
# PARSER formulir KSEI AKSes "Laporan Kepemilikan atau Setiap Perubahan Kepemilikan Saham" (POJK 4/2024)
# =============================================================================

PARSED_FILE = bt.CACHE_DIR / "insider" / "parsed.json"
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "may": 5, "jun": 6, "jul": 7, "agu": 8, "agt": 8,
          "aug": 8, "sep": 9, "okt": 10, "oct": 10, "nov": 11, "des": 12, "dec": 12}
_ROW = re.compile(
    r"^(?P<type>[A-Za-z]+)\s+(?P<repo>Ya|Tidak)\s+(?P<status>Tidak Langsung|Langsung)\s+(?P<rest>.*?)"
    r"(?P<qty>\d[\d.]*,\d+)\s+(?P<cls>[A-Za-z][A-Za-z ]*?)\s+(?P<price>\d[\d.]*,\d+)\s+"
    r"(?P<date>\d{1,2}-[A-Za-z]{3}-\d{4})(?:\s+(?P<purpose>.*))?$")
_DATE_SPACES = re.compile(r"(\d{1,2})\s*-\s*([A-Za-z]{3})\s*-\s*(\d{4})")
PARSER_V = 2                                   # naikkan bila parser berubah → hasil "gagal" lama dibaca ulang
# Bukan transaksi pasar: restrukturisasi grup, pengalihan internal, hibah/waris, repo
NON_MARKET = re.compile(r"penyederhanaan|restruktur|reorganisasi|internal|pengalihan|hibah|waris|inbreng|"
                        r"konversi|pemecahan|stock split|esop|msop|program kepemilikan|kompensasi|remunerasi|"
                        r"repo|gadai|jaminan", re.IGNORECASE)
INSTITUTION = re.compile(r"\b(PLC|LTD|LIMITED|INC|LLC|L\.?P\.?|FUND|BANK|SECURITIES|SEKURITAS|NOMINEE|"
                         r"CUSTODIAN|ASSET MANAGEMENT|INVESTMENTS?|HOLDINGS?|CAPITAL|TRUST|PTE|CORP|"
                         r"CORPORATION|GOVERNMENT|DANANTARA|BPJS|TASPEN|ASABRI)\b", re.IGNORECASE)


def _num_id(s: Any) -> float:
    """'5.600.000,00' → 5600000.0 (format angka Indonesia)."""
    try:
        return float(str(s).strip().replace(".", "").replace(",", "."))
    except (TypeError, ValueError):
        return float("nan")


def _date_id(s: str) -> Optional[str]:
    m = re.match(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", s or "")
    if not m or m.group(2).lower() not in MONTHS:
        return None
    try:
        return date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1))).isoformat()
    except ValueError:
        return None


def _field(text: str, label: str) -> str:
    m = re.search(rf"^{label}\s*:\s*(.*)$", text, re.MULTILINE)
    return m.group(1).strip() if m else ""


def _role(board: bool, position: str, controller: bool, vr: float, name: str) -> str:
    pos = position.lower()
    if board:
        if "komisaris" in pos:
            return "Komisaris Utama" if "utama" in pos else "Komisaris"
        if "direk" in pos:
            return "Direktur Utama" if "utama" in pos else "Direktur"
        return "Lainnya"
    if controller:
        return "Pengendali"
    if vr >= 5:
        return "Institusi ≥5%" if INSTITUTION.search(name or "") else "Pemegang ≥5%"
    return "Lainnya"


def parse_report(text: str) -> Optional[Dict[str, Any]]:
    """Teks PDF formulir → {name, role, before, after, vr_before, vr_after, controller, trades[…]}. None bila
    bukan formulir ini (mis. hasil scan / format lain)."""
    if not text or "Jumlah Saham Sebelum Transaksi" not in text:
        return None
    t = text.split("REPORT OF OWNERSHIP")[0]                    # bagian Indonesia saja (bagian Inggris duplikat)
    name = _field(t, r"Nama \(sesuai SID\)")
    board = _field(t, r"Anggota Direksi/Dewan Komisaris").lower().startswith("ya")
    position = _field(t, "Jabatan")
    controller = _field(t, "Keterangan Pengendali").lower().startswith("ya")
    before = _num_id(_field(t, "Jumlah Saham Sebelum Transaksi").replace("Unit", ""))
    after = _num_id(_field(t, "Jumlah Saham Setelah Transaksi").replace("Unit", ""))
    vr_b = _num_id(_field(t, "Hak Suara Sebelum Transaksi").replace("%", ""))
    vr_a = _num_id(_field(t, "Hak Suara Setelah Transaksi").replace("%", ""))
    trades = []
    for line in t.splitlines():
        # pypdf kadang menyisipkan spasi di tanggal: "25- Mar- 2026" → "25-Mar-2026"
        m = _ROW.match(_DATE_SPACES.sub(r"\1-\2-\3", " ".join(line.split())))
        if not m:
            continue
        kind = m.group("type").lower()
        purpose = (m.group("purpose") or "").strip()
        side = {"pembelian": "beli", "penjualan": "jual"}.get(kind, "lainnya")
        if m.group("repo") == "Ya" or NON_MARKET.search(purpose):
            side = "lainnya"
        trades.append({"type": m.group("type"), "side": side, "repo": m.group("repo") == "Ya",
                       "direct": m.group("status") == "Langsung", "qty": _num_id(m.group("qty")),
                       "cls": m.group("cls").strip(), "price": _num_id(m.group("price")),
                       "date": _date_id(m.group("date")), "purpose": purpose[:80]})
    if not name or not trades:
        return None
    vr = max(v for v in (vr_b, vr_a, 0.0) if v == v)
    return {"name": name, "board": board, "position": position, "controller": controller,
            "role": _role(board, position, controller, vr, name), "before": before, "after": after,
            "vr_before": vr_b, "vr_after": vr_a, "trades": trades}


def report_notes(rep: Dict[str, Any], url: str = "", announced: str = "") -> List[Dict[str, Any]]:
    """Satu laporan → catatan per arah (skema sama dengan catatan manual stock_report)."""
    out = []
    for side in ("beli", "jual", "lainnya"):
        tr = [x for x in rep["trades"] if x["side"] == side and x["qty"] == x["qty"]]
        if not tr:
            continue
        qty = sum(x["qty"] for x in tr)
        val = sum(x["qty"] * x["price"] for x in tr if x["price"] == x["price"])
        before = rep.get("before") or 0
        pct = (qty / before * 100) if before and before == before and before > 0 else (100.0 if side == "beli" else None)
        out.append({"date": max((x["date"] for x in tr if x["date"]), default=announced[:10] or None),
                    "who": rep["name"], "role": rep["role"], "side": side, "shares": qty,
                    "price": (val / qty) if qty else 0.0, "pct_of_holding": round(pct, 1) if pct is not None else None,
                    "source": "BEI otomatis", "url": url, "purpose": tr[0]["purpose"],
                    "vr_after": rep.get("vr_after")})
    return out


def _read_parsed() -> Dict[str, Any]:
    try:
        return json.loads(PARSED_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_parsed(d: Dict[str, Any]) -> None:
    try:
        PARSED_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = PARSED_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        tmp.replace(PARSED_FILE)
    except Exception:  # noqa: BLE001
        pass


def read_url(url: str) -> Optional[Dict[str, Any]]:
    """Unduh & baca satu PDF laporan kepemilikan. None = gagal unduh / respons bukan PDF (JANGAN disimpan sebagai
    gagal permanen — biasanya pembatasan sementara BEI). {"ok": False, "pdf": True} = PDF tapi bukan formulir KSEI."""
    try:
        data = idx_client.get_bytes(url, referer=REFERER)
    except Exception:  # noqa: BLE001
        return None
    if not data or data[:4] != b"%PDF":
        return None
    try:
        rep = parse_report(_pdf_text(data))
    except Exception:  # noqa: BLE001
        rep = None
    return {"ok": rep is not None, "pdf": True, "v": PARSER_V, "rep": rep, "at": date.today().isoformat()}


def auto_notes(events: List[Any], max_new: int = 15) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Catatan insider otomatis dari event INSIDER catalyst_engine (punya url lampiran). Hasil baca disimpan per url
    (.qp_cache/insider/parsed.json) → tiap PDF hanya diunduh sekali. Tidak raise."""
    cache = _read_parsed()
    notes: List[Dict[str, Any]] = []
    info = {"events": 0, "read": 0, "failed": 0, "pending": 0}
    new = 0
    for e in events:
        url = getattr(e, "url", None)
        info["events"] += 1
        if not url:
            info["failed"] += 1
            continue
        hit = cache.get(url)
        if hit is not None and not hit.get("ok") and hit.get("v") != PARSER_V:
            hit = None                            # gagal dengan parser lama → baca ulang
        if hit is None:
            if new >= max_new:
                info["pending"] += 1
                continue
            new += 1
            hit = read_url(url)
            if hit is None:                       # unduhan gagal / bukan PDF (mis. dibatasi BEI) → coba lagi lain kali
                info["failed"] += 1
                continue
            cache[url] = hit
        if hit.get("ok"):
            info["read"] += 1
            notes.extend(report_notes(hit["rep"], url, str(getattr(e, "when", ""))))
        else:
            info["failed"] += 1
    if new:
        _write_parsed(cache)
    notes.sort(key=lambda n: n.get("date") or "", reverse=True)
    return notes, info


def _selftest() -> None:
    """Uji parser pada hasil PROBE (.qp_cache/insider_probe/*.txt)."""
    for f in sorted(PROBE_DIR.glob("*.txt")):
        rep = parse_report(f.read_text(encoding="utf-8"))
        if not rep:
            print(f"{f.name}: TIDAK TERBACA")
            continue
        q = sum(x["qty"] for x in rep["trades"] if x["side"] in ("beli", "lainnya")) - \
            sum(x["qty"] for x in rep["trades"] if x["side"] == "jual")
        ok = abs((rep["after"] - rep["before"]) - q) <= max(1.0, 0.001 * abs(rep["after"] or 1))
        for n in report_notes(rep):
            print(f"{f.name}: {n['who'][:28]:28s} {n['role']:15s} {n['side']:7s} {n['shares']:>16,.0f} @ "
                  f"{n['price']:>9,.0f} · {n['date']} · +{n['pct_of_holding']}% · cek jumlah {'OK' if ok else 'BEDA'}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if args and args[0].upper() == "PROBE":
        probe(args[1:] or DEFAULT_CODES)
    elif args and args[0].upper() == "TEST":
        _selftest()
    elif args and args[0].upper() == "DEBUG":
        # Simpan teks beberapa PDF KSEI yang gagal dibaca → .qp_cache/insider_debug/ (untuk memperbaiki parser)
        out = PARSED_FILE.parent.parent / "insider_debug"
        out.mkdir(parents=True, exist_ok=True)
        bad = [u for u, v in _read_parsed().items() if "From_KSEI" in u and not v.get("ok")][: int(args[1]) if len(args) > 1 else 6]
        for i, u in enumerate(bad, start=1):
            try:
                data = idx_client.get_bytes(u, referer=REFERER)
                txt = _pdf_text(data) if data[:4] == b"%PDF" else f"<<bukan PDF: {data[:200]!r}>>"
            except Exception as exc:  # noqa: BLE001
                txt = f"<<gagal unduh: {exc}>>"
            (out / f"bad_{i}.txt").write_text(u + "\n\n" + txt, encoding="utf-8")
            print(f"{i}. {len(txt)} karakter · {u}")
        print(f"Tersimpan di {out}")
    else:
        print(__doc__)
