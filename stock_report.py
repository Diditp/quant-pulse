"""
QuantPulse · stock_report.py
============================
Analisa saham IDX dengan kerangka 6 langkah (gaya riset "smart money"):

    1. Insider        — siapa beli/jual, kapan, berapa, di harga berapa           (25 poin)
    2. Institusi      — aliran dana asing: akumulasi / distribusi                  (20 poin)
    3. Katalis        — apa pemicunya, kapan, seberapa konkret (level 1–4)         (25 poin)
    4. Fundamental    — valuasi vs sektor, pertumbuhan, target analis, dividen     (20 poin)
    5. Risiko         — apa yang bisa membuat thesis salah (red flag)              (10 poin)
    6. Grade alasan — gabungan 0–100 → A–E (kualitas alasan; keputusan beli tetap dari Skor Kekuatan, decision.py) → AKUMULASI / WATCHLIST / BELUM MENARIK

Skor tiap faktor: 0 = tidak ada data / negatif, 50 = ada tapi lemah, 100 = kuat & jelas (25/75 = di antaranya).
Timing memakai Skor Kekuatan (satu-satunya bagian yang TERUJI) dan ditampilkan terpisah; Q1 = red flag besar.
Buyback dihitung sebagai katalis lemah karena uji event study QuantPulse (rata-rata tertinggal −2,1%).

Kalimat disusun dengan template dari data (tanpa AI). Arah transaksi insider ada di PDF BEI dan tidak bisa
dibaca otomatis → pengguna dapat mencatatnya (insider_notes.json) dan skor ikut memakainya.
Juga menyimpan watchlist pantauan (watchlist.json).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

CACHE_DIR = Path(os.getenv("QP_CACHE_DIR", str(Path(__file__).resolve().parent / ".qp_cache")))
INSIDER_FILE = CACHE_DIR / "insider_notes.json"
WATCHLIST_FILE = CACHE_DIR / "watchlist.json"

WEIGHTS_2026: Dict[str, int] = {"insider": 25, "catalyst": 25, "institution": 20, "fundamental": 20, "redflag": 10}
# Pemeliharaan Jan 2027: uji insider (Edge Lab, 115 pembelian direksi/komisaris Des 2025–Nov 2026) TIDAK TERBUKTI
# (rata-rata −0,03% vs saham lain dalam 20 hari) → bobot insider diturunkan; sisa ke fundamental & risiko.
WEIGHTS_2027: Dict[str, int] = {"insider": 10, "catalyst": 25, "institution": 20, "fundamental": 30, "redflag": 15}
WEIGHTS_FROM = date(2027, 1, 1)


def current_weights(today: Optional[date] = None) -> Dict[str, int]:
    return WEIGHTS_2027 if (today or date.today()) >= WEIGHTS_FROM else WEIGHTS_2026


WEIGHTS: Dict[str, int] = current_weights()
INSIDER_TEST_NOTE = ("Uji 2026: 115 pembelian direksi/komisaris (Des 2025–Nov 2026) rata-rata −0,03% vs saham lain "
                     "dalam 20 hari — TIDAK TERBUKTI sebagai sinyal. Bobot langkah ini "
                     + ("diturunkan ke 10 poin (Jan 2027)." if WEIGHTS is WEIGHTS_2027 else
                        "25 poin, turun ke 10 poin mulai Jan 2027."))
_HEAVIEST = " & ".join(k for k in ("insider", "catalyst", "fundamental")
                       if WEIGHTS[k] == max(WEIGHTS.values())).replace("insider", "Insider").replace(
    "catalyst", "katalis").replace("fundamental", "Fundamental")
STEP_TITLE = {
    "insider": ("Insider", "siapa beli/jual, kapan, berapa", "Info: diuji 2026, belum terbukti mendahului kenaikan harga"),
    "institution": ("Institusi & asing", "siapa masuk, tren naik/turun", "Smart money yang sudah riset sebelum masuk"),
    "catalyst": ("Katalis", "apa pemicunya, kapan, seberapa konkret",
                 "Membedakan “menarik” vs “menarik dan ada timing-nya”"),
    "fundamental": ("Fundamental cepat", "valuasi, pertumbuhan, target analis, dividen",
                    "Filter “apakah bisnisnya masih sehat”"),
    "redflag": ("Risiko & counter-signal", "apa yang bisa membuat thesis salah", "Yang harus dipantau setelah masuk"),
}
STEP_ORDER = ("insider", "institution", "catalyst", "fundamental", "redflag")
ROLE_WEIGHT = {"Direktur Utama": 3, "Pengendali": 3, "Direktur": 2, "Komisaris Utama": 2, "Pemegang ≥5%": 2,
               "Komisaris": 1, "Komisaris Independen": 0.5, "Institusi ≥5%": 0, "Lainnya": 1}
# Institusi/kustodian ≥5% (mis. broker global) sering memegang posisi klien → ditampilkan, tidak dinilai
INFO_ONLY_ROLES = ("Institusi ≥5%",)
ROLES = tuple(ROLE_WEIGHT)
REC_ID = {"strong_buy": "Beli kuat", "buy": "Beli", "hold": "Tahan", "underperform": "Kurangi",
          "sell": "Jual", "strong_sell": "Jual kuat", "none": "—"}
IMPORT_SENSITIVE = ("consumer cyclical", "consumer defensive", "auto", "industrials", "healthcare", "technology")
LEVEL1_TYPES = {"TENDER": "Tender offer", "MNA": "Akuisisi / merger", "DIVIDEND": "Dividen", "SPLIT": "Stock split"}
DILUTION_TYPES = {"RIGHTS": "right issue", "PRIVATE": "private placement", "TREASURY_SALE": "penjualan saham treasuri"}
LEVEL2_NEWS = re.compile(r"strategic review|kajian strategis|ekspansi|kontrak baru|\bkontrak\b|akuisisi|divestasi|"
                         r"pabrik baru|kapasitas|rencana (pembelian|penjualan|ekspansi)|spin.?off|ipo anak", re.I)
LEVEL_NAME = {1: "Konkret + bertanggal", 2: "Konkret, belum bertanggal", 3: "Potensial, sektoral", 4: "Belum ada"}
IDX_DISCLOSURE = "https://www.idx.co.id/id/perusahaan-tercatat/keterbukaan-informasi/"


# =============================================================================
# DATA CLASS
# =============================================================================

@dataclass
class Answer:
    q: str
    a: str
    tone: str = "neutral"          # good / bad / neutral / missing


STEP_TONE = {"insider": "good", "institution": "info", "catalyst": "warn", "fundamental": "neutral", "redflag": "crit"}


@dataclass
class Step:
    key: str
    score: int                     # 0 / 25 / 50 / 75 / 100
    status: str                    # Sinyal kuat / Butuh konfirmasi / Negatif / Netral
    answers: List[Answer] = field(default_factory=list)
    note: str = ""
    links: List[Tuple[str, str]] = field(default_factory=list)
    title: str = ""
    subtitle: str = ""
    why: str = ""
    weight: int = 0
    tone: str = ""
    available: bool = True         # False = data tidak bisa diambil → tidak dinilai, bobotnya dibagi ke faktor lain

    def __post_init__(self) -> None:
        if self.key in STEP_TITLE:
            t, sub, why = STEP_TITLE[self.key]
            self.title, self.subtitle, self.why = self.title or t, self.subtitle or sub, self.why or why
        self.weight = self.weight or WEIGHTS.get(self.key, 0)
        self.tone = self.tone or STEP_TONE.get(self.key, "info")

    @property
    def points(self) -> float:
        return self.weight * self.score / 100


@dataclass
class Risk:
    category: str
    check: str
    finding: str
    level: str                     # besar / minor / aman / —


@dataclass
class StockReport:
    ticker: str
    code: str
    name: str
    sector: str
    price: Optional[float]
    ytd: Optional[float]
    metrics: Dict[str, str] = field(default_factory=dict)
    steps: Dict[str, Step] = field(default_factory=dict)
    risks: List[Risk] = field(default_factory=list)
    tags: List[Tuple[str, str]] = field(default_factory=list)
    timing: Dict[str, Any] = field(default_factory=dict)
    total: float = 0.0
    grade: str = "E"
    verdict: str = ""
    verdict_kind: str = "crit"                                   # good / warn / crit
    checks: List[Tuple[str, bool]] = field(default_factory=list)
    upgrades: List[str] = field(default_factory=list)            # yang membuat saham "naik kelas"
    plan: str = ""
    asset_class: str = "IDX"
    order: Tuple[str, ...] = STEP_ORDER
    timing_text: str = ""                                        # baris timing (teruji / belum teruji)
    coverage: int = 100                                          # bobot faktor yang punya data (dari 100)
    missing: List[str] = field(default_factory=list)             # judul faktor tanpa data
    score_title: str = "Grade alasan — gabungkan semua jadi satu nilai"
    score_sub: str = f"{_HEAVIEST} paling berat · 75+ akumulasi · 45–74 watchlist · bobot belum teruji"

    def score_of(self, key: str) -> int:
        s = self.steps.get(key)
        return s.score if s is not None and s.available else -1


# =============================================================================
# HELPER
# =============================================================================

def no_data(step: "Step") -> "Step":
    """Tandai faktor tanpa data: tidak dinilai (bukan 0), bobotnya dibagi ke faktor yang punya data."""
    step.available, step.status, step.score = False, "Tanpa data", 0
    return step


def finalize_total(rep: "StockReport") -> Tuple[int, int]:
    """Nilai 0–100 dari faktor yang punya data saja (bobot dinormalisasi). Return (n faktor ≥50, n faktor berdata)."""
    avail = [s for s in rep.steps.values() if s.available]
    w = sum(s.weight for s in avail)
    rep.coverage = int(round(w))
    rep.missing = [s.title for s in rep.steps.values() if not s.available]
    rep.total = float(round(sum(s.points for s in avail) / w * 100)) if w else 0.0
    return sum(1 for s in avail if s.score >= 50), len(avail)


MIN_COVERAGE = 60      # di bawah ini nilai tidak dipakai (terlalu sedikit faktor berdata)


def coverage_guard(rep: "StockReport") -> None:
    """Data < MIN_COVERAGE% bobot → grade '?' dan vonis 'DATA KURANG' (jangan menilai dari 1–2 faktor saja)."""
    if rep.coverage < MIN_COVERAGE:
        rep.grade = "?"
        if not any(k.level == "besar" for k in rep.risks):          # red flag besar tetap menang
            rep.verdict, rep.verdict_kind = "DATA KURANG — CEK MANUAL", "warn"
        rep.checks.append((f"Data cukup (≥{MIN_COVERAGE}/100 bobot) — sekarang {rep.coverage}", False))


def checks_line(n50: int, n_avail: int) -> Tuple[str, bool]:
    need = max(1, n_avail - 1)                       # 4 dari 5 → 3 dari 4 bila satu faktor tanpa data
    return (f"Minimal {need} dari {n_avail} faktor berdata skor ≥50", n50 >= need)


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _idn(x: str) -> str:
    return x.replace(",", "X").replace(".", ",").replace("X", ".")


def rupiah(v: Optional[float], digits: int = 0) -> str:
    if v is None:
        return "—"
    a, sign = abs(v), ("−" if v < 0 else "")
    if a >= 1e12:
        return f"{sign}Rp{_idn(f'{a / 1e12:,.2f}')} T"
    if a >= 1e9:
        return f"{sign}Rp{_idn(f'{a / 1e9:,.1f}')} M"
    if a >= 1e6:
        return f"{sign}Rp{_idn(f'{a / 1e6:,.0f}')} jt"
    return f"{sign}Rp{_idn(f'{a:,.{digits}f}')}"


def _pct(v: Optional[float], digits: int = 0) -> str:
    return "—" if v is None else _idn(f"{v:+.{digits}f}") + "%"


def pct_rank(value: Optional[float], peers: Sequence[float], lower_is_better: bool = True) -> Optional[float]:
    vals = [p for p in peers if p is not None and np.isfinite(p) and p > 0]
    if value is None or value <= 0 or len(vals) < 5:
        return None
    frac = float(np.mean([p < value for p in vals]) + 0.5 * np.mean([p == value for p in vals]))
    return 100 * (1 - frac) if lower_is_better else 100 * frac


def flow_stats(flow: Optional[pd.DataFrame], code: str, year_start: pd.Timestamp) -> Dict[str, Any]:
    """Net beli asing (Rp) 5/20/60 hari & sejak awal tahun, rasio thd nilai transaksi 20 hari, minggu positif."""
    if flow is None or flow.empty:
        return {}
    d = flow[flow["code"] == code].sort_values("date")
    if d.empty:
        return {}
    last20 = d.tail(20)
    val20 = float(last20["value"].sum()) or None
    wk = last20["net_value"].to_numpy()
    chunks = [wk[k:k + 5] for k in range(0, len(wk), 5)]
    return {"net5": float(d.tail(5)["net_value"].sum()), "net20": float(wk.sum()),
            "net60": float(d.tail(60)["net_value"].sum()),
            "ytd": float(d[d["date"] >= year_start]["net_value"].sum()),
            "ratio20": float(wk.sum()) / val20 if val20 else None,
            "pos_weeks": sum(1 for c in chunks if c.sum() > 0), "weeks": len(chunks)}


# =============================================================================
# PENYIMPANAN: CATATAN INSIDER & WATCHLIST
# =============================================================================

def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — file belum ada / rusak
        return default


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def load_insider_notes(code: Optional[str] = None) -> Any:
    data = _read_json(INSIDER_FILE, {})
    return data.get(code, []) if code else data


def add_insider_note(code: str, when: date, who: str, role: str, side: str, shares: float, price: float,
                     pct_of_holding: Optional[float] = None) -> None:
    data = _read_json(INSIDER_FILE, {})
    data.setdefault(code, []).append({"date": when.isoformat(), "who": who.strip() or "—", "role": role,
                                      "side": side, "shares": float(shares), "price": float(price),
                                      "pct_of_holding": pct_of_holding})
    data[code].sort(key=lambda x: x["date"], reverse=True)
    _write_json(INSIDER_FILE, data)


def delete_insider_note(code: str, index: int) -> None:
    data = _read_json(INSIDER_FILE, {})
    if 0 <= index < len(data.get(code, [])):
        data[code].pop(index)
        _write_json(INSIDER_FILE, data)


def load_watchlist() -> Dict[str, Dict[str, Any]]:
    return _read_json(WATCHLIST_FILE, {})


def add_to_watchlist(rep: "StockReport") -> None:
    wl = load_watchlist()
    wl[rep.code] = {"ticker": rep.ticker, "asset": rep.asset_class, "added": date.today().isoformat(),
                    "direction": rep.timing.get("direction"), "score_added": rep.total,
                    "verdict_added": rep.verdict, "price_added": rep.price, "upgrades": rep.upgrades[:4]}
    _write_json(WATCHLIST_FILE, wl)


def remove_from_watchlist(code: str) -> None:
    wl = load_watchlist()
    if wl.pop(code, None) is not None:
        _write_json(WATCHLIST_FILE, wl)


# =============================================================================
# LANGKAH 1–4
# =============================================================================

def _days_ago(iso: str, today: date) -> int:
    return (today - date.fromisoformat(iso[:10])).days


def _step_insider(code: str, price: Optional[float], insider_events: List[Any],
                  notes: List[Dict[str, Any]], today: date) -> Tuple[Step, List[Risk]]:
    risks: List[Risk] = []
    links = [("Keterbukaan Informasi BEI", IDX_DISCLOSURE), (f"Stockbit {code}", f"https://stockbit.com/symbol/{code}")]
    notes = sorted((n for n in notes if n.get("date")), key=lambda n: n["date"], reverse=True)
    recent = [n for n in notes if _days_ago(n["date"], today) <= 180]
    near = [n for n in recent if _days_ago(n["date"], today) <= 90]
    scored = [n for n in near if n.get("role") not in INFO_ONLY_ROLES]
    buys = [n for n in scored if n["side"] == "beli"]
    sells = [n for n in scored if n["side"] == "jual"]
    other = [n for n in near if n["side"] not in ("beli", "jual")]
    info_only = [n for n in near if n.get("role") in INFO_ONLY_ROLES and n["side"] in ("beli", "jual")]
    auto_urls = {n.get("url") for n in notes if n.get("source")}
    A: List[Answer] = []
    if not recent:
        if insider_events:
            A.append(Answer("Siapa yang beli/jual?", f"Ada {len(insider_events)} laporan kepemilikan di BEI dalam 90 "
                            "hari, tapi lampiran PDF-nya belum bisa dibaca otomatis (gagal unduh / format lain).",
                            "missing"))
            return no_data(Step("insider", 0, "Butuh konfirmasi", A,
                                "Arah transaksi belum terbaca → faktor ini tidak dinilai (bobot dibagi ke faktor lain). "
                                "Buka laporan di BEI/Stockbit lalu catat di bawah — skor langsung ikut berubah.",
                                links)), risks
        A.append(Answer("Siapa yang beli/jual?", "Tidak ada laporan transaksi insider dalam 90 hari.", "neutral"))
        return Step("insider", 50, "Netral", A, "Tidak ada transaksi insider = netral (nilai tengah 50): tidak ada "
                    "yang menjual, tapi juga belum ada bukti beli. " + INSIDER_TEST_NOTE, links), risks

    who_b = sorted({n["who"] for n in buys})
    who_s = sorted({n["who"] for n in sells})
    val_b = sum(n["shares"] * n["price"] for n in buys)
    val_s = sum(n["shares"] * n["price"] for n in sells)
    A.append(Answer("Siapa yang beli?",
                    (", ".join(dict.fromkeys(f"{n['who']} ({n['role']})" for n in buys)) or "Tidak ada pembelian 90 hari")
                    + (f" · yang jual: {', '.join(who_s[:3])}" if who_s else ""),
                    "good" if buys and not sells else "bad" if sells and not buys else "neutral"))
    last = recent[0]["date"]
    A.append(Answer("Kapan?", f"Terakhir {last} ({_days_ago(last, today)} hari lalu)"
                    + (" — relevan (≤90 hari)" if near else " — sudah >90 hari, kurang relevan"),
                    "good" if near else "neutral"))
    sig = [n for n in buys if (n.get("pct_of_holding") or 0) >= 5]
    if buys:
        pcts = [n["pct_of_holding"] for n in buys if n.get("pct_of_holding") is not None]
        A.append(Answer("Berapa % dari kepemilikannya?",
                        (f"Rata-rata menambah {_idn(f'{np.mean(pcts):.1f}')}% dari kepemilikan sebelumnya — "
                         + ("signifikan" if sig else "kecil/rutin")) if pcts else
                        f"Nilai beli {rupiah(val_b)} (persentase kepemilikan belum dicatat)",
                        "good" if sig else "neutral"))
        avg = val_b / max(1e-9, sum(n["shares"] for n in buys))
        disc = (price / avg - 1) * 100 if price else None
        A.append(Answer("Di harga berapa?", f"Rata-rata harga beli insider {rupiah(avg)}"
                        + (f"; harga sekarang {rupiah(price)} ({_pct(disc)} dari harga insider)"
                           if disc is not None else ""),
                        "good" if disc is not None and disc < 0 else "neutral"))
    A.append(Answer("Beberapa insider beli bersamaan?",
                    f"{len(who_b)} orang membeli dalam 90 hari" + (" — konsensus internal" if len(who_b) >= 2 else ""),
                    "good" if len(who_b) >= 2 else "neutral"))
    if other:
        A.append(Answer("Transaksi bukan pasar?", f"{len(other)} laporan (mis. "
                        + "; ".join(f"{n['who'][:24]}: {(n.get('purpose') or 'lainnya')[:40]}" for n in other[:2])
                        + ") — hibah/ESOP/restrukturisasi/repo, tidak dihitung", "neutral"))
    if info_only:
        A.append(Answer("Institusi ≥5%?", "; ".join(f"{n['who'][:28]} {n['side']} {n['shares']:,.0f} lbr".replace(",", ".")
                                                    for n in info_only[:3])
                        + " — sering posisi klien/kustodian, info saja", "neutral"))
    if auto_urls - {None}:
        A.append(Answer("Sumber?", f"{len(auto_urls - {None})} laporan BEI dibaca otomatis"
                        + (f" dari {len(insider_events)}" if insider_events else "")
                        + (" + catatan manual" if any(not n.get('source') for n in notes) else ""), "neutral"))
    strong_buyer = any(ROLE_WEIGHT.get(n.get("role"), 1) >= 2 for n in buys)
    if len(who_b) >= 2 and (sig or strong_buyer) and val_b > val_s:
        score, status = 100, "Sinyal kuat"
    elif buys and val_b >= val_s:
        score, status = 50, "Butuh konfirmasi"
    elif sells:
        score, status = 0, "Negatif"
    else:
        score, status = 50, "Netral"            # tidak ada beli/jual pasar oleh insider → nilai tengah
    if sells and val_s > val_b:
        big = len(who_s) >= 2 or any(ROLE_WEIGHT.get(n.get("role"), 1) >= 2 for n in sells)
        risks.append(Risk("Insider jual", "Ada orang dalam yang justru keluar?",
                          f"{', '.join(who_s[:3])} menjual {rupiah(val_s)} dalam 90 hari", "besar" if big else "minor"))
    return Step("insider", score, status, A, "Dari laporan kepemilikan BEI (formulir KSEI, dibaca otomatis) dan catatan "
                "manual Anda. Hanya pembelian/penjualan pasar oleh direksi, komisaris, pengendali & pemegang ≥5% yang "
                "dinilai. " + INSIDER_TEST_NOTE, links), risks


def _step_institution(flow: Dict[str, Any], ytd_price: Optional[float]) -> Tuple[Step, List[Risk]]:
    risks: List[Risk] = []
    links = [("RTI — broker summary", "https://www.rti.co.id/")]
    if not flow or flow.get("ratio20") is None:
        return no_data(Step("institution", 0, "Butuh konfirmasi",
                            [Answer("Asing akumulasi atau distribusi?", "Data aliran asing BEI tidak tersedia.",
                                    "missing")],
                            "Tidak dinilai (bobot dibagi ke faktor lain). Cek broker summary secara manual.",
                            links)), risks
    r20, ytd, n20, n60 = flow["ratio20"], flow["ytd"], flow["net20"], flow["net60"]
    A = [Answer("Tren asing 20 & 60 hari?",
                f"20 hari {rupiah(n20)} ({_pct(r20 * 100, 1)} dari nilai transaksi) · 60 hari {rupiah(n60)}",
                "good" if n20 > 0 and n60 > 0 else "bad" if n20 < 0 and n60 < 0 else "neutral"),
         Answer("Sejak awal tahun?", f"Net {'beli' if ytd > 0 else 'jual'} asing {rupiah(abs(ytd))} YTD",
                "good" if ytd > 0 else "bad")]
    if ytd_price is not None and ytd > 0 and ytd_price < 0:
        A.append(Answer("Akumulasi di tengah koreksi?",
                        f"Ya — harga {_pct(ytd_price)} YTD tapi asing tetap net beli: permintaan institusi lebih besar "
                        "dari yang keluar.", "good"))
    A.append(Answer("Konsisten?", f"Net beli di {flow['pos_weeks']} dari {flow['weeks']} minggu terakhir",
                    "good" if flow["pos_weeks"] >= 3 else "bad" if flow["pos_weeks"] <= 1 else "neutral"))
    if n20 > 0 and ytd > 0 and r20 > 0.03:
        score, status = 100, "Sinyal kuat"
    elif n20 > 0 and (ytd > 0 or n60 > 0):
        score, status = 75, "Sinyal kuat"
    elif n20 < 0 and n60 < 0 and ytd < 0 and r20 >= -0.03:
        score, status = 25, "Butuh konfirmasi"
    elif abs(r20) <= 0.03 or (n20 > 0) != (ytd > 0):
        score, status = 50, "Butuh konfirmasi"
    else:
        score, status = 0, "Negatif"
        risks.append(Risk("Institusi jual", "Dana asing keluar sistematis?",
                          f"Net jual {rupiah(abs(n20))} (20 hari) & {rupiah(abs(ytd))} YTD", "minor"))
    return Step("institution", score, status, A,
                "Uji QuantPulse: mengikuti aliran asing saja belum terbukti memberi keunggulan — pakai sebagai "
                "konfirmasi, bukan alasan tunggal.", links), risks


def _step_catalyst(events: List[Any], news: List[Any], commodity: Optional[str],
                   commodity_trend: Optional[int]) -> Tuple[Step, List[Risk], int]:
    risks: List[Risk] = []
    lvl1 = [e for e in events if e.type_key in LEVEL1_TYPES]
    buyback = [e for e in events if e.type_key == "BUYBACK"]
    dil = [e for e in events if e.type_key in DILUTION_TYPES]
    uma = [e for e in events if e.type_key == "UMA"]
    lvl2 = [n for n in news if LEVEL2_NEWS.search(getattr(n, "title", "") or "")]
    A: List[Answer] = []
    if lvl1:
        level = 1
        A.append(Answer("Pemicu resmi?", "; ".join(f"{LEVEL1_TYPES[e.type_key]} ({e.when[:10]})" for e in lvl1[:3]),
                        "good"))
    elif buyback:
        level = 1
        A.append(Answer("Pemicu resmi?", f"Buyback diumumkan ({buyback[0].when[:10]})", "neutral"))
    elif lvl2:
        level = 2
        A.append(Answer("Rencana yang sudah dikonfirmasi?", "; ".join(n.title[:90] for n in lvl2[:2]), "good"))
    elif commodity:
        level = 3
        tr = {1: "naik", -1: "turun", 0: "datar"}.get(commodity_trend, "belum diketahui")
        A.append(Answer("Katalis sektoral?", f"Bergantung harga {commodity.lower()} (tren {tr})",
                        "good" if commodity_trend == 1 else "bad" if commodity_trend == -1 else "neutral"))
    else:
        level = 4
        A.append(Answer("Ada pemicu?", "Tidak ada katalis spesifik teridentifikasi dalam 90 hari.", "missing"))
    A.insert(0, Answer("Level konkret", f"Level {level} — {LEVEL_NAME[level]}",
                       "good" if level <= 2 else "neutral" if level == 3 else "missing"))
    if buyback:
        A.append(Answer("Catatan buyback", "Uji event study QuantPulse (176 kasus): setelah pengumuman buyback saham "
                        "rata-rata TERTINGGAL −2,1% dari saham lain — dihitung sebagai katalis lemah.", "bad"))
        risks.append(Risk("Buyback", "Katalis yang historisnya tidak mendorong harga?",
                          "Buyback — teruji rata-rata tertinggal −2,1%", "minor"))
    if dil:
        risks.append(Risk("Dilusi", "Ada penambahan saham baru?",
                          ", ".join(sorted({DILUTION_TYPES[e.type_key] for e in dil})), "minor"))
    if uma:
        risks.append(Risk("Peringatan bursa", "UMA / suspensi?", f"{len(uma)} peringatan BEI dalam 90 hari", "besar"))
    score = {1: 100 if lvl1 else 50, 2: 75, 3: 25 if commodity_trend == -1 else 50, 4: 0}[level]
    status = "Sinyal kuat" if score >= 75 else "Butuh konfirmasi" if score > 0 else "Netral"
    return Step("catalyst", score, status, A,
                "Level 1 = diumumkan resmi & bertanggal; level 3–4 = menarik tapi belum ada pemicu. "
                "Jadwal RUPS & laporan keuangan: cek kalender di Stockbit/BEI.",
                [("Keterbukaan Informasi BEI", IDX_DISCLOSURE)]), risks, level


def _step_fundamental(code: str, fund: Dict[str, Any], peers: Optional[pd.DataFrame], price: Optional[float]
                      ) -> Tuple[Step, List[Risk], Dict[str, Any]]:
    risks: List[Risk] = []
    links = [(f"Stockbit {code} — keuangan", f"https://stockbit.com/symbol/{code}")]
    sector = str(fund.get("sector") or "—")
    pe, pbv, roe = _num(fund.get("pe")), _num(fund.get("pbv")), _num(fund.get("roe"))
    rev, eps, dy = _num(fund.get("rev_growth")), _num(fund.get("eps_growth")), _num(fund.get("div_yield"))
    tgt, n_an = _num(fund.get("target_mean")), _num(fund.get("n_analysts"))
    upside = (tgt / price - 1) * 100 if tgt and price else None
    info = {"upside": upside, "target": tgt, "n_analysts": n_an, "div_yield": dy, "pe": pe}
    if not any(v is not None for v in (pe, pbv, roe, rev, eps, dy, tgt)):
        return no_data(Step("fundamental", 0, "Butuh konfirmasi",
                            [Answer("Data fundamental", "Tidak tersedia (Yahoo Finance).", "missing")],
                            "Tidak dinilai (bobot dibagi ke faktor lain).", links)), risks, info
    pts = 0
    A: List[Answer] = []
    if peers is not None and not peers.empty:
        same = peers[peers["sector"] == sector]
        pool = same if len(same) >= 5 else peers
        parts = [x for x in (pct_rank(pe, pool["pe"].tolist()), pct_rank(pbv, pool["pbv"].tolist())) if x is not None]
        val = float(np.mean(parts)) if parts else None
        med = _num(pool["pe"].where(pool["pe"] > 0).median())
        if val is not None:
            word = "lebih murah dari" if val >= 60 else "lebih mahal dari" if val <= 35 else "setara"
            A.append(Answer("Valuasi vs sektor?",
                            (_idn(f"PER {pe:.1f}× vs median {med:.1f}×") if pe and med else _idn(f"PBV {pbv:.2f}×"))
                            + f" — {word} sektor", "good" if val >= 60 else "bad" if val <= 35 else "neutral"))
            pts += 1 if val >= 60 else -1 if val <= 35 else 0
    src = fund.get("fin_source")                      # "laporan resmi BEI · Kuartal III 2026" bila tersedia
    if rev is not None:
        A.append(Answer("Pendapatan tumbuh?", f"{_pct(rev)} " + (f"YTD vs tahun lalu ({src})" if src else
                                                                  "YoY (kuartal terakhir)"), "good" if rev >= 0 else "bad"))
        pts += 1 if rev >= 0 else (-1 if rev < -10 else 0)
    if eps is not None:
        A.append(Answer("Laba?", (f"Laba {_pct(eps)} YTD vs tahun lalu" if src else f"EPS {_pct(eps)} YoY") + (" — turun signifikan: seasonal atau struktural? tunggu "
                                                           "kuartal berikutnya" if eps < -20 else ""),
                        "good" if eps >= 0 else "bad"))
        if eps < -20:
            pts -= 1
            risks.append(Risk("Laba turun", "Laba turun signifikan?", f"EPS {_pct(eps)} YoY", "minor"))
    if fund.get("fin_extra"):
        A.append(Answer("Dari laporan resmi?", str(fund["fin_extra"]), "neutral"))
    if roe is not None:
        A.append(Answer("Kualitas (ROE)?", _idn(f"ROE {roe:.1f}%") + (" disetahunkan" if src else ""),
                        "good" if roe >= 15 else "bad" if roe < 5 else "neutral"))
        if roe < 0:
            risks.append(Risk("Rugi", "Perusahaan merugi?", _idn(f"ROE {roe:.1f}%"), "minor"))
    if upside is not None and (n_an or 0) >= 3:
        rec = REC_ID.get(str(fund.get("rec_key")), str(fund.get("rec_key"))) if fund.get("rec_key") else ""
        A.append(Answer("Upside ke target analis?",
                        f"{_pct(upside)} ke {rupiah(tgt)} ({int(n_an)} analis{', ' + rec if rec else ''})"
                        + (" — signifikan (>30%)" if upside > 30 else ""),
                        "good" if upside > 30 else "bad" if upside < 0 else "neutral"))
        pts += 1 if upside > 30 else -1 if upside < 0 else 0
    elif upside is not None:
        A.append(Answer("Upside ke target analis?", f"{_pct(upside)} — hanya {int(n_an or 0)} analis, kurang "
                        "representatif", "neutral"))
    if dy is not None:
        A.append(Answer("Dividen?", _idn(f"Yield {dy:.1f}%") + (" — tinggi (>5%)" if dy >= 5 else ""),
                        "good" if dy >= 5 else "neutral"))
        pts += 1 if dy >= 5 else 0
    score = 100 if pts >= 3 else 75 if pts == 2 else 50 if pts >= 0 else 0
    status = "Sinyal kuat" if score >= 75 else "Butuh konfirmasi" if score == 50 else "Negatif"
    return Step("fundamental", score, status, A,
                (f"Pertumbuhan, ROE, PER & PBV dari {src}; target analis & dividen dari Yahoo. " if src else
                 "Sumber: Yahoo Finance (tekan 'Ambil dari BEI' di kotak laporan keuangan untuk angka resmi). ")
                + "Belum teruji sebagai sinyal. Pembandingnya sektor.", links), risks, info


# =============================================================================
# LAPORAN LENGKAP
# =============================================================================

def build_report(r: Any, sc: Optional[Dict[str, Any]], conf: Any, fund: Optional[Dict[str, Any]],
                 peers: Optional[pd.DataFrame], flow: Dict[str, Any], catalysts: Any, news: Any,
                 market: Dict[str, Any], macro: Dict[str, Any], ytd: Optional[float],
                 commodity: Optional[str] = None, commodity_trend: Optional[int] = None,
                 sector_avg: Optional[float] = None, insider_notes: Optional[List[Dict[str, Any]]] = None,
                 sl_atr: float = 1.5, hold_days: int = 20, today: Optional[date] = None) -> StockReport:
    today = today or date.today()
    fund = dict(fund or {})
    code = r.ticker.replace(".JK", "")
    price = _num(r.snapshot.get("close")) or _num(fund.get("price"))
    rep = StockReport(ticker=r.ticker, code=code, name=str(fund.get("name") or code),
                      sector=str(fund.get("sector") or "—"), price=price, ytd=ytd)
    evs = list(getattr(catalysts, "events", []) or []) if catalysts is not None else []
    items = list(getattr(news, "items", []) or []) if news is not None else []

    s1, k1 = _step_insider(code, price, [e for e in evs if e.type_key == "INSIDER"], insider_notes or [], today)
    s2, k2 = _step_institution(flow, ytd)
    s3, k3, level = _step_catalyst(evs, items, commodity, commodity_trend)
    s4, k4, finfo = _step_fundamental(code, fund, peers, price)
    risks = k1 + k2 + k3 + k4

    # --- Risiko makro / sektoral / pasar / teknikal / timing
    sector, industry = rep.sector, str(fund.get("industry") or "")
    idr = (macro or {}).get("usdidr")
    sens = any(k in (sector + " " + industry).lower() for k in IMPORT_SENSITIVE)
    if idr is not None and getattr(idr, "signal", "") == "IDR_WEAKENING":
        risks.insert(0, Risk("Makro", "Kurs/suku bunga berdampak ke sektor ini?",
                             "Rupiah melemah" + (f" — {sector} sensitif biaya impor" if sens else ""),
                             "minor" if sens else "aman"))
    else:
        risks.insert(0, Risk("Makro", "Kurs/suku bunga berdampak ke sektor ini?", "Rupiah tidak sedang melemah",
                             "aman"))
    if sector_avg is not None:
        risks.append(Risk("Sektoral", "Seluruh sektor sedang tertekan?",
                          f"Rata-rata Skor Kekuatan sektor {sector}: {sector_avg:.0f}"
                          + (" — sektor dihindari model" if sector_avg <= 40 else ""),
                          "minor" if sector_avg <= 40 else "aman"))
    idx = (market or {}).get("index") or {}
    ic, ie = _num(idx.get("close")), _num(idx.get("ema200"))
    if ic and ie and ic < ie:
        risks.append(Risk("Pasar", "IHSG dalam tren turun?",
                          f"IHSG {_pct((ic / ie - 1) * 100)} dari EMA200 — perkecil lot", "minor"))
    close, ema = _num(r.snapshot.get("close")), _num(r.snapshot.get("ema200"))
    if close and ema and close < ema:
        risks.append(Risk("Teknikal", "Tren besar masih turun?", f"Harga {_pct((close / ema - 1) * 100)} dari EMA200",
                          "minor"))
    q = int(sc["quintile"]) if sc else None
    if q == 1:
        risks.append(Risk("Timing (teruji)", "Model teruji menilai saham ini tertinggal?",
                          f"Skor Kekuatan Q1 (#{sc['rank']}/{sc['n']}) — historis paling tertinggal", "besar"))
    risks.append(Risk("Kompetisi", "Ada pemain baru yang mengambil pangsa pasar?", "Cek manual (berita/laporan)", "—"))
    risks.append(Risk("Regulasi", "Ada aturan baru yang merugikan sektor ini?", "Cek manual (berita/regulator)", "—"))
    big = [k for k in risks if k.level == "besar"]
    minor = [k for k in risks if k.level == "minor"]
    rf_score = 0 if big else 100 if not minor else 50 if len(minor) == 1 else 25
    s5 = Step("redflag", rf_score, "Negatif" if big else "Sinyal kuat" if not minor else "Butuh konfirmasi",
              [Answer("Red flag besar", ", ".join(k.category for k in big) or "Tidak ada", "bad" if big else "good"),
               Answer("Risiko minor", ", ".join(k.category for k in minor) or "Tidak ada",
                      "bad" if len(minor) >= 2 else "neutral" if minor else "good")],
              "Bukan untuk membatalkan thesis, tapi untuk tahu apa yang dipantau setelah masuk (sinyal exit).")
    rep.steps = {"insider": s1, "institution": s2, "catalyst": s3, "fundamental": s4, "redflag": s5}
    rep.risks = risks

    # --- Skor & keputusan
    n50, n_avail = finalize_total(rep)
    rep.checks = [checks_line(n50, n_avail),
                  ("Insider ATAU katalis skor 100", s1.score == 100 or s3.score == 100),
                  ("Tidak ada red flag besar", not big)]
    if rep.total >= 75 and all(ok for _, ok in rep.checks):
        rep.verdict, rep.verdict_kind = "AKUMULASI BERTAHAP", "good"
    elif rep.total >= 45 and q != 1:
        rep.verdict, rep.verdict_kind = "WATCHLIST — BUTUH KONFIRMASI", "warn"
    else:
        rep.verdict, rep.verdict_kind = "BELUM MENARIK", "crit"
    rep.grade = ("A" if rep.total >= 75 else "B" if rep.total >= 60 else "C" if rep.total >= 45 else
                 "D" if rep.total >= 30 else "E")
    coverage_guard(rep)

    # --- Yang membuat "naik kelas"
    up = rep.upgrades
    if s1.score < 100:
        up.append("Insider berhenti menjual" if s1.status == "Negatif" else
                  "Direksi/insider mulai beli — cek laporan kepemilikan BEI tiap bulan")
    if s3.score < 100:
        up.append("Muncul katalis konkret & bertanggal (RUPSLB, akuisisi, dividen, tender offer)")
    if s2.score < 75:
        up.append("Asing kembali net beli konsisten beberapa minggu")
    if s4.score < 75:
        up.append("Laporan kuartal berikutnya: pendapatan/laba naik")
    if q is not None and q < 4:
        up.append("Skor Kekuatan (teruji) naik ke Q4/Q5")
    for k in big:
        up.append(f"Red flag hilang: {k.category.lower()}")

    # --- Header
    rep.timing = {"sc": sc, "q": q, "conf": conf}
    if price:
        rep.tags.append((f"Harga {rupiah(price)}", "neutral"))
    if ytd is not None:
        rep.tags.append((f"{_pct(ytd)} YTD", "good" if ytd > 0 else "crit"))
    if sc:
        rep.tags.append((f"Skor Kekuatan Q{q} · {sc['pct']:.0f}", "good" if q >= 4 else "crit" if q == 1 else "neutral"))
    rep.tags.append((f"Katalis level {level}", "good" if level <= 2 else "neutral"))
    if flow.get("ytd") is not None:
        rep.tags.append((f"Asing YTD {rupiah(flow['ytd'])}", "good" if flow["ytd"] > 0 else "crit"))
    up_s = finfo.get("upside")
    rep.metrics = {"Harga": rupiah(price), "YTD": _pct(ytd),
                   "Target analis": rupiah(finfo["target"]) if finfo.get("target") else "—",
                   "Upside analis": _pct(up_s) if up_s is not None else "—",
                   "Dividen": _idn(f"{finfo['div_yield']:.1f}%") if finfo.get("div_yield") is not None else "—",
                   "Rekomendasi": (REC_ID.get(str(fund.get("rec_key")), str(fund.get("rec_key")))
                                   + (f" · {int(finfo['n_analysts'])} analis" if finfo.get("n_analysts") else ""))
                   if fund.get("rec_key") else "—"}

    # --- Rencana
    p = r.trade_plan
    if rep.verdict_kind == "crit":
        rep.plan = "Belum ada rencana beli. Simpan ke watchlist bila ingin memantau sampai naik kelas."
    elif p is not None and p.direction == "LONG":
        sup = _num(p.nearest_support)
        zone = (f"area {rupiah(sup)}–{rupiah(p.entry)}" if sup and p.stop_loss < sup < p.entry
                and rupiah(sup) != rupiah(p.entry) else f"sekitar {rupiah(p.entry)}")
        size = ("ukuran normal (risiko ±1% modal)" if rep.verdict_kind == "good"
                else "kecil dulu (risiko ±0,5% modal) sambil menunggu konfirmasi")
        rep.plan = (f"Entry bertahap di {zone}, stop loss {rupiah(p.stop_loss)} ({sl_atr:g}×ATR, teruji), evaluasi "
                    f"±hari bursa ke-{hold_days}. Posisi {size}.")
    return rep


# =============================================================================
# PERBANDINGAN & PETA SEKTOR
# =============================================================================

def compare_table(reports: Sequence[StockReport]) -> pd.DataFrame:
    rows = []
    for key in reports[0].order:
        s0 = reports[0].steps[key]
        row = {"Faktor": f"{s0.title} ({s0.weight} poin)"}
        for rp in reports:
            s = rp.steps[key]
            row[rp.code] = f"{s.score} · {s.status}" if s.available else "— · Tanpa data"
        best = max(rp.score_of(key) for rp in reports)
        win = [rp.code for rp in reports if rp.score_of(key) == best]
        row["Unggul"] = "seri" if len(win) > 1 else win[0]
        rows.append(row)
    scored = [rp for rp in reports if rp.timing.get("sc")]
    if scored:
        t = {"Faktor": "KEPUTUSAN · Skor Kekuatan (teruji)"}
        for rp in reports:
            sc = rp.timing.get("sc")
            t[rp.code] = f"{sc['pct']:.0f} · Q{sc['quintile']}" if sc else "—"
        t["Unggul"] = max(scored, key=lambda x: x.timing["sc"]["pct"]).code
        rows.append(t)
    elif any(rp.timing.get("direction") for rp in reports):
        rows.append({"Faktor": "Arah dinilai", **{rp.code: rp.timing.get("direction", "—") for rp in reports},
                     "Unggul": ""})
    tot = {"Faktor": "Grade alasan (6 langkah, belum teruji)",
           **{rp.code: f"{rp.grade} · {rp.verdict.split(' —')[0]}" for rp in reports}}
    best = max(rp.total for rp in reports)
    win = [rp.code for rp in reports if rp.total == best]
    tot["Unggul"] = "seri" if len(win) > 1 else win[0]
    rows.append(tot)
    return pd.DataFrame(rows)


def _sector_index(fund: pd.DataFrame) -> pd.DataFrame:
    return fund.set_index("ticker") if "ticker" in fund.columns else fund


def sector_averages(scores: Dict[str, Dict[str, Any]], fund: pd.DataFrame) -> Dict[str, float]:
    f = _sector_index(fund)
    by: Dict[str, List[float]] = {}
    for t, sc in scores.items():
        if t in f.index and pd.notna(f.loc[t, "sector"]):
            by.setdefault(str(f.loc[t, "sector"]), []).append(sc["pct"])
    return {k: float(np.mean(v)) for k, v in by.items() if v}


def sector_map(scores: Dict[str, Dict[str, Any]], fund: pd.DataFrame,
               flow: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per sektor: rata-rata Skor Kekuatan, porsi ✅ Kandidat, net asing 20 hari, saham teratas."""
    rows = []
    f = _sector_index(fund)
    by: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    for t, sc in scores.items():
        sec = str(f.loc[t, "sector"]) if t in f.index and pd.notna(f.loc[t, "sector"]) else "Lainnya"
        by.setdefault(sec if sec not in ("—", "None", "nan") else "Lainnya", []).append((t, sc))
    net20: Dict[str, float] = {}
    if flow is not None and not flow.empty:
        last = flow[flow["date"] >= flow["date"].drop_duplicates().nlargest(20).min()]
        net20 = last.groupby("code")["net_value"].sum().to_dict()
    for sec, items in by.items():
        pcts = [sc["pct"] for _, sc in items]
        cand = sum(1 for _, sc in items if sc["quintile"] >= 4)
        top = sorted(items, key=lambda x: x[1]["pct"], reverse=True)[:4]
        nf = sum(net20.get(t.replace(".JK", ""), 0.0) for t, _ in items) if net20 else None
        avg = float(np.mean(pcts))
        rows.append({"Sektor": sec, "Saham": len(items), "Rata-rata Skor": round(avg),
                     "Kandidat ✅": f"{cand}/{len(items)}", "Asing 20h": rupiah(nf) if nf is not None else "—",
                     "Status": ("Diunggulkan model" if avg >= 60 else "Dihindari model" if avg <= 40 else "Netral"),
                     "Teratas": " · ".join(t.replace(".JK", "") for t, _ in top)})
    return pd.DataFrame(rows).sort_values("Rata-rata Skor", ascending=False).reset_index(drop=True)
