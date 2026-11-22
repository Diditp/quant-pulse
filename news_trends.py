"""
news_trends.py
==============

QuantPulse — Tren berita otomatis (tanpa AI, gratis): tema, sektor & saham yang paling ramai diberitakan
7 hari terakhir dibanding 7 hari sebelumnya, nada judul, dan saham terkait.

Cara kerja (deterministik, bisa diaudit):
1. Ambil judul Google News untuk kueri pasar (market_news.MARKET_QUERIES + "Emiten") di dua jendela:
   7 hari terakhir (`when:7d`) dan 7 hari sebelumnya (`after:… before:…`).
2. Tema: judul dicocokkan dengan kata kunci tiap tema (THEMES) → jumlah berita, perubahan vs minggu lalu,
   nada judul (kata positif vs negatif), contoh judul, dan saham/sektor yang umumnya terkait tema itu.
3. Saham: kode ticker (huruf besar) atau nama perusahaan (ALIASES) yang disebut di judul.

BATASAN: pemetaan tema → saham adalah pengetahuan umum, bukan hasil uji. "Nada" hanya hitungan kata di judul,
bukan prediksi arah harga. Dampak berita ke harga tidak bisa diuji (Google News gratis tanpa arsip). Tidak
memengaruhi skor.

Kontrak publik:
    rep = get_trends()        # TrendReport (tidak raise)
CLI:  python news_trends.py
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

import market_news as mn

logger = logging.getLogger("quantpulse.trends")

TTL_S = 30 * 60
WINDOW_DAYS = 7
EXTRA_QUERIES: Dict[str, str] = {
    "Emiten": '"saham" emiten OR "rekomendasi saham" OR "saham pilihan" OR "saham" melonjak OR "saham" anjlok',
}


@dataclass(frozen=True)
class Theme:
    key: str
    label: str
    keywords: Tuple[str, ...]          # huruf kecil; kata pendek (≤4) dicocokkan utuh
    sector: str                        # sektor yang umumnya terdampak
    tickers: Tuple[str, ...]           # kode IDX tanpa .JK (atau koin untuk crypto)
    note: str = ""                     # arah dampak yang umum (pengetahuan pasar, bukan uji)


THEMES: Tuple[Theme, ...] = (
    Theme("MSCI", "Indeks global (MSCI/FTSE)", ("msci", "ftse", "rebalancing", "rebalance", "index freeze",
          "standalone", "frontier market", "emerging market", "bobot indeks"),
          "Big cap berbobot indeks & bank", ("BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "AMMN", "BREN"),
          "Penurunan status/bobot biasanya memicu jual asing di big cap; kenaikan sebaliknya."),
    Theme("RATE", "Suku bunga (BI / The Fed)", ("bi-rate", "bi rate", "suku bunga", "the fed", "fomc",
          "pemangkasan bunga", "kenaikan bunga"),
          "Bank, properti, sektor berutang", ("BBRI", "BMRI", "BBNI", "BBTN", "BSDE", "CTRA", "PWON", "SMRA"),
          "Bunga turun umumnya positif untuk properti & bank; naik sebaliknya."),
    Theme("RUPIAH", "Rupiah & dolar", ("rupiah", "kurs", "dolar as", "usd/idr"),
          "Importir bahan baku vs eksportir komoditas", ("ICBP", "INDF", "KLBF", "UNVR", "ADRO", "PTBA"),
          "Rupiah melemah menekan importir (konsumer, farmasi), menguntungkan eksportir komoditas."),
    Theme("FOREIGN", "Aliran dana asing", ("asing", "net sell", "net buy", "jual bersih", "beli bersih",
          "foreign flow"),
          "Big cap likuid", ("BBCA", "BBRI", "BMRI", "TLKM", "ASII"),
          "Jual/beli bersih asing berulang menggerakkan big cap."),
    Theme("REGULATOR", "Regulasi & tata kelola bursa", ("ojk", "manipulasi", "transparansi", "free float",
          "short selling", "suspensi", "delisting", "unusual market", "uma", "auto reject", "goreng"),
          "Seluruh pasar; saham lapis kedua/ketiga", (),
          "Pengetatan aturan biasanya menekan saham kecil yang volatil."),
    Theme("COAL", "Batu bara", ("batu bara", "batubara", "coal", "hba"),
          "Tambang batu bara", ("ADRO", "AADI", "PTBA", "ITMG", "BUMI", "INDY", "HRUM", "DOID"),
          "Harga batu bara naik → emiten batu bara diuntungkan."),
    Theme("NICKEL", "Nikel & hilirisasi", ("nikel", "nickel", "smelter", "hilirisasi", "baterai"),
          "Nikel & mineral", ("ANTM", "INCO", "MBMA", "NCKL", "MDKA", "TINS"),
          "Harga nikel & kebijakan hilirisasi menggerakkan emiten nikel."),
    Theme("GOLD", "Emas", ("emas", "gold"),
          "Tambang emas", ("ANTM", "MDKA", "BRMS", "PSAB", "AMMN"),
          "Harga emas naik → tambang emas diuntungkan."),
    Theme("OIL", "Minyak & gas", ("minyak", "migas", "crude", "opec", "brent", "gas bumi", "lng"),
          "Migas & distribusi energi", ("MEDC", "PGAS", "AKRA", "ELSA", "ENRG", "RAJA"),
          "Harga minyak naik → hulu migas diuntungkan, pengguna energi tertekan."),
    Theme("CPO", "Sawit / CPO", ("cpo", "sawit", "crude palm"),
          "Perkebunan sawit", ("AALI", "LSIP", "DSNG", "TAPG"),
          "Harga CPO naik → emiten sawit diuntungkan."),
    Theme("PROPERTY", "Properti", ("properti", "kpr", "perumahan", "rumah subsidi"),
          "Properti", ("BSDE", "CTRA", "PWON", "SMRA", "PANI"), ""),
    Theme("CONSUMER", "Konsumsi & daya beli", ("daya beli", "konsumsi", "ritel", "penjualan eceran", "inflasi"),
          "Konsumer & ritel", ("AMRT", "MIDI", "MAPI", "ACES", "ICBP", "INDF", "UNVR", "MYOR"), ""),
    Theme("TELCO", "Telko & data center", ("telko", "telekomunikasi", "data center", "pusat data", "5g",
          "menara"), "Telko & menara", ("TLKM", "ISAT", "EXCL", "MTEL", "TOWR", "TBIG"), ""),
    Theme("AUTO", "Otomotif", ("otomotif", "mobil", "motor listrik", "kendaraan listrik", "ev"),
          "Otomotif & komponen", ("ASII", "AUTO", "SMSM"), ""),
    Theme("INFRA", "Infrastruktur & konstruksi", ("infrastruktur", "konstruksi", "jalan tol", "bumn karya"),
          "Konstruksi & tol", ("JSMR", "PTPP", "ADHI", "SMGR", "INTP"), ""),
    Theme("TRADE", "Tarif & perdagangan global", ("tarif", "perang dagang", "bea masuk", "ekspor", "impor"),
          "Eksportir & manufaktur", ("INKP", "TKIM", "ASII"), ""),
    Theme("IPO", "IPO & aksi korporasi", ("ipo", "right issue", "rights issue", "hmetd", "buyback",
          "tender offer", "akuisisi", "merger", "private placement", "stock split"),
          "Emiten yang disebut", (), "Buyback di IDX historis rata-rata tertinggal −2,1% (event study)."),
    Theme("CRYPTO", "Crypto", ("bitcoin", "btc", "ethereum", "kripto", "crypto", "etf bitcoin", "altcoin"),
          "Aset kripto", ("BTC", "ETH", "SOL"), ""),
)

# Nama perusahaan / singkatan populer → kode
ALIASES: Dict[str, str] = {
    "bank central asia": "BBCA", "bca": "BBCA", "bank rakyat indonesia": "BBRI", "bri": "BBRI",
    "bank mandiri": "BMRI", "bni": "BBNI", "btn": "BBTN", "telkom": "TLKM",
    "astra international": "ASII", "astra": "ASII", "antam": "ANTM", "aneka tambang": "ANTM", "adaro": "ADRO",
    "alamtri": "ADRO", "bukit asam": "PTBA", "vale indonesia": "INCO", "medco": "MEDC", "pgn": "PGAS",
    "indofood": "INDF", "unilever": "UNVR", "kalbe": "KLBF", "amman": "AMMN", "merdeka copper": "MDKA",
    "goto": "GOTO", "bumi resources": "BUMI", "barito": "BRPT", "chandra asri": "TPIA", "indosat": "ISAT",
    "xl axiata": "EXCL", "xlsmart": "EXCL", "jasa marga": "JSMR", "semen indonesia": "SMGR", "united tractors": "UNTR",
    "harum energy": "HRUM", "indo tambangraya": "ITMG", "sumarecon": "SMRA", "ciputra": "CTRA",
    "alfamart": "AMRT", "mitra adiperkasa": "MAPI", "bank syariah indonesia": "BRIS", "bsi": "BRIS",
    "barito renewables": "BREN", "petrosea": "PTRO", "timah": "TINS",
}

POS_WORDS = ("naik", "menguat", "melonjak", "melesat", "rekor", "untung", "laba naik", "tumbuh", "reli", "rally",
             "borong", "net buy", "beli bersih", "positif", "optimis", "upgrade", "terbang", "cuan", "rebound",
             "menghijau", "dividen")
NEG_WORDS = ("turun", "melemah", "anjlok", "ambruk", "jatuh", "rugi", "merosot", "net sell", "jual bersih",
             "tekanan", "tertekan", "ancam", "waspada", "freeze", "beku", "suspensi", "gagal", "negatif",
             "downgrade", "koreksi", "memerah", "terjun", "krisis", "pesimis", "keluar dari", "aksi jual",
             "gencar jual", "lepas saham", "buang saham")


def _kw_regex(words: Sequence[str]) -> re.Pattern:
    parts = [r"\b" + re.escape(w) + (r"\b" if len(w) <= 4 else "") for w in words]
    return re.compile("|".join(parts), re.I)


_THEME_RX = {t.key: _kw_regex(t.keywords) for t in THEMES}
_POS_RX, _NEG_RX = _kw_regex(POS_WORDS), _kw_regex(NEG_WORDS)
_ALIAS_RX = [(re.compile(r"\b" + re.escape(a) + r"\b", re.I), c) for a, c in
             sorted(ALIASES.items(), key=lambda kv: -len(kv[0]))]
_CODE_RX = re.compile(r"\b[A-Z]{4}\b")


def tone(title: str) -> int:
    """+1 positif, −1 negatif, 0 netral/campuran (hitungan kata di judul)."""
    p, n = len(_POS_RX.findall(title)), len(_NEG_RX.findall(title))
    return (p > n) - (n > p)


def tickers_in(title: str, universe: Sequence[str]) -> List[str]:
    uni = set(universe)
    found = [c for c in _CODE_RX.findall(title) if c in uni]
    for rx, code in _ALIAS_RX:
        if rx.search(title) and code not in found:
            found.append(code)
    return found


@dataclass
class ThemeTrend:
    key: str
    label: str
    sector: str
    tickers: Tuple[str, ...]
    note: str
    n_recent: int
    n_prev: Optional[int]
    pos: int
    neg: int
    headlines: List[mn.NewsItem] = field(default_factory=list)

    @property
    def change_pct(self) -> Optional[float]:
        if self.n_prev is None or self.n_prev == 0:
            return None
        return (self.n_recent / self.n_prev - 1) * 100

    @property
    def tone_label(self) -> str:
        tot = self.pos + self.neg
        if tot < 2:
            return "netral"
        share = self.pos / tot
        return "cenderung positif" if share >= 0.65 else ("cenderung negatif" if share <= 0.35 else "campuran")


@dataclass
class TickerTrend:
    code: str
    n_recent: int
    n_prev: int
    pos: int
    neg: int
    headlines: List[mn.NewsItem] = field(default_factory=list)


@dataclass
class TrendReport:
    themes: List[ThemeTrend]
    tickers: List[TickerTrend]
    n_recent: int
    n_prev: int
    status: str                       # LIVE / PARTIAL / UNAVAILABLE
    errors: Dict[str, str] = field(default_factory=dict)
    fetched: Optional[str] = None
    prev_available: bool = True


_mem: Dict[str, Tuple[float, TrendReport]] = {}
_lock = threading.Lock()


def _fetch_window(queries: Dict[str, str], suffix: str, limit: int) -> Tuple[List[mn.NewsItem], Dict[str, str]]:
    items: List[mn.NewsItem] = []
    errors: Dict[str, str] = {}
    for cat, q in queries.items():
        url = mn.GN_URL.format(q=mn.urllib.parse.quote(f"({q}) {suffix}"))
        try:
            items.extend(mn.parse_rss(mn._get(url), cat))
        except Exception as exc:
            errors[cat] = f"{type(exc).__name__}: {str(exc)[:100]}"
    return mn._dedupe_sort(items, 3650, limit), errors


def analyze(recent: Sequence[mn.NewsItem], prev: Optional[Sequence[mn.NewsItem]],
            universe: Sequence[str]) -> Tuple[List[ThemeTrend], List[TickerTrend]]:
    """Inti analisis (dipakai juga oleh tes)."""
    themes: List[ThemeTrend] = []
    for t in THEMES:
        rx = _THEME_RX[t.key]
        hits = [n for n in recent if rx.search(n.title)]
        n_prev = sum(1 for n in prev if rx.search(n.title)) if prev is not None else None
        tones = [tone(n.title) for n in hits]
        themes.append(ThemeTrend(t.key, t.label, t.sector, t.tickers, t.note, len(hits), n_prev,
                                 tones.count(1), tones.count(-1), hits[:5]))
    themes.sort(key=lambda x: (x.n_recent, x.change_pct or 0), reverse=True)

    by_code: Dict[str, TickerTrend] = {}
    for n in recent:
        for c in tickers_in(n.title, universe):
            tt = by_code.setdefault(c, TickerTrend(c, 0, 0, 0, 0))
            tt.n_recent += 1
            s = tone(n.title)
            tt.pos += s > 0
            tt.neg += s < 0
            if len(tt.headlines) < 4:
                tt.headlines.append(n)
    for n in prev or []:
        for c in tickers_in(n.title, universe):
            if c in by_code:
                by_code[c].n_prev += 1
    tickers = sorted(by_code.values(), key=lambda x: (x.n_recent, x.n_recent - x.n_prev), reverse=True)
    return themes, tickers


def get_trends(universe: Optional[Sequence[str]] = None, force: bool = False,
               today: Optional[date] = None) -> TrendReport:
    """Tren 7 hari vs 7 hari sebelumnya. Cache 30 menit. Tidak raise."""
    key = "trends"
    now = time.time()
    with _lock:
        hit = _mem.get(key)
        if hit and hit[0] > now and not force:
            return hit[1]
    if universe is None:
        try:
            from backtest_engine import LARGE_UNIVERSE
            universe = [t[:-3] for t in LARGE_UNIVERSE.get("IDX", [])]
        except Exception:
            universe = []
    today = today or datetime.now(timezone.utc).date()
    queries = {**mn.MARKET_QUERIES, **EXTRA_QUERIES}
    recent, err1 = _fetch_window(queries, f"when:{WINDOW_DAYS}d", 400)
    a, b = today - timedelta(days=2 * WINDOW_DAYS), today - timedelta(days=WINDOW_DAYS)
    prev, err2 = _fetch_window(queries, f"after:{a.isoformat()} before:{b.isoformat()}", 400)
    cutoff = (datetime.now(timezone.utc) - timedelta(days=WINDOW_DAYS)).isoformat()
    recent = [n for n in recent if not n.published or n.published >= cutoff]
    prev_ok = len(prev) >= 10
    themes, tickers = analyze(recent, prev if prev_ok else None, universe)
    errors = {**{f"7h·{k}": v for k, v in err1.items()}, **{f"lalu·{k}": v for k, v in err2.items()}}
    status = "LIVE" if recent and not errors else ("PARTIAL" if recent else "UNAVAILABLE")
    rep = TrendReport(themes, tickers, len(recent), len(prev), status, errors,
                      datetime.now(timezone.utc).isoformat(timespec="minutes"), prev_ok)
    with _lock:
        _mem[key] = (now + (TTL_S if recent else 120), rep)
    return rep


def clear_cache() -> None:
    with _lock:
        _mem.clear()


__all__ = ["get_trends", "analyze", "tone", "tickers_in", "THEMES", "TrendReport", "ThemeTrend", "TickerTrend",
           "clear_cache"]


if __name__ == "__main__":
    r = get_trends(force=True)
    print(f"Status {r.status} · 7 hari: {r.n_recent} berita · 7 hari sebelumnya: {r.n_prev} · gagal: {r.errors or '-'}")
    print("\nTEMA TERAMAI")
    for t in r.themes[:10]:
        if not t.n_recent:
            continue
        ch = f"{t.change_pct:+.0f}%" if t.change_pct is not None else "baru" if t.n_prev == 0 else "?"
        print(f"  {t.label:32s} {t.n_recent:3d} berita ({ch:>6s}) · nada {t.tone_label:17s} · {', '.join(t.tickers[:6])}")
    print("\nSAHAM PALING DISEBUT")
    for k in r.tickers[:12]:
        print(f"  {k.code:5s} {k.n_recent:2d}× (minggu lalu {k.n_prev}) +{k.pos}/−{k.neg} · {k.headlines[0].title[:90]}")
