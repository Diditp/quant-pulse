"""
app.py
======

QuantPulse — analisa Saham IDX, Crypto, Forex & emas.

Jalankan:
    python -m streamlit run app.py

Halaman (sidebar, per pasar → per tujuan; tiap halaman punya baris "Untuk apa:" + status uji):
    (atas)       : Ringkasan · Watchlist · Detail aset
    Saham IDX    : Swing teruji · Investasi / fundamental · Radar saham kecil · IPO
    Crypto       : Swing & hold 60 hari · Bedah koin · Radar crypto
    Forex & emas : Main berita · Swing konteks · Panel emas CME
    Alat         : Kalkulator lot · Kalender & bank sentral · Berita · Belajar
    Lab          : latih ulang & uji model (hanya bila diaktifkan di sidebar)
"""

from __future__ import annotations

import html
import json
import re
from types import SimpleNamespace
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# set_page_config WAJIB menjadi pemanggilan Streamlit pertama
st.set_page_config(
    page_title="QuantPulse",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="auto",
)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from macro_sentiment_fetcher import (
        IDX_COMMODITY_MAP,
        AssetClass,
        DataStatus,
        MetricResult,
        clear_all_caches,
        detect_asset_class,
        get_macro_snapshot,
        normalize_ticker,
    )
    from backtest_engine import (
        DEFAULT_HORIZON,
        EXTENDED_UNIVERSE,
        LARGE_UNIVERSE,
        load_history,
    )
    from score_model import TARGET_IC, ScoreModelReport, run_score_model
    import score_model as sm
    import catalyst_engine as ce
    import cb_engine as cbe
    import fundamental_engine as fe
    import timing_lab as tlab
    import regime_lab as rlab
    import technical_engine as te
    import market_news as mnews
    import news_trends as ntr
    import ipo_engine as ipo
    from ui_theme import TOKENS as THEME_TOKENS, inject_css, page_header, purpose, section
    import confluence as cf
    import decision as dc
    import learn_page
    import learn_content
    import fin_report
    import edge_lab
    import research
    import gold_cme
    import radar
    import position_sizing as ps
    import stock_report as srp
    import market_report as mrp
    import crypto_onchain as co
    import idx_flow
    import insider_feed as insider
    from forex_news_engine import (
        DISPLAY_TIMEZONES,
        MAJOR_CURRENCIES,
        EventImpact,
        FeedStatus,
        ImpactBasis,
        NewsRadar,
        build_news_radar,
        classify_event as fne_classify,
        pair_news_signal,
        signal_strength,
    )
    from technical_engine import (
        ENGINE_VERSION,
        PRESET_UNIVERSE,
        TIMEFRAMES,
        AnalysisResult,
        EngineConfig,
        QuantEngine,
        get_preset_universe,
    )
except ImportError as _exc:  # pragma: no cover - ditampilkan di UI
    st.error(
        f"**Gagal memuat modul QuantPulse:** `{_exc}`\n\n"
        "Pastikan seluruh modul QuantPulse (`macro_sentiment_fetcher.py`, `technical_engine.py`, `backtest_engine.py`, `score_model.py`, `forex_news_engine.py`) berada di folder yang sama "
        "dengan `app.py`, lalu jalankan `pip install -r requirements.txt`."
    )
    st.stop()


# =============================================================================
# KONSTANTA UI & DESIGN TOKENS (Executive Dark)
# =============================================================================

APP_NAME = "QuantPulse"
ASSETS = Path(__file__).resolve().parent / "assets"
WITA = timezone(timedelta(hours=8))
SCREEN_TTL_SECONDS = 15 * 60
DEFAULT_TIMEFRAME = "1d"
TOKENS = THEME_TOKENS

CATEGORY_TABS: List[Tuple[str, str]] = [
    ("IDX", "Saham IDX"),
    ("CRYPTO", "Crypto"),
    ("FOREX", "Forex"),
    ("ALL", "Semua"),
]

SIGNAL_ICON = {
    "STRONG BUY": "🟢",
    "BUY": "🟩",
    "SELL": "🟥",
    "STRONG SELL": "🔴",
    "NEUTRAL": "⬜",
}

PRESET_SECTORS: Dict[str, str] = {
    # IDX
    "BBCA": "Banking", "BBRI": "Banking", "BMRI": "Banking", "BBNI": "Banking",
    "TLKM": "Telecom", "ASII": "Conglomerate", "AMMN": "Copper-Gold Mining",
    "BREN": "Renewable Energy", "ICBP": "Consumer Staples", "UNVR": "Consumer Staples",
    "ADRO": "Coal Mining", "PTBA": "Coal Mining", "ITMG": "Coal Mining",
    "ANTM": "Gold & Nickel Mining", "MDKA": "Gold Mining", "INCO": "Nickel Mining",
    "PGAS": "Oil & Gas", "MEDC": "Oil & Gas", "GOTO": "Technology", "CPIN": "Poultry",
    # Crypto
    "BTC": "Store of Value", "ETH": "Smart Contract L1", "SOL": "Smart Contract L1",
    "BNB": "Exchange Token", "XRP": "Payments", "DOGE": "Meme", "ADA": "Smart Contract L1",
    "AVAX": "Smart Contract L1", "LINK": "Oracle", "DOT": "Interoperability",
    "LTC": "Payments", "SUI": "Smart Contract L1",
}

COMMODITY_SECTOR = {
    "COAL": "Coal Mining", "OIL": "Oil & Gas", "GOLD": "Gold Mining",
    "COPPER": "Copper Mining", "NICKEL": "Nickel Mining",
}


# =============================================================================
# STYLING
# =============================================================================

# =============================================================================
# HELPER FORMAT
# =============================================================================

def esc(x: Any) -> str:
    return html.escape(str(x), quote=True)


# Penjelasan istilah — dipakai sebagai tooltip (ⓘ, arahkan mouse) di seluruh aplikasi
GLOSSARY: Dict[str, str] = {
    "Konfluensi": "Berapa banyak faktor dari 4 pilar (kondisi pasar, makro & aliran dana, teknikal, katalis & berita) "
                  "yang searah dengan arah yang dinilai. 100 = semua faktor berarah mendukung. Alat belajar & "
                  "pemeriksaan. Saham IDX & Crypto: lolos uji awal (Konfluensi Lab) — konfirmasi Jan 2027; Forex: belum "
                  "teruji. Faktor bertanda 'info' tidak masuk skor (tidak bisa diuji).",
    "Keputusan": "Satu-satunya dasar beli, sama di semua halaman. Saham IDX & Crypto: dari Skor Kekuatan (teruji) — "
                 "✅ Kandidat Q4/Q5, ⬜ Bukan prioritas Q2/Q3, ⚠️ Hindari Q1. Konfluensi = pemecah seri di antara "
                 "kandidat. Analisa 6 langkah = alasan & risiko (grade A–E), tidak mengubah keputusan.",
    "Grade alasan": "Kualitas alasan dari Analisa 6 langkah (insider, katalis, institusi/asing, fundamental, risiko): "
                    "A ≥75 · B 60–74 · C 45–59 · D 30–44 · E <30. Bobotnya penilaian, BELUM teruji — dipakai untuk "
                    "memahami saham & memantau risiko, bukan untuk memutuskan beli.",
    "Skor Kekuatan": "Peringkat 0–100 dari model yang LOLOS uji di data yang belum pernah dilihatnya. 100 = paling "
                     "diunggulkan untuk 20 hari bursa ke depan dibanding aset lain di daftarnya. Ini peringkat relatif, "
                     "bukan ramalan harga pasti naik.",
    "Peringkat": "Urutan dari seluruh daftar model (mis. 8 dari 104). Q5 = 20% teratas, Q4 = 20% berikutnya, "
                 "Q3 tengah, Q2 kurang, Q1 = 20% terbawah.",
    "Status": "Kesimpulan untuk Saham IDX & Crypto (hanya beli/long): ✅ Kandidat = Q4/Q5 boleh dibeli · "
              "⬜ Bukan prioritas = Q2/Q3 lewati dulu · ⚠️ Hindari = Q1.",
    "Posisi vs EMA200": "EMA200 = rata-rata harga ±200 hari (tren jangka panjang). Di bawahnya tidak terbukti merugikan "
                        "untuk saham Q4/Q5, tapi sedikit lebih lemah → lot ±½.",
    "Volume vs rata-rata 20": "Volume hari terakhir dibagi rata-rata 20 hari. ≥1,5× = spike (ramai). Hanya info.",
    "Harga terakhir": "Harga penutupan candle terakhir yang sudah selesai (IDX dari Yahoo, tertunda ±10–15 menit).",
    "Suasana pasar global": "Gabungan VIX, Fear & Greed dan DXY. Berani (risk-on) = investor mau ambil risiko; "
                            "Waspada (risk-off) = cenderung menghindari risiko → kecilkan ukuran posisi.",
    "USD/IDR": "Kurs dolar terhadap rupiah. Naik = rupiah melemah (biasanya kurang baik untuk saham IDX). Panah = arah angka; warna = dampak (hijau baik, merah buruk untuk saham).",
    "Indeks dolar (DXY)": "Kekuatan dolar AS terhadap mata uang utama. DXY menguat sering menekan rupiah & aset berisiko. Panah = arah angka; warna = dampak (hijau baik, merah buruk untuk saham).",
    "VIX · gejolak pasar": "Indeks 'ketakutan' pasar saham AS. Di atas ±20 = pasar gelisah; di bawah ±15 = tenang. Panah = arah angka; warna = dampak (hijau baik, merah buruk untuk saham).",
    "Fear & Greed crypto": "0–100. Di bawah 25 = sangat takut (sering dekat dasar); di atas 75 = sangat serakah.",
    "Dominasi BTC": "Porsi nilai pasar Bitcoin dari seluruh crypto. Naik = uang ke BTC (altcoin cenderung tertinggal).",
    "Entry": "Harga penutupan terakhir sebagai acuan. Beli di open besok, lalu hitung ulang SL dari harga beli sebenarnya.",
    "Stop Loss": "Jual bila harga menyentuh level ini untuk membatasi rugi. Saham IDX: harga beli − 1,5×ATR; "
                 "crypto: − 3×ATR. Pasang sebagai auto order di broker.",
    "Support terdekat": "Level bawah tempat harga pernah berbalik naik (swing low). Info, bukan syarat beli.",
    "Resistance terdekat": "Level atas tempat harga pernah tertahan (swing high). Info, bukan target jual.",
    "ARA": "Auto Reject Atas: batas kenaikan harian BEI (35% untuk harga ≤ Rp200, 25% s.d. Rp5.000, 20% di atasnya). "
           "Saham 'kena ARA' = ditutup di batas itu, biasanya karena antrean beli menumpuk.",
    "Book building": "Masa penawaran awal dengan rentang harga; minat investor menentukan harga final.",
    "Free float": "Porsi saham yang dijual ke publik saat IPO. Makin kecil, makin sedikit barang beredar.",
    "Underwriter": "Penjamin emisi (sekuritas) yang memasarkan IPO. Underwriter utama = nama pertama.",
    "Waran": "Hak membeli saham baru di harga exercise; sering jadi 'pemanis' IPO.",
    "ATR": "Average True Range: rata-rata jarak gerak harga harian 14 hari. Dipakai menghitung jarak stop loss.",
}


def tip(key_or_text: str) -> str:
    """Ikon ⓘ dengan tooltip bawaan browser (hover / tekan lama di HP)."""
    text = GLOSSARY.get(key_or_text, key_or_text)
    return f'<span class="qp-tip" title="{esc(text)}">ⓘ</span>'


def friendly_error(err: Any) -> str:
    """Ringkas pesan error teknis jadi kalimat pendek; teks asli tetap tersedia di tooltip."""
    t = str(err or "").lower()
    if not t:
        return "sumber tidak merespons"
    if "403" in t or "forbidden" in t:
        return "akses ditolak server (403)"
    if "timed out" in t or "timeout" in t:
        return "waktu tunggu habis"
    if "429" in t or "too many" in t:
        return "terlalu banyak permintaan — coba lagi nanti"
    if "resolve" in t or "name or service" in t or "getaddrinfo" in t:
        return "alamat server tidak ditemukan (cek internet / DNS)"
    if "connection" in t or "connect" in t:
        return "tidak bisa tersambung ke server"
    return str(err)[:80]


def is_num(x: Any) -> bool:
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fmt_price(v: Any, asset_class: Optional[str] = None) -> str:
    """Harga: Saham IDX dalam rupiah bulat (fraksi harga BEI tidak mengenal desimal); lainnya presisi adaptif."""
    if not is_num(v):
        return "—"
    v = float(v)
    if asset_class == "IDX":
        return f"{v:,.0f}"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.2f}"
    if a >= 10:
        return f"{v:,.3f}"
    if a >= 1:
        return f"{v:,.4f}"
    return f"{v:,.6f}"


def fmt_signed(v: Any, suffix: str = "%", digits: int = 2) -> str:
    if not is_num(v):
        return "—"
    return f"{float(v):+.{digits}f}{suffix}"


def now_wita() -> str:
    return datetime.now(WITA).strftime("%d %b %Y · %H:%M:%S WITA")


def score_color(score: float) -> str:
    if score >= 80:
        return TOKENS["good"]
    if score >= 65:
        return "#4f9f3a"
    if score >= 50:
        return TOKENS["warn"]
    return TOKENS["crit"]


def signal_badge_class(signal: str) -> str:
    s = signal.upper()
    if s.startswith("WAIT"):
        return "qp-badge-warn"
    if "BUY" in s:
        return "qp-badge-good"
    if "SELL" in s:
        return "qp-badge-crit"
    return "qp-badge-neutral"


# Label tampilan yang jujur: skor SOP belum tervalidasi backtest -> "bias setup", bukan sinyal entry
SIGNAL_DISPLAY = {
    "STRONG BUY": "🟢 Bullish Kuat",
    "BUY": "🟩 Bullish",
    "SELL": "🟥 Bearish",
    "STRONG SELL": "🔴 Bearish Kuat",
    "WAIT (BUY SETUP)": "🟨 Bullish · tunggu volume",
    "WAIT (SELL SETUP)": "🟨 Bearish · tunggu volume",
    "WAIT (NO EDGE)": "🟨 Tanpa edge historis",
    "NEUTRAL": "⬜ Netral",
}


def asset_status(r: AnalysisResult, sc: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    """(label, badge class) untuk kolom/badge Status.

    Saham IDX & Crypto (long saja, Skor Kekuatan teruji): status dari peringkat (EMA200 hanya keterangan);
    label Bullish/Netral (Skor Setup, belum terbukti) tidak dipakai. Forex: bias setup lama.
    """
    if r.asset_class not in (AssetClass.IDX.value, AssetClass.CRYPTO.value) or research_on():
        return signal_label(r.signal), signal_badge_class(r.signal)
    d = dc.decide(r.asset_class, sc, below_ema200=_below_ema200(r))     # satu sumber label (decision.py)
    return d.label, d.badge_class


def _below_ema200(r: AnalysisResult) -> bool:
    """Close di bawah EMA200 — hanya keterangan (uji EMA200: tidak terbukti merugikan), bukan larangan beli."""
    try:
        c, e = float(r.snapshot.get("close")), float(r.snapshot.get("ema200"))
        return np.isfinite(c) and np.isfinite(e) and c < e
    except Exception:
        return False


def research_on() -> bool:
    return bool(st.session_state.get("research_mode", False))


def signal_label(signal: str) -> str:
    s = (signal or "N/A").upper()
    if s in SIGNAL_DISPLAY:
        return SIGNAL_DISPLAY[s]
    if s.startswith("WAIT"):
        return f"🟨 {s.title()}"
    return f"{SIGNAL_ICON.get(s, '⬜')} {s.title()}"


def status_tag(status: Any) -> str:
    val = getattr(status, "value", status) or ""
    if val == DataStatus.FALLBACK.value:
        return '<span class="qp-tag qp-tag-fallback" title="Sumber gagal — nilai netral">cadangan</span>'
    if val == DataStatus.PROXY.value:
        return '<span class="qp-tag qp-tag-proxy" title="Perkiraan dari data turunan">perkiraan</span>'
    if val == DataStatus.NOT_APPLICABLE.value:
        return '<span class="qp-tag">N/A</span>'
    return ""                                   # LIVE = normal → tanpa label (mengurangi kebisingan)


def sector_of(ticker: str, asset_class: str) -> str:
    info = normalize_ticker(ticker)
    if asset_class == AssetClass.IDX.value:
        code = info.code or ""
        if code in PRESET_SECTORS:
            return PRESET_SECTORS[code]
        commodity = IDX_COMMODITY_MAP.get(code)
        return COMMODITY_SECTOR.get(commodity, "Saham IDX") if commodity else "Saham IDX"
    if asset_class == AssetClass.CRYPTO.value:
        return PRESET_SECTORS.get((info.base or "").upper(), "Crypto Asset")
    if asset_class == AssetClass.FOREX.value:
        base, quote = (info.base or ""), (info.quote or "")
        if base in ("XAU", "XAG"):
            return "Precious Metal"
        return "Major Pair" if "USD" in (base, quote) else "Cross Pair"
    return "Unknown"


# =============================================================================
# STATE & DATA LAYER (cached)
# =============================================================================

def init_state() -> None:
    defaults = {
        "nonce": 0,
        "inspect": None,            # {"ticker": str, "origin": "custom"|"screener"}
        "table_sel": {},            # last handled selection per table
        "screen_key": None,
        "screen_results": [],
        "screen_ts": 0.0,
        "last_refresh": now_wita(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_resource(show_spinner=False)
def get_engine(enforce_volume_trigger: bool, redistribute_fallback: bool, require_edge: bool = False) -> QuantEngine:
    return QuantEngine(EngineConfig(enforce_volume_trigger=enforce_volume_trigger,
                                    redistribute_fallback=redistribute_fallback))


@st.cache_data(ttl=300, show_spinner=False)
def cached_macro_snapshot(nonce: int) -> Dict[str, MetricResult]:
    return get_macro_snapshot()


@st.cache_data(ttl=900, show_spinner=False)
def cached_news_radar(include_medium: bool, nonce: int) -> NewsRadar:
    return build_news_radar(include_medium=include_medium)


@st.cache_data(ttl=90, show_spinner=False, max_entries=4)
def _cached_news_radar_fast(include_medium: bool, nonce: int, minute: int) -> NewsRadar:
    return build_news_radar(include_medium=include_medium)


RELEASE_WINDOW_MIN = 60     # banner "Mode rilis": 60 menit sebelum s.d. 60 menit sesudah


def get_news_radar(include_medium: bool = False) -> NewsRadar:
    """Radar berita; di sekitar jam rilis (±20 menit) diperbarui tiap menit agar angka aktual cepat masuk."""
    radar = cached_news_radar(include_medium, st.session_state.nonce)
    now = datetime.now(timezone.utc)
    near = any(i.event.time_utc and -20 <= (now - i.event.time_utc).total_seconds() / 60 <= 20
               and not i.event.actual_raw for i in radar.events)
    if near:
        return _cached_news_radar_fast(include_medium, st.session_state.nonce, int(time.time() // 60))
    return radar


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=4)
def cached_cb_snapshot(nonce: int, manual_stamp: str) -> Any:
    return cbe.get_central_bank_snapshot()


@st.cache_data(ttl=180, show_spinner=False, max_entries=64)
def cached_analyze(ticker: str, timeframe: str, enforce: bool, redistribute: bool, require_edge: bool,
                   nonce: int, engine_version: str = ENGINE_VERSION) -> AnalysisResult:
    return get_engine(enforce, redistribute, require_edge).analyze(ticker, timeframe)


@st.cache_resource(show_spinner=False)
def _shared_store() -> Dict[str, Any]:
    """Hasil berat yang dibagi antar-sesi/tab browser (reload halaman tidak menghitung ulang). Dikosongkan oleh Refresh."""
    return {}


def refresh_all_data() -> None:
    """Tombol Refresh: bersihkan cache modul (macro + OHLCV + berita) dan cache Streamlit."""
    clear_all_caches()
    try:
        import backtest_engine as _bt
        _bt.mark_history_refresh()          # cache disk histori harian: ambil data terbaru saat Refresh
    except Exception:
        pass
    mnews.clear_cache()
    ntr.clear_cache()
    ce.clear_cache()
    st.cache_data.clear()
    _shared_store().clear()
    st.session_state.nonce += 1
    st.session_state.screen_key = None
    st.session_state.last_refresh = now_wita()


def _is_current(r: Any) -> bool:
    """Objek dari versi engine sebelumnya (tersimpan di session_state sebelum update) dianggap kedaluwarsa."""
    return isinstance(r, AnalysisResult) and hasattr(r, "validated_setups")


def get_screen_results(timeframe: str, enforce: bool, redistribute: bool) -> List[AnalysisResult]:
    """Jalankan screener seluruh preset (sekali per timeframe/konfigurasi, TTL 15 menit)."""
    require_edge = bool(st.session_state.get("require_edge", False))
    key = (timeframe, enforce, redistribute, require_edge, st.session_state.nonce, ENGINE_VERSION)
    expired = time.time() - st.session_state.screen_ts > SCREEN_TTL_SECONDS
    cached = st.session_state.screen_results or []
    stale = any(not _is_current(r) for r in cached)
    if st.session_state.screen_key == key and not expired and cached and not stale:
        return cached
    shared_key = ("screen",) + key[:4] + (ENGINE_VERSION,)
    hit = _shared_store().get(shared_key)
    if hit and time.time() - hit[0] <= SCREEN_TTL_SECONDS and all(_is_current(r) for r in hit[1]):
        st.session_state.screen_key = key
        st.session_state.screen_results = hit[1]
        st.session_state.screen_ts = hit[0]
        return hit[1]

    universe = get_preset_universe("ALL")
    bar = st.progress(0.0, text=f"Menjalankan Quantitative Engine · {len(universe)} aset · TF {timeframe}")

    def _progress(done: int, total: int, ticker: str) -> None:
        bar.progress(done / total, text=f"Menganalisis {ticker} ({done}/{total})")

    try:
        results = get_engine(enforce, redistribute, require_edge).screen(universe, timeframe, max_workers=6,
                                                                         progress=_progress)
    except Exception as exc:  # engine.screen seharusnya tidak raise; safety net UI
        st.error(f"Screener gagal dijalankan: {exc}")
        results = []
    finally:
        bar.empty()

    st.session_state.screen_key = key
    st.session_state.screen_results = results
    st.session_state.screen_ts = time.time()
    if results:
        _shared_store()[shared_key] = (st.session_state.screen_ts, results)
    return results


def find_result(ticker: str, timeframe: str, enforce: bool, redistribute: bool) -> AnalysisResult:
    """Ambil hasil dari screener bila tersedia, jika tidak analisis on-demand."""
    for r in st.session_state.screen_results or []:
        if _is_current(r) and r.ticker == ticker and r.timeframe == timeframe:
            return r
    r = cached_analyze(ticker, timeframe, enforce, redistribute,
                       bool(st.session_state.get("require_edge", False)), st.session_state.nonce, ENGINE_VERSION)
    if not _is_current(r):  # cache st.cache_data dari versi lama
        st.cache_data.clear()
        r = cached_analyze(ticker, timeframe, enforce, redistribute,
                           bool(st.session_state.get("require_edge", False)), st.session_state.nonce, ENGINE_VERSION)
    return r


# =============================================================================
# HEADER & COMMAND BAR
# =============================================================================

def _delta_html(value: Any, suffix: str = "%", invert: bool = False, digits: int = 2) -> str:
    if not is_num(value):
        return ""
    v = float(value)
    good = (v < 0) if invert else (v > 0)
    cls = "qp-delta-flat" if abs(v) < 1e-9 else ("qp-delta-up" if good else "qp-delta-down")
    arrow = "▲" if v > 0 else "▼" if v < 0 else "■"
    return f'<span class="{cls}">{arrow} {abs(v):.{digits}f}{esc(suffix)}</span>'


def metric_card(label: str, value: str, sub: str, m: MetricResult) -> str:
    return f"""
<div class="qp-card">
  <div class="qp-card-label"><span>{esc(label)}{tip(label) if label in GLOSSARY else ""}</span>{status_tag(m.status)}</div>
  <div class="qp-card-value">{esc(value)}</div>
  <div class="qp-card-sub">{sub}</div>
</div>"""


def render_command_bar(snap: Dict[str, MetricResult]) -> None:

    dxy, btcd, fng = snap["dxy"], snap["btc_dominance"], snap["fear_greed"]
    idr, vix, risk = snap["usdidr"], snap["vix"], snap["risk_status"]

    # Panah = arah angka; warna = dampak bagi aset Indonesia/risiko (hijau baik, merah buruk)
    dxy_sub = (f"{_delta_html(dxy.details.get('change_1d_pct'), invert=True)} 1 hari · "
               + ("Dolar kuat (di atas EMA50)" if dxy.details.get("above_ema50") else "Dolar lemah (di bawah EMA50)"))
    btcd_trend = btcd.details.get("trend", "FLAT")
    btcd_sub = (f"{_delta_html(btcd.details.get('change_24h_pp'), suffix=' pp', digits=2)} 24 jam · "
                + {"RISING": "BTC lebih unggul dari altcoin", "FALLING": "Altcoin lebih unggul dari BTC"}
                .get(btcd_trend, "BTC & altcoin seimbang"))
    fng_raw = str(fng.details.get("classification") or fng.signal.replace("_", " ")).lower()
    fng_cls = {"extreme fear": "Sangat takut", "fear": "Takut", "neutral": "Netral", "greed": "Serakah",
               "extreme greed": "Sangat serakah"}.get(fng_raw, fng_raw.title())
    fng_sub = f"{esc(fng_cls)} · {_delta_html(fng.details.get('change'), suffix='', digits=0)} vs kemarin"
    idr_sub = (f"{_delta_html(idr.details.get('change_1d_pct'), invert=True)} 1 hari · "
               + {"IDR_WEAKENING": "Rupiah melemah (buruk untuk saham)",
                  "IDR_STRENGTHENING": "Rupiah menguat (baik untuk saham)"}.get(idr.signal, "Rupiah stabil"))
    vix_sub = (f"{_delta_html(vix.details.get('change_5d_pct'), invert=True)} 5 hari · "
               + {"LOW_VOL": "Pasar tenang", "HIGH_VOL": "Pasar tegang"}.get(vix.signal, "Normal"))

    cards = [
        ("USD/IDR", f"{idr.value:,.0f}" if is_num(idr.value) else "—", idr_sub, idr),
        ("Indeks dolar (DXY)", f"{dxy.value:,.2f}" if is_num(dxy.value) else "—", dxy_sub, dxy),
        ("VIX · gejolak pasar", f"{vix.value:.2f}" if is_num(vix.value) else "—", vix_sub, vix),
        ("Fear & Greed crypto", f"{fng.value:.0f}" if is_num(fng.value) else "—", fng_sub, fng),
        ("Dominasi BTC", f"{btcd.value:.2f}%" if is_num(btcd.value) else "—", btcd_sub, btcd),
    ]
    cells = "".join(metric_card(label, value, sub, m) for label, value, sub, m in cards)
    status = risk.signal
    icon = {"RISK-ON": "▲", "RISK-OFF": "▼"}.get(status, "◆")
    comps = risk.details.get("components", {}) or {}
    comp_names = {"vix": "VIX", "fear_greed": "F&G", "dxy": "DXY"}
    comp_txt = " · ".join(
        f"{esc(comp_names.get(k, k.upper()))} {'▲' if v > 0 else '▼' if v < 0 else '■'}" for k, v in comps.items()
    )
    color = {"RISK-ON": "var(--qp-good-text)", "RISK-OFF": "var(--qp-crit-text)"}.get(status, "var(--qp-warn)")
    word = {"RISK-ON": "Berani (risk-on)", "RISK-OFF": "Waspada (risk-off)"}.get(status, "Netral")
    cells = (f'<div class="qp-card qp-card-risk" style="border-left-color:{color}"><div class="qp-card-label">'
             f'<span>Suasana pasar global{tip("Suasana pasar global")}</span>{status_tag(risk.status)}</div>'
             f'<div class="qp-card-value" style="color:{color}">{icon} {esc(word)}</div>'
             f'<div class="qp-card-sub">{comp_txt or "input makro belum tersedia"}</div></div>') + cells
    st.markdown(f'<div class="qp-cards">{cells}</div>', unsafe_allow_html=True)

    fallbacks = [m.name for m in (dxy, btcd, fng, idr, vix) if m.is_fallback]
    if fallbacks:
        st.caption(f"⚠️ Sumber data tidak dapat diakses, memakai nilai fallback netral: {', '.join(fallbacks)}.")


# =============================================================================
# CONTROLS (CUSTOM SEARCH + SCREENER FILTER)
# =============================================================================

def current_timeframe() -> str:
    return st.session_state.get("qp_tf", DEFAULT_TIMEFRAME)


def render_search(key: str = "search") -> None:
    """Kotak pencarian ticker; hasil dibuka di halaman Detail aset."""
    with st.form(f"custom_search_{key}", clear_on_submit=False, border=False):
        f1, f2 = st.columns([4, 1], vertical_alignment="bottom")
        ticker = f1.text_input(
            "Cari saham / koin / pair",
            placeholder="contoh: TLKM.JK · SOL/USDT · EURUSD=X",
            help="IDX: kode + .JK · Crypto: BASE/USDT · Forex: PAIR=X atau BASE/QUOTE",
        )
        submitted = f2.form_submit_button("Analisis", type="primary", width="stretch",
                                          icon=":material/search:")
    if submitted:
        raw = (ticker or "").strip()
        if not raw:
            st.warning("Masukkan kode ticker terlebih dahulu.")
            return
        ac = detect_asset_class(raw)
        if ac == AssetClass.UNKNOWN:
            st.error(f"Ticker **{esc(raw)}** tidak dikenali. Gunakan format: `ANTM.JK` (IDX), "
                     "`SOL/USDT` (Crypto), atau `GBPUSD=X` (Forex).")
            return
        open_detail(raw.upper(), "custom")


def open_detail(ticker: str, origin: str) -> None:
    st.session_state.inspect = {"ticker": ticker, "origin": origin}
    page = PAGES.get("detail")
    if page is not None:
        st.switch_page(page)
    st.rerun()


def render_sidebar() -> Tuple[bool, bool]:
    """Bagian bawah sidebar (di bawah menu navigasi): pengaturan global yang berlaku di semua halaman."""
    with st.sidebar:
        st.markdown('<div class="qp-side-label">Pengaturan</div>', unsafe_allow_html=True)
        st.selectbox("Timeframe", TIMEFRAMES, index=TIMEFRAMES.index(DEFAULT_TIMEFRAME), key="qp_tf",
                     help="1d = swing ±20 hari (yang teruji). 15m/1h = intraday, 4h = swing pendek.")
        if st.button("Refresh data", width="stretch", icon=":material/refresh:",
                     help="Bersihkan seluruh cache & ambil data terbaru"):
            refresh_all_data()
            st.rerun()
        st.markdown(f'<div class="qp-side-meta">Diperbarui {esc(st.session_state.last_refresh)}</div>',
                    unsafe_allow_html=True)
        with st.expander("Panduan singkat", icon=":material/help:"):
            st.markdown(
                "1. Pilih menu sesuai tujuan — tiap halaman punya baris **Untuk apa** & label TERUJI / BELUM TERUJI.\n"
                "2. **Analisa & bandingkan**: ketik 1–6 kode → laporan 6 langkah + skor (75+ akumulasi, "
                "45–74 watchlist).\n"
                "3. Utamakan yang Skor Kekuatan **✅ Kandidat** (Q4/Q5) — satu-satunya yang teruji.\n"
                "4. Simpan ke **Watchlist**, cek lagi apakah sudah naik kelas.\n"
                "5. **Detail aset**: chart, rencana & kalkulator lot (rugi bila kena SL ±1% modal).\n"
                "6. Forex: **Main berita** saat rilis (teruji), **Swing konteks** untuk latar (belum teruji)."
            )
        with st.expander("Lab (pengembang)", icon=":material/science:"):
            st.toggle("Tampilkan menu Lab", value=False, key="research_mode",
                      help="Menu latih ulang & uji model. Tidak diperlukan untuk pemakaian harian.")
        st.caption("Bukan nasihat keuangan.")
    return True, False


# =============================================================================
# SCREENER TABLE
# =============================================================================

CATALYST_LEGEND = " · ".join(f"{c.icon} {c.label}" for c in ce.CATALYST_TYPES)


# Nama pendek katalis untuk sel tabel (ikon + teks agar langsung terbaca)
CATALYST_SHORT: Dict[str, str] = {
    "UMA": "UMA/Suspensi", "TENDER": "Tender offer", "TREASURY_SALE": "Jual saham buyback",
    "BUYBACK": "Buyback", "PRIVATE": "Private placement", "RIGHTS": "Right issue", "SPLIT": "Stock split",
    "MNA": "Akuisisi/merger", "INSIDER": "Insider", "DIVIDEND": "Dividen",
}


def catalyst_text(snap: Any) -> str:
    """'🔁 Buyback · 💰 Dividen' — unik per jenis, urutan kejadian terbaru dulu."""
    parts: List[str] = []
    for e in snap.events:
        item = f"{e.icon} {CATALYST_SHORT.get(e.type_key, e.label)}"
        if item not in parts:
            parts.append(item)
    return " · ".join(parts)


def catalyst_cell(snap: Any) -> str:
    if snap is None:
        return ""
    if snap.status == ce.FeedStatus.UNAVAILABLE:
        return "?"
    return catalyst_text(snap) or "—"


def load_screen_catalysts(results: List[AnalysisResult]) -> Dict[str, Any]:
    """Katalis BEI untuk saham IDX di hasil screener (cache modul 6 jam; tidak raise)."""
    idx = [r.ticker for r in results if r.ok and r.asset_class == AssetClass.IDX.value]
    if not idx:
        return {}
    try:
        with st.spinner("Memuat katalis BEI…"):
            return ce.get_catalysts_bulk(idx, days=30)
    except Exception as exc:  # safety net UI
        st.caption(f"Katalis tidak tersedia: {exc}")
        return {}


V2_CLASSES: Dict[str, Tuple[str, str]] = {      # kelas aset -> (label, kata benda)
    AssetClass.IDX.value: ("Saham IDX", "saham IDX"),
    AssetClass.CRYPTO.value: ("Crypto", "koin"),
}


def _v2_model_stamp(asset_class: str) -> Optional[str]:
    m = sm.get_saved_model(asset_class, "1d")
    return str(m.get("created")) if sm.model_is_active(m) else None


@st.cache_data(ttl=3600, show_spinner=False, max_entries=8)
def _cached_v2(asset_class: str, stamp: str, nonce: int) -> Optional[Any]:
    return sm.live_v2_scores(asset_class)


def load_small_live() -> Optional[Any]:
    """Skor Kekuatan model saham kecil (kunci IDXS, dari edge_lab SMALLQ bila LAYAK). None bila belum ada."""
    stamp = _v2_model_stamp("IDXS")
    if not stamp:
        return None
    try:
        with st.spinner("Menghitung Skor Kekuatan saham kecil…"):
            return _cached_v2("IDXS", stamp, st.session_state.nonce)
    except Exception:  # noqa: BLE001
        return None


def load_v2_live() -> Dict[str, Any]:
    """Skor Kekuatan terbaru per kelas aset yang modelnya LOLOS ({kelas: LiveV2}). Cache 1 jam; tidak raise."""
    out: Dict[str, Any] = {}
    for cls, (label, _noun) in V2_CLASSES.items():
        stamp = _v2_model_stamp(cls)
        if not stamp:
            continue
        try:
            with st.spinner(f"Menghitung Skor Kekuatan {label}…"):
                live = _cached_v2(cls, stamp, st.session_state.nonce)
            if live is not None:
                out[cls] = live
        except Exception as exc:  # safety net UI
            st.caption(f"Skor Kekuatan {label} tidak tersedia: {exc}")
    return out


def v2_score_of(v2: Dict[str, Any], r: AnalysisResult) -> Optional[Dict[str, Any]]:
    live = v2.get(r.asset_class)
    return live.scores.get(r.ticker) if live is not None else None


def v2_cell(sc: Optional[Dict[str, Any]]) -> str:
    if not sc:
        return ""
    flag = " ⚠️" if sc["quintile"] == 1 else (" ▲" if sc["quintile"] == 5 else "")
    return f"#{sc['rank']}/{sc['n']} · Q{sc['quintile']}{flag}"


def _pick_v2(r: AnalysisResult, v2: Dict[str, Any]) -> str:
    sc = v2_score_of(v2, r)
    if not sc:
        return ""
    cls = "qp-badge-good" if sc["quintile"] >= 4 else ("qp-badge-crit" if sc["quintile"] == 1 else "qp-badge-neutral")
    return f'<span class="qp-badge {cls}" title="Skor Kekuatan (teruji)">🧠 Kekuatan {sc["pct"]:.0f} · Q{sc["quintile"]}</span>'


def _pick_catalysts(r: AnalysisResult) -> str:
    """Ikon katalis 30 hari di kartu Kandidat Teratas (IDX saja; cache modul)."""
    if r.asset_class != AssetClass.IDX.value:
        return ""
    try:
        snap = ce.get_catalysts(r.ticker, 30)
    except Exception:
        return ""
    if not snap.events:
        return ""
    names = ", ".join(dict.fromkeys(e.label for e in snap.events))
    return f'<span class="qp-chip" title="{esc(names)}">{esc(catalyst_text(snap))}</span>'


def _has_buyback(r: AnalysisResult) -> bool:
    if r.asset_class != AssetClass.IDX.value:
        return False
    try:
        snap = ce.get_catalysts(r.ticker, 30)
        return any(e.type_key == "BUYBACK" for e in snap.events)
    except Exception:
        return False


def _strength_picks(ok: List[AnalysisResult], v2: Dict[str, Any]) -> List[AnalysisResult]:
    """3 kandidat teratas menurut Skor Kekuatan (IDX & Crypto), aturan tetap: Q4/Q5, bukan Buyback."""
    cands = [(v2_score_of(v2, r), r) for r in ok if r.asset_class in LONG_ONLY_CLASSES]
    cands = sorted(((sc, r) for sc, r in cands if sc and sc["quintile"] >= 4),
                   key=lambda x: x[0]["pct"], reverse=True)
    picks: List[AnalysisResult] = []
    for _sc, r in cands:
        if not _has_buyback(r):
            picks.append(r)
        if len(picks) == 3:
            break
    return picks


PICKS_PER_MARKET = 3
PICKS_PER_GROUP = 2


def best_picks(asset_class: str) -> Tuple[List[Tuple[AnalysisResult, Any]], Dict[str, int]]:
    """Saring bertingkat memakai HANYA aturan yang teruji: Q5 (peluang historis tertinggi) → tanpa buyback 30 hari
    (event study negatif) → konfluensi ≥ median kandidat didahulukan (lolos uji awal) → maks. 2 per sektor/kategori →
    maks. 3 per pasar. Return ([(hasil, keputusan)], hitungan tiap tahap)."""
    ok, confs, scs, _cats, med = ranking_inputs(asset_class)
    calib = calib_for(asset_class)
    rows = []
    n_scored = 0
    for r in ok:
        sc = scs.get(r.ticker)
        if not sc:
            continue
        n_scored = max(n_scored, int(sc.get("n") or 0))
        d = dc.decide(asset_class, sc, getattr(confs.get(r.ticker), "score", None),
                      _below_ema200(r), med, calib)
        rows.append((r, d))
    funnel = {"dinilai": n_scored or len(rows), "dicek": len(rows)}
    q5 = [(r, d) for r, d in rows if d.quintile == 5]
    funnel["q5"] = len(q5)
    clean = [(r, d) for r, d in q5 if not _has_buyback(r)]
    funnel["bersih"] = len(clean)
    clean.sort(key=lambda x: (x[1].konf_tier == "tinggi", x[1].pct or 0), reverse=True)
    funnel["konf_tinggi"] = sum(1 for _r, d in clean if d.konf_tier == "tinggi")
    picks, groups = [], {}
    for r, d in clean:
        code = r.ticker.replace(".JK", "").split("/")[0]
        g = ((learn_content.STOCK_SECTOR.get(code) or ("?",))[0] if asset_class == "IDX"
             else learn_content.CRYPTO_CATEGORY_OF.get(code, "?"))
        if groups.get(g, 0) >= PICKS_PER_GROUP:
            continue
        groups[g] = groups.get(g, 0) + 1
        picks.append((r, d))
        if len(picks) >= PICKS_PER_MARKET:
            break
    funnel["dipilih"] = len(picks)
    return picks, funnel


TOP_STATUS = {"ok": ("TERUJI", "t-ok"), "no": ("BELUM TERUJI", "t-no"), "info": ("INFO", "t-info")}


def render_top_cards(title: str, sub: str, status: str, items: List[Dict[str, Any]], key: str) -> None:
    """Kartu 'N terkuat' seragam untuk tiap menu. item: name, badge=(teks, kelas), big, big_sub, color, why=[...],
    act=("detail", ticker) | ("send", asset_class, ticker) | None."""
    lbl, cls = TOP_STATUS.get(status, TOP_STATUS["info"])
    st.markdown(f'<div class="qp-top-head"><h3>{esc(title)}</h3><span class="qp-tag {cls}">{lbl}</span></div>'
                f'<div class="qp-summary" style="margin-top:2px">{sub}</div>', unsafe_allow_html=True)
    if not items:
        st.markdown('<div class="qp-empty">Belum ada yang lolos saringan.</div>', unsafe_allow_html=True)
        return
    cols = st.columns(max(len(items), 3), gap="small")
    for rank, (col, it) in enumerate(zip(cols, items), start=1):
        badge = it.get("badge")
        why = "".join(f"<div>• {esc(w)}</div>" for w in (it.get("why") or [])[:4])
        with col:
            st.markdown(
                f'<div class="qp-pick"><div class="qp-pick-rank">#{rank}</div>'
                f'<div class="qp-pick-name">{esc(it["name"])}</div>'
                + (f'<div class="qp-pick-row"><span class="qp-badge {badge[1]}">{esc(badge[0])}</span></div>' if badge else "")
                + (f'<div class="qp-pick-why">{why}</div>' if why else "")
                + (f'<div class="qp-pick-score" style="color:{it.get("color") or "var(--qp-text)"}">{esc(it["big"])}'
                   f'<small> {esc(it.get("big_sub", ""))}</small></div>' if it.get("big") is not None else "")
                + "</div>", unsafe_allow_html=True)
            act = it.get("act")
            if act and st.button("Analisa", key=f"top_{key}_{rank}", width="stretch", icon=":material/arrow_forward:"):
                if act[0] == "detail":
                    open_detail(act[1], "pick")
                else:
                    _radar_send(act[1], [act[2]])


# -----------------------------------------------------------------------------
# Rincian & bukti untuk kartu "terkuat": tiap alasan disertai data / pengumuman / berita + link sumber
# -----------------------------------------------------------------------------
TAG_EXPLAIN = (
    ("⚡ aksi korporasi", "Ada pengumuman resmi BEI 90 hari terakhir: akuisisi/merger, rights issue, private placement, "
                         "tender offer atau laporan kepemilikan. Bukti = daftar pengumuman di bawah (klik untuk buka PDF/halaman BEI)."),
    ("🚪 jejak backdoor", "Beberapa jejak calon backdoor listing muncul dalam 180 hari: pengendali baru, tender offer wajib, "
                         "tambah modal ke pihak baru, ubah kegiatan usaha/nama/pengurus, inbreng. Makin banyak jejak, makin "
                         "kuat dugaan — tetapi saham isu backdoor sering sudah naik duluan & rawan UMA/suspensi."),
    ("📰 ramai diberitakan", "≥ 5 berita dalam 30 hari (Google News). Ramai ≠ pasti naik — baca beritanya di bawah."),
    ("📈 momentum", "Skor Kekuatan Q4–Q5 dibanding 104 saham besar: tren & kekuatan harga di atas kebanyakan saham."),
    ("📊 naik + volume ramai", "Harga naik 5 hari dengan volume ≥ 1,5× rata-rata 20 hari. Sudah diuji (Des 2026): di antara "
                              "kandidat Q5, TIDAK terbukti lebih baik dari yang lain — 0 poin."),
    ("• naik + volume sepi", "Harga naik dengan volume < 0,8× rata-rata. Sudah diuji: TIDAK terbukti lebih buruk (bukan "
                            "'jebakan' secara statistik) — 0 poin."),
    ("⚠️ turun + volume ramai", "Harga turun dengan volume besar → tanda distribusi (banyak yang jual)."),
    ("📉 ≥50% dari puncak", "Harga ≤ separuh harga tertinggi 3 tahun. Sudah diuji (Des 2026): TIDAK terbukti naik lebih tinggi."),
    ("🌏 asing akumulasi", "7 hari bursa terakhir: investor asing beli bersih ≥ 5 hari dan totalnya ≥ 5% nilai transaksi "
                          "(data resmi BEI, semua akun asing digabung). Sudah diuji (Des 2026, 346 saham, 3 tahun): TIDAK "
                          "terbukti naik lebih tinggi dari saham lain — 0 poin."),
    ("⚠️ asing distribusi", "7 hari terakhir: asing jual bersih ≥ 5 hari dan totalnya ≤ −5% nilai transaksi. Belum teruji."),
    ("⚠️ Q1", "Skor Kekuatan Q1: tren turun — di uji historis paling tertinggal."),
    ("⚠️ UMA", "Bursa mengumumkan Unusual Market Activity / suspensi — gerak tidak wajar, risiko tinggi."),
    ("⚠️ buyback", "Sedang buyback. Uji event study: saham buyback cenderung tertinggal sesudahnya."),
    ("💰 fees naik", "Pendapatan protokol (fees) 30 hari naik ≥ 20% vs 30 hari sebelumnya → produknya makin dipakai. "
                    "Sudah diuji (Des 2026, 55 koin): TIDAK terbukti naik lebih tinggi dari koin lain — 0 poin."),
    ("🏦 TVL naik", "Dana yang dikunci di protokol naik ≥ 15% dalam 7 hari. Sudah diuji (Des 2026, 16 token): TIDAK "
                   "terbukti naik lebih tinggi dari koin lain — 0 poin."),
    ("📈 Skor Kekuatan Q5 saham kecil", "Peringkat Skor Kekuatan 20% teratas memakai model yang dilatih khusus di 204 "
                                       "saham kecil likuid. Teruji (Des 2026, uji pertama): Q5 rata-rata +2,6% per 20 hari "
                                       "(+1,8% setelah biaya 0,8%), di atas median 53,5% vs Q1 46,9%."),
    ("🧨 short berjejal", "Funding negatif (yang short membayar) dan open interest naik ≥ 20% dalam 7 hari = banyak posisi "
                         "jual baru. Sudah diuji dua periode: squeeze TIDAK terbukti, dan arahnya tidak konsisten — 2024–2026 "
                         "tertinggal (20 hari −5,0% vs koin lain), 2021–2023 malah unggul (+3,8%). Tidak bisa dipakai ke arah "
                         "mana pun — 0 poin."),
    ("🔥 momentum 30h", "Harga naik ≥ 30% dalam 30 hari. Sudah diuji (Des 2026, 88 koin): TIDAK terbukti — 0 poin."),
    ("📉 ≥80% dari ATH", "Harga ≤ 20% dari puncak. Sudah diuji (Des 2026): TIDAK terbukti — 0 poin."),
    ("⚠️ FDV", "Valuasi penuh ≥ 2× market cap → masih banyak token yang akan dilepas (unlock) ke pasar."),
    ("⚠️ long berjejal", "Funding tinggi + open interest naik → terlalu banyak posisi beli, rawan dijatuhkan."),
)


def tag_meaning(tag: str) -> str:
    for key, text in TAG_EXPLAIN:
        if tag.startswith(key):
            return text
    return ""


def _news_objs(rows: List[Dict[str, Any]]) -> List[Any]:
    return [SimpleNamespace(title=str(n.get("title") or ""), url=n.get("url"), source=str(n.get("source") or ""),
                            published=n.get("published"), important=bool(n.get("important")),
                            reasons=list(n.get("reasons") or []), category="") for n in rows or []]


def _link_row(links: List[Tuple[str, str]]) -> str:
    return " · ".join(f'<a href="{esc(u)}" target="_blank">{esc(t)}</a>' for t, u in links if u)


def foreign_table(fa: Optional[Dict[str, Any]]) -> Optional[pd.DataFrame]:
    """Rincian harian asing 7 hari (Rp miliar) untuk panel bukti."""
    if not fa or not fa.get("days"):
        return None
    m = lambda v: round(v / 1e9, 2) if v is not None and np.isfinite(v) else None  # noqa: E731
    return pd.DataFrame([{"Tanggal": d["date"], "Asing beli (Rp M)": m(d.get("buy")), "Asing jual (Rp M)": m(d.get("sell")),
                          "Bersih (Rp M)": m(d.get("net"))} for d in fa["days"]])


def render_evidence(name: str, tags: List[str], facts: List[str], ann: List[Dict[str, Any]],
                    news: List[Any], links: List[Tuple[str, str]], expanded: bool = False,
                    table: Optional[pd.DataFrame] = None) -> None:
    """Satu panel bukti: alasan (arti tiap tag) → data → pengumuman resmi → berita → link sumber."""
    with st.expander(f"🔎 Bukti & sumber · {name}", expanded=expanded):
        if tags:
            st.markdown("**Kenapa masuk daftar**")
            st.markdown("".join(f'<div style="margin:2px 0 8px;font-size:13.5px"><b>{esc(t)}</b>'
                                f'<div style="color:var(--qp-muted)">{esc(tag_meaning(t))}</div></div>'
                                for t in tags), unsafe_allow_html=True)
        if facts:
            st.markdown("**Data**")
            st.markdown('<div style="font-size:13.5px">' + "".join(f"<div>• {esc(f)}</div>" for f in facts) + "</div>",
                        unsafe_allow_html=True)
        if table is not None and len(table):
            st.markdown("**Aliran dana asing 7 hari (data BEI)**")
            st.dataframe(table, hide_index=True, width="stretch")
        if ann:
            st.markdown("**Pengumuman resmi BEI (bukti aksi korporasi / jejak)**")
            st.markdown("".join(
                f'<div class="qp-kv" style="gap:14px;align-items:flex-start"><span>'
                + (f'<a href="{esc(a["url"])}" target="_blank" style="color:var(--qp-text)">{esc(a["title"])}</a>'
                   if a.get("url") else esc(a["title"]))
                + f'</span><span style="white-space:nowrap;color:var(--qp-muted)">{esc(a.get("label", ""))} · '
                  f'{esc(a.get("date", ""))}</span></div>' for a in ann), unsafe_allow_html=True)
        if news:
            st.markdown(f"**Berita ({len(news)})**")
            st.markdown(f'<div>{_news_rows_html(news, show_cat=False)}</div>', unsafe_allow_html=True)
        elif news is not None:
            st.caption("Belum ada berita yang tersimpan — jalankan ulang radar / buka Detail aset.")
        if links:
            st.markdown(f'<div style="margin-top:8px">Sumber lain: {_link_row(links)}</div>', unsafe_allow_html=True)
        st.caption("Ringkasan isi artikel tidak dibuat otomatis (butuh layanan AI); judul, sumber & link disediakan "
                   "agar Anda bisa membaca aslinya. Arti tiap tanda = aturan aplikasi, bukan jaminan.")


def idx_links(code: str) -> List[Tuple[str, str]]:
    return [("Profil & laporan BEI", f"https://www.idx.co.id/id/perusahaan-tercatat/profil-perusahaan-tercatat/{code}"),
            ("Keterbukaan informasi BEI", "https://www.idx.co.id/id/perusahaan-tercatat/keterbukaan-informasi/"),
            ("Google News", f"https://news.google.com/search?q=%22{code}%22%20saham&hl=id")]


def crypto_links(sym: str, cg_id: Optional[str] = None, slug: Optional[str] = None) -> List[Tuple[str, str]]:
    out = []
    if cg_id:
        out.append(("CoinGecko", f"https://www.coingecko.com/en/coins/{cg_id}"))
    if slug:
        out.append(("DefiLlama (fees & TVL)", f"https://defillama.com/protocol/{slug}"))
    out += [("Futures Gate.io (funding & OI)", f"https://www.gate.io/futures/USDT/{sym}_USDT"),
            ("Google News", f"https://news.google.com/search?q={sym}%20crypto&hl=id")]
    return out


def render_pick_evidence(items: List[Tuple[str, str, List[str]]], key: str) -> None:
    """Bukti untuk kartu pilihan (ticker, nama, alasan) — berita diambil saat toggle dinyalakan."""
    if not items or not st.toggle("Tampilkan bukti, berita & sumber", key=f"ev_{key}"):
        return
    for ticker, name, reasons in items:
        try:
            feed = cached_ticker_news(ticker, st.session_state.nonce)
            news = list(feed.items)[:8]
        except Exception:  # noqa: BLE001
            news = []
        if ticker.endswith(".JK"):
            code = ticker[:-3]
            ann = []
            try:
                snap = ce.get_catalysts(ticker, 90)
                ann = [{"date": e.when[:10], "title": e.title, "url": e.url, "label": e.label} for e in snap.events][:8]
            except Exception:  # noqa: BLE001
                pass
            links = idx_links(code)
            table = foreign_table(foreign_of(ticker))
        else:
            table = None
            base = ticker.split("/")[0].split("=")[0]
            ann, links = [], (crypto_links(base) if "/" in ticker else
                              [("Kalender ekonomi", "https://www.forexfactory.com/calendar")])
        render_evidence(name, [], reasons, ann, news, links, table=table)


VOL_ICON = {"good": "✅", "warn": "⚠️", "neutral": "•"}


def vol_line(df: Any, ac: str) -> List[str]:
    """Satu alasan volume untuk kartu (kosong bila data volume tidak cukup, mis. forex)."""
    vc = dc.volume_confirm(df, ac) if df is not None else None
    return [f"{VOL_ICON[vc['kind']]} {vc['text']}"] if vc else []


def render_class_picks(ac: str, heading: str = "") -> None:
    """Pilihan terkuat satu pasar teruji (maks. 3 — aturan teruji: maks. 3 per pasar, 2 per sektor)."""
    try:
        with st.spinner(f"Menyaring {BT_CLASSES.get(ac, ac)}…"):
            picks, fn = best_picks(ac)
    except Exception as exc:  # noqa: BLE001
        st.caption(f"{BT_CLASSES.get(ac, ac)}: gagal disaring ({friendly_error(exc)}).")
        return
    c = (calib_for(ac) or {}).get("by_q", {}).get("5", {})
    odds = f" · historis {c['beat']:.0f}% di atas median (acak 50%)" if c.get("beat") is not None else ""
    items = []
    for r, d in picks:
        fit = dc.style_fit(d)
        items.append({"name": r.display, "badge": (d.label, d.badge_class), "big": f"{(d.pct or 0):.0f}",
                      "big_sub": f"Skor Kekuatan · #{d.rank}/{d.n}", "color": score_color(d.pct or 0),
                      "why": vol_line(r.indicators, ac) + foreign_line(r.ticker) + ([fit[0][0]] if fit else []),
                      "act": ("detail", r.ticker)})
    render_top_cards(heading or f"{BT_CLASSES.get(ac, ac)}{odds}",
                     f"Saringan: {fn['dinilai']} dinilai → {fn['q5']} di Q5 → {fn['bersih']} tanpa buyback → "
                     f"{fn['konf_tinggi']} konfluensi tinggi → <b>{fn['dipilih']} dipilih</b> (maks. 3, maks. 2 per sektor). "
                     f"Baris volume & asing = fakta pendukung saja: sudah diuji (Des 2026) dan TIDAK terbukti membedakan "
                     f"hasil di antara kandidat Q5"
                     + (esc(odds) if heading else ""), "ok", items, f"best_{ac}")
    if not picks:
        st.caption("Tidak ada yang lolos semua saringan hari ini — tidak beli juga keputusan.")
    else:
        render_pick_evidence([(r.ticker, r.display, [d.label, d.action] + vol_line(r.indicators, ac) + foreign_line(r.ticker)
                               + [x[0] for x in dc.style_fit(d)][:1]) for r, d in picks], f"best_{ac}_{heading[:6]}")


def render_best_picks() -> None:
    """Pilihan terkuat hari ini: paling banyak 3 per pasar teruji, sudah melewati semua saringan teruji."""
    st.markdown('<div class="qp-section"><h3>Pilihan terkuat hari ini</h3><span class="qp-section-sub">Hanya Q5 Skor '
                'Kekuatan (peluang historis tertinggi) · tanpa buyback · konfluensi tinggi didahulukan · maks. 2 per '
                'sektor · data harian</span></div>', unsafe_allow_html=True)
    for ac in ("IDX", "CRYPTO"):
        render_class_picks(ac)
    st.caption("Forex: pair yang paling bisa diandalkan saat rilis ada di Forex & emas → Main berita. Daftar lengkap & "
               "alasan tiap aset ada di menu pasar. Bukan nasihat keuangan — tetap pakai SL & ukuran posisi dari Rencana.")


def render_top_opportunities(results: List[AnalysisResult], timeframe: str) -> None:
    """Strip 3 sinyal terkuat — titik awal sebelum melihat tabel lengkap."""
    ok = [r for r in results if r.ok]
    if not ok:
        return
    v2 = load_v2_live()
    picks = _strength_picks(ok, v2)
    if not picks:
        return
    strength = True
    sub = ("Skor Kekuatan tertinggi (Saham IDX & Crypto) · tanpa buyback 30 hari — "
           "tetap maks. 2 per sektor saat memilih")
    st.markdown(f'<div class="qp-section"><h3>Kandidat teratas</h3>'
                f'<span class="qp-section-sub">{esc(sub)} · TF {esc(timeframe)}</span></div>',
                unsafe_allow_html=True)
    cols = st.columns(3, gap="medium")
    for rank, (col, r) in enumerate(zip(cols, picks), start=1):
        sc = v2_score_of(v2, r)
        score_html = (f'<div class="qp-pick-score" style="color:{score_color(sc["pct"])}">{sc["pct"]:.0f}'
                      f'<small> Skor Kekuatan{tip("Skor Kekuatan")} · #{sc["rank"]}/{sc["n"]}</small></div>'
                      if sc else "")
        with col:
            st.markdown(
                f'<div class="qp-pick"><div class="qp-pick-rank">#{rank} · {esc(r.asset_class)}</div>'
                f'<div class="qp-pick-name">{esc(r.display)}</div>'
                f'<div class="qp-pick-row"><span class="qp-badge {asset_status(r, v2_score_of(v2, r))[1]}">'
                f'{esc(asset_status(r, v2_score_of(v2, r))[0])}</span></div>'
                '<div class="qp-pick-row" style="margin-top:6px">'
                + f'{_pick_catalysts(r)}{"" if strength else _pick_v2(r, v2)}</div>'
                f'{score_html}</div>',
                unsafe_allow_html=True,
            )
            if st.button("Lihat detail", key=f"pick_{rank}_{r.ticker}_{timeframe}", width="stretch",
                         icon=":material/arrow_forward:"):
                open_detail(r.ticker, "pick")


def handle_table_selection(table_key: str, event: Any, df: pd.DataFrame) -> None:
    """Hanya proses seleksi baru, agar tidak menimpa pencarian kustom pada setiap rerun."""
    try:
        rows = list(event.selection.rows)  # type: ignore[union-attr]
    except AttributeError:
        rows = []
    previous = st.session_state.table_sel.get(table_key)
    current = tuple(rows)
    if current == previous:
        return
    st.session_state.table_sel[table_key] = current
    if rows and 0 <= rows[0] < len(df):
        open_detail(str(df.iloc[rows[0]]["_ticker"]), "screener")


# =============================================================================
# DEEP-DIVE: CHART
# =============================================================================

VOL_SPIKE_X = 1.5        # ambang "volume spike" = sama dengan definisi Breakout (setup_engine)


def build_chart(r: AnalysisResult, bars: int, show_plan: bool, show_sr: bool,
                df_override: Optional[pd.DataFrame] = None) -> go.Figure:
    t = TOKENS
    df = (df_override if df_override is not None else r.indicators).tail(bars).copy()
    is_proxy = bool(r.snapshot.get("volume_proxy"))
    intraday_gappy = r.asset_class != AssetClass.CRYPTO.value and r.timeframe in ("15m", "1h", "4h")

    # Aset non-24 jam intraday: gunakan sumbu kategori agar jam bursa tutup tidak menjadi celah
    if intraday_gappy:
        x = df.index.strftime("%Y-%m-%d %H:%M")
    else:
        x = df.index

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        row_heights=[0.58, 0.18, 0.24],
        subplot_titles=(
            f"{r.display} · {r.timeframe}",
            "RSI 14",
            "True Range (proxy volume) + SMA 20" if is_proxy else "Volume + Volume SMA 20",
        ),
    )

    fig.add_trace(go.Candlestick(
        x=x, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="OHLC",
        increasing=dict(line=dict(color=t["good"], width=1), fillcolor=t["good"]),
        decreasing=dict(line=dict(color=t["crit"], width=1), fillcolor=t["crit"]),
        showlegend=False,
    ), row=1, col=1)

    for col, name, color, width in (
        ("SMA_20", "MA 20", t["s_sma20"], 1.6),
        ("SMA_50", "MA 50", t["s_sma50"], 1.6),
        ("EMA_200", "EMA 200", t["s_ema200"], 2.2),
    ):
        if col in df and df[col].notna().any():
            fig.add_trace(go.Scatter(x=x, y=df[col], name=name, mode="lines",
                                     line=dict(color=color, width=width),
                                     hovertemplate=f"{name}: %{{y:,.6g}}<extra></extra>"),
                          row=1, col=1)

    span = max(float(df["High"].max() - df["Low"].min()), 1e-12)
    placed: Dict[str, List[float]] = {}

    def _hline(y: Any, label: str, color: str, dash: str) -> None:
        """Garis level; label pindah posisi bila terlalu dekat label lain agar tidak bertumpuk."""
        if not is_num(y):
            return
        yv = float(y)
        pos = "top left"
        for cand in ("top left", "top right", "bottom left", "bottom right"):
            if all(abs(yv - o) > span * 0.035 for o in placed.get(cand, [])):
                pos = cand
                break
        placed.setdefault(pos, []).append(yv)
        fig.add_hline(y=yv, row=1, col=1, line=dict(color=color, width=1, dash=dash),
                      annotation_text=f"{label} {fmt_price(yv, r.asset_class)}", annotation_position=pos,
                      annotation_font=dict(size=10, color=color))

    if show_sr:
        sups = (r.levels.get("supports") or [r.levels.get("support")])[:3]
        ress = (r.levels.get("resistances") or [r.levels.get("resistance")])[:3]
        for i, lv in enumerate(sups, start=1):
            _hline(lv, f"S{i}", t["s_sma20"], "dot")
        for i, lv in enumerate(ress, start=1):
            _hline(lv, f"R{i}", t["s_sma50"], "dot")
    if "XAU" in str(r.display).upper():                       # level opsi CME yang Anda tempel (chart = harga GC=F)
        lo_, hi_ = float(df["Low"].min()) - span * 0.5, float(df["High"].max()) + span * 0.5
        for lv in gold_cme.chart_levels():
            if lo_ <= lv["y"] <= hi_:
                fig.add_hline(y=lv["y"], row=1, col=1, line=dict(color=t["warn"], width=1, dash="dot"),
                              annotation_text=lv["label"], annotation_position="bottom right",
                              annotation_font=dict(size=10, color=t["warn"]))
    if show_plan and r.trade_plan and not _idx_short(r):
        p = r.trade_plan
        _hline(p.stop_loss, "SL", t["crit"], "dash")
        if not _tested_swing(r):                              # swing teruji tanpa TP → garis TP disembunyikan
            _hline(p.take_profit_1, "TP1", t["good"], "dash")
            _hline(p.take_profit_2, "TP2", t["good"], "dashdot")

    # RSI
    fig.add_trace(go.Scatter(x=x, y=df["RSI_14"], name="RSI 14", mode="lines",
                             line=dict(color=t["s_rsi"], width=1.6), showlegend=False,
                             hovertemplate="RSI: %{y:.1f}<extra></extra>"), row=2, col=1)
    fig.add_hrect(y0=35, y1=65, row=2, col=1, fillcolor="rgba(163,171,184,0.06)", line_width=0)
    for lvl, color in ((35, t["good"]), (65, t["crit"])):
        fig.add_hline(y=lvl, row=2, col=1, line=dict(color=color, width=1, dash="dash"),
                      annotation_text=str(lvl), annotation_position="top left",
                      annotation_font=dict(size=10, color=t["text_2"]))

    # Volume (warna mengikuti arah candle) + SMA20
    up = (df["Close"] >= df["Open"]).to_numpy()
    ratio = (df["Volume"] / df["VOL_SMA_20"].replace(0, np.nan)).to_numpy(dtype=float)
    spike = np.nan_to_num(ratio) >= VOL_SPIKE_X
    vol_colors = np.where(spike, np.where(up, t["good"], t["crit"]),
                          np.where(up, "rgba(25,180,90,0.30)", "rgba(232,57,47,0.30)"))
    fig.add_trace(go.Bar(x=x, y=df["Volume"], name="Volume", marker=dict(color=vol_colors, line=dict(width=0)),
                         customdata=np.nan_to_num(ratio), showlegend=False,
                         hovertemplate="Vol: %{y:,.4s} · %{customdata:.2f}× rata-rata 20<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x, y=df["VOL_SMA_20"], name="Vol SMA 20", mode="lines",
                             line=dict(color=t["s_volsma"], width=1.8),
                             hovertemplate="Vol SMA20: %{y:,.4s}<extra></extra>"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x, y=df["VOL_SMA_20"] * VOL_SPIKE_X, name=f"Ambang spike {VOL_SPIKE_X:g}×",
                             mode="lines", line=dict(color=t["warn"], width=1, dash="dash"),
                             hovertemplate=f"Ambang {VOL_SPIKE_X:g}×: %{{y:,.4s}}<extra></extra>"), row=3, col=1)

    fig.update_layout(
        height=780,
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=t["text_2"], size=12),
        margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=t["surface_2"], bordercolor=t["border"], font=dict(color=t["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=t["text"])),
        bargap=0.15,
        dragmode="pan",
        xaxis_rangeslider_visible=False,
    )
    for ann in fig.layout.annotations:
        if ann.text in (f"{r.display} · {r.timeframe}", "RSI 14") or "Volume" in str(ann.text) or "True Range" in str(ann.text):
            ann.font = dict(size=12, color=t["text"])
            ann.x, ann.xanchor = 0, "left"

    axis_style = dict(gridcolor=t["grid"], zerolinecolor=t["grid"], linecolor=t["border"],
                      tickfont=dict(color=t["text_2"]), showspikes=True, spikecolor=t["muted"],
                      spikethickness=1, spikedash="dot", spikemode="across")
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    fig.update_yaxes(range=[0, 100], tickvals=[0, 35, 65, 100], row=2, col=1)
    fig.update_yaxes(side="right", ticklabelposition="outside", automargin=True)

    if intraday_gappy:
        fig.update_xaxes(type="category", nticks=10, categoryorder="array", categoryarray=list(x))
    elif r.asset_class != AssetClass.CRYPTO.value:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


# =============================================================================
# DEEP-DIVE: HEADER, CHECKLIST, TRADE PLAN
# =============================================================================

def render_deep_dive_header(r: AnalysisResult) -> None:
    sector = sector_of(r.ticker, r.asset_class)
    st.markdown(
        f"""
<div class="qp-asset-head">
  <span class="qp-asset-name">{esc(r.display)}</span>
  <span class="qp-chip">{esc(r.asset_class)}</span>
  <span class="qp-chip">{esc(sector)}</span>
  <span class="qp-chip">TF {esc(r.timeframe)}</span>
  <span class="qp-chip">Last {esc(fmt_price(r.snapshot.get('close'), r.asset_class))}</span>
  <span class="qp-chip">Sumber: {esc(r.data_source or '-')}</span>
  <span class="qp-chip">Bar terakhir: {esc(str(r.snapshot.get('timestamp', ''))[:16])} UTC</span>
</div>""",
        unsafe_allow_html=True,
    )

    if r.asset_class in V2_CLASSES and not research_on():
        v2, sc = _v2_score_for(r.ticker, r.asset_class)
        if sc is not None:
            _render_simple_header(r, v2, sc)
            return
    if r.asset_class == AssetClass.FOREX.value and not research_on():
        snap = r.snapshot
        close, ema, atr = snap.get("close"), snap.get("ema200"), snap.get("atr")
        pip = 0.01 if ("JPY" in r.display or r.display.startswith("XAU")) else 0.0001
        st.markdown(_stat_grid([
            ("Harga", fmt_price(close, r.asset_class), "", "", ""),
            ("Posisi vs EMA200", ("di atas" if close >= ema else "di bawah") if is_num(close) and is_num(ema) else "—",
             "tren besar", "", ""),
            ("ATR (gerak harian)", f"{atr / pip:,.0f} pip" if is_num(atr) else "—", "", "", ""),
        ]), unsafe_allow_html=True)
        st.caption("Forex: main cepat → banner rilis berita (teruji di jam pertama). Swing → menu Forex & emas → "
                   "Swing konteks (6 langkah, belum teruji).")
        return

    if r.asset_class in V2_CLASSES:
        st.caption("Aset ini di luar model Skor Kekuatan (belum cukup riwayat atau tidak masuk universe) — "
                   "pakai tab Konfluensi & analisa 6 langkah di halaman pasarnya.")


def _render_simple_header(r: AnalysisResult, v2: Any, sc: Dict[str, Any]) -> None:
    """Header ringkas Saham IDX / Crypto: yang teruji (Skor Kekuatan & Status) di depan, konteks di samping."""
    noun = V2_CLASSES.get(r.asset_class, ("", "aset"))[1]
    summ = (v2.model.get("summary") or {}).get("model") or {}
    q = int(sc["quintile"])
    color = TOKENS["good_text"] if q >= 4 else (TOKENS["crit_text"] if q == 1 else TOKENS["text"])
    meaning = {5: f"20% teratas — historis rata-rata {summ.get('q5_excess', 0):+.2f}% di atas {noun} lain per 20 hari",
               4: "cukup diunggulkan (20% berikutnya)", 3: "di tengah — bukan prioritas",
               2: "kurang diunggulkan", 1: f"20% terbawah — historis paling tertinggal dari {noun} lain"}[q]
    d = assess(r.ticker, r.asset_class, r=r)          # keputusan pusat (sama dengan tabel & Analisa)
    line = dc.calib_line(d.calib, noun)
    if line:
        meaning = f"Q{q}: {line}"
    snap = r.snapshot
    close, ema = snap.get("close"), snap.get("ema200")
    ema_txt = ("di atas EMA200" if close >= ema else "di bawah EMA200 (lot ±½)") if is_num(close) and is_num(ema) else "—"
    vr = snap.get("vol_ratio")
    h1 = f"""
<div class="qp-hero">
  <div class="qp-hero-label">Skor Kekuatan · teruji{tip("Skor Kekuatan")}</div>
  <div class="qp-hero-number" style="color:{color}">{sc['pct']:.0f}<small>/100</small></div>
  <div class="qp-bar"><div style="width:{min(sc['pct'], 100):.1f}%; background:{color}"></div></div>
  <div class="qp-kv"><span>Peringkat{tip("Peringkat")}</span><b>{sc['rank']} dari {sc['n']} {esc(noun)} · Q{q}</b></div>
  <div class="qp-mean"><b>Artinya:</b> {esc(meaning)}.</div>
</div>"""
    konf = (f'<div class="qp-kv"><span>Konfluensi · pemecah seri{tip("Konfluensi")}</span><b>{d.konf:.0f}'
            + (f" · {esc(d.konf_tier)}" if d.konf_tier else "") + '</b></div>') if d.konf is not None else ""
    notes = "".join(f'<div class="qp-mean">• {esc(n)}</div>' for n in d.notes)
    h2 = f"""
<div class="qp-hero">
  <div class="qp-hero-label">Keputusan{tip("Keputusan")}</div>
  <div style="margin:12px 0 10px"><span class="qp-badge {d.badge_class}" style="font-size:1.1rem;padding:8px 16px">
    {esc(d.label)}</span></div>
  {konf}
  <div class="qp-kv"><span>Data per</span><b>{esc(v2.as_of or "-")} · harian</b></div>
  <div class="qp-mean"><b>Tindakan:</b> {esc(d.action)} Hanya beli (long).</div>{notes}
</div>"""
    h3 = f"""
<div class="qp-hero">
  <div class="qp-hero-label">Konteks chart (info){tip("Hanya gambaran kondisi chart. Tidak mengubah Status — keputusan tetap dari Skor Kekuatan.")}</div>
  <div class="qp-kv"><span>Harga terakhir{tip("Harga terakhir")}</span><b>{esc(fmt_price(close, r.asset_class))}</b></div>
  <div class="qp-kv"><span>Posisi vs EMA200{tip("Posisi vs EMA200")}</span><b>{esc(ema_txt)}</b></div>
  <div class="qp-kv"><span>Volume vs rata-rata 20{tip("Volume vs rata-rata 20")}</span><b>{esc(f"{vr:.2f}×" if is_num(vr) else "—")}</b></div>
</div>"""
    st.markdown(f'<div class="qp-hero-grid">{h1}{h2}{h3}</div>', unsafe_allow_html=True)


LONG_ONLY_CLASSES = (AssetClass.IDX.value, AssetClass.CRYPTO.value)


def _tested_swing(r: AnalysisResult) -> bool:
    """Swing 1d di Saham IDX / Crypto = aturan teruji Timing Lab."""
    return r.asset_class in LONG_ONLY_CLASSES and r.timeframe in ("1d", "4h")


def _idx_short(r: AnalysisResult) -> bool:
    """Saham IDX (tidak bisa short) & Crypto (short belum terbukti) = long saja → rencana SHORT tidak berlaku."""
    return r.asset_class in LONG_ONLY_CLASSES and r.trade_plan is not None and r.trade_plan.direction == "SHORT"


def _stat_grid(items: Sequence[Tuple[str, str, str, str, str]]) -> str:
    """Grid kartu angka responsif: (label, nilai, keterangan, tooltip, nada good/crit/muted/'')."""
    cells = []
    for label, value, sub, help_txt, tone in items:
        t = tip(help_txt) if help_txt else ""
        cells.append(f'<div class="qp-stat qp-stat-{tone or "plain"}"><div class="qp-stat-label">{esc(label)}{t}</div>'
                     f'<div class="qp-stat-value">{esc(value)}</div>'
                     f'<div class="qp-stat-sub">{esc(sub) if sub else "&nbsp;"}</div></div>')
    return f'<div class="qp-stats">{"".join(cells)}</div>'


def render_trade_plan(r: AnalysisResult) -> None:
    p = r.trade_plan
    if p is None:
        return
    if _idx_short(r):
        is_idx = r.asset_class == AssetClass.IDX.value
        st.markdown('<div class="qp-section"><h3>Trade Plan</h3>'
                    f'<span class="qp-section-sub">{"Saham IDX" if is_idx else "Crypto"}: hanya long</span></div>',
                    unsafe_allow_html=True)
        why = ("Saham IDX tidak bisa di-short" if is_idx
               else "Short crypto belum terbukti menguntungkan di uji Skor Kekuatan")
        st.info(f"Bias teknikal saat ini **bearish**. {why} — artinya: **jangan beli dulu**, "
                "atau pertimbangkan jual bila sedang memegang. Rencana SL tidak ditampilkan.")
        return
    st.markdown('<div class="qp-section"><h3>Trade Plan · rencana transaksi</h3>'
                '<span class="qp-section-sub">Referensi level, bukan rekomendasi investasi</span></div>',
                unsafe_allow_html=True)
    # Format swing teruji (SL 1,5×ATR, jual hari ke-20, tanpa TP) hanya untuk kelas yang diuji Timing Lab;
    # Forex & day trade memakai rencana klasik TP1/TP2 (belum teruji).
    swing = _tested_swing(r)
    ac = r.asset_class
    close = r.snapshot.get("close")

    def _dist(x: Any) -> str:
        return f"{(float(x) / float(close) - 1) * 100:+.1f}% dari harga" if is_num(x) and is_num(close) and close else ""

    stats: List[Tuple[str, str, str, str, str]] = [
        ("Beli (entry)", fmt_price(p.entry, ac), "harga close terakhir", GLOSSARY["Entry"], "")]
    if swing:
        cfg_te = EngineConfig()
        hold = cfg_te.swing_hold_days
        exit_ts = pd.Timestamp(date.today()) + pd.offsets.BDay(hold + 1)
        exit_day = exit_ts.strftime("%d %b %Y")
        stats += [
            ("Stop loss", fmt_price(p.stop_loss, ac), f"−{p.risk_pct:.1f}% · {cfg_te.plan_stop_for(ac):g}×ATR",
             GLOSSARY["Stop Loss"] + " " + GLOSSARY["ATR"], "crit"),
            (f"Jual (hari ke-{hold})", exit_ts.strftime("%d %b"), f"{exit_ts.year} · perkiraan",
             "Swing teruji: pegang 20 hari bursa lalu jual (tanggal kira-kira; belum menghitung libur bursa)", ""),
            ("Take profit", "Tidak dipakai", "jual di hari ke-20 / kena SL",
             "Skor Kekuatan & Timing Lab diuji tanpa take profit", "muted"),
        ]
    else:
        stats += [
            ("Stop loss", fmt_price(p.stop_loss, ac), f"−{p.risk_pct:.1f}% risiko", GLOSSARY["Stop Loss"], "crit"),
            ("Take profit 1", fmt_price(p.take_profit_1, ac), "1,5× risiko", "", "good"),
            ("Take profit 2", fmt_price(p.take_profit_2, ac), "2,5× risiko", "", "good"),
        ]
    stats += [
        ("Support terdekat", fmt_price(p.nearest_support, ac), _dist(p.nearest_support), GLOSSARY["Support terdekat"], ""),
        ("Resistance terdekat", fmt_price(p.nearest_resistance, ac), _dist(p.nearest_resistance),
         GLOSSARY["Resistance terdekat"], ""),
    ]
    st.markdown(_stat_grid(stats), unsafe_allow_html=True)
    atr = r.snapshot.get("atr")
    if not swing:
        st.caption("Rencana klasik (SL berbasis ATR, TP 1,5R / 2,5R) — **belum teruji** untuk kelas aset / gaya ini. "
                   "Pakai posisi kecil dan hindari jam rilis berita besar (tab Berita).")
    if swing:
        crypto = r.asset_class == AssetClass.CRYPTO.value
        st.markdown(
            f'<div class="qp-mean"><b>Artinya:</b> beli di harga pembukaan berikutnya (sekitar {esc(fmt_price(p.entry, r.asset_class))}), '
            f'pasang stop loss di <b>{esc(fmt_price(p.stop_loss, r.asset_class))}</b> (rugi ±{p.risk_pct:.1f}% bila kena), lalu jual '
            f'sekitar <b>{esc(exit_day)}</b>. Jumlah {"koin" if crypto else "lot"}: (1% modal{" ÷ 2" if crypto else ""}) '
            f'÷ (harga beli − SL){"" if crypto else " ÷ 100 lembar"}.</div>',
            unsafe_allow_html=True)
        if r.asset_class == AssetClass.IDX.value and _below_ema200(r):
            st.caption("ℹ️ Harga di bawah EMA200. uji EMA200: tidak terbukti merugikan (bukan larangan), tetapi arahnya "
                       "sedikit lebih buruk di saham IDX → pertimbangkan lot ±½ dari biasa.")
        st.caption(f"ATR(14) {fmt_price(atr, r.asset_class)} · SL = entry − {EngineConfig().plan_stop_for(r.asset_class):g}×ATR "
                   + ("(Timing Lab Tes 3: IDX 1,5×ATR masih menjaga ±73% keunggulan Q5 dan memotong 5% putaran "
                      "terburuk −15,5% → −7,9%). " if r.asset_class == AssetClass.IDX.value else
                      "(Timing Lab Tes 3: Crypto memakai cadangan 3×ATR — keunggulan per putaran belum terbukti; "
                      "pakai ukuran separuh). ")
                   + "Atur jumlah lot agar rugi bila kena SL ≈ 1% modal (maks 2%). Entry = harga close terakhir; "
                   "beli di open besok, lalu hitung ulang SL dari harga beli.")


def _effect_text(eff: Optional[Dict[str, Any]]) -> str:
    if not eff or eff.get("mean_ar") is None:
        return ""
    v = eff.get("verdict", "")
    color = {"POSITIF": "var(--qp-good-text)", "NEGATIF": "var(--qp-crit-text)"}.get(v, "var(--qp-muted)")
    return (f'<span style="color:{color}">historis {ce.PRIMARY_HORIZON}h: {eff["mean_ar"]:+.1f}% vs saham lain '
            f'(n={eff.get("n", 0)}) · {esc(v.lower())}</span>')


def render_catalyst_panel(ticker: str) -> None:
    """Daftar aksi korporasi 30 hari terakhir (IDX) di Deep-Dive."""
    try:
        snap = ce.get_catalysts(ticker, 30)
    except Exception as exc:  # get_catalysts tidak seharusnya raise
        st.caption(f"Katalis tidak tersedia: {exc}")
        return
    if snap.status == ce.FeedStatus.UNAVAILABLE:
        st.caption(f"Katalis BEI sedang tidak bisa diambil ({friendly_error(snap.error)}).")
        return
    if not snap.events:
        st.caption("Tidak ada katalis aksi korporasi dalam 30 hari terakhir.")
        return
    stale = " · dari cache" if snap.status == ce.FeedStatus.CACHED else ""
    lines = []
    for e in snap.events[:8]:
        title = esc(e.title[:140])
        if e.url:
            title = f'<a href="{esc(e.url)}" target="_blank" style="color:var(--qp-text-2)">{title}</a>'
        eff = _effect_text(e.effect)
        lines.append(f'<div class="qp-kv" style="gap:12px"><span><b style="font-family:inherit">{e.icon} '
                     f'{esc(e.label)}</b> · {esc(e.when[:10])} · {title}</span>{eff}</div>')
    more = f'<div class="qp-kv"><span>+{len(snap.events) - 8} pengumuman lain</span></div>' if len(snap.events) > 8 else ""
    st.markdown(f'<div class="qp-card" style="padding:12px 16px"><b>🗂️ Katalis 30 hari</b>'
                f'<span style="color:var(--qp-muted);font-size:0.8rem"> · Keterbukaan Informasi BEI{stale} · '
                f'tidak mengubah skor</span>{"".join(lines)}{more}</div>', unsafe_allow_html=True)


def _v2_score_for(ticker: str, asset_class: str) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """(LiveV2, skor) untuk ticker; ticker di luar universe dihitung on-demand. (None, None) bila tidak ada."""
    v2 = load_v2_live().get(asset_class)
    if v2 is None:
        return None, None
    sc = v2.scores.get(ticker)
    if sc is None:
        try:
            df, _ = load_history(ticker, "1d")
            sc = sm.score_custom(v2, ticker, df)
        except Exception:
            sc = None
    return v2, sc


def calib_for(asset_class: str) -> Optional[Dict[str, Any]]:
    """Peluang historis per kuintil dari model tersimpan (None bila belum dikalibrasi)."""
    try:
        return sm.get_calibration(asset_class)
    except Exception:  # noqa: BLE001
        return None


def _konf_median_key(asset_class: str) -> Tuple[str, str, int]:
    return ("konf_med", asset_class, st.session_state.nonce)


def ranking_inputs(asset_class: str) -> Tuple[List[AnalysisResult], Dict[str, Any], Dict[str, Any], Dict[str, Any],
                                               Optional[float]]:
    """Satu perhitungan untuk Peringkat cepat & patokan konfluensi: (hasil ok, konfluensi, Skor Kekuatan,
    katalis, median konfluensi ✅ Kandidat). Pasar teruji selalu 1d. Dibagi antar halaman lewat cache bersama."""
    v2 = load_v2_live() if asset_class in V2_CLASSES else {}
    tf = "1d" if asset_class in V2_CLASSES else current_timeframe()
    ok = [r for r in analyze_many(default_tickers(asset_class, v2), tf) if r.ok]
    cats = load_screen_catalysts(ok) if asset_class == "IDX" else {}
    confs = {r.ticker: confluence_for(r, catalysts=cats.get(r.ticker)) for r in ok}
    scs = {r.ticker: (v2_score_of(v2, r) if v2 else None) for r in ok}
    med = None
    if asset_class in V2_CLASSES:
        med = dc.konf_median(confs[t].score for t, sc in scs.items() if sc and sc["quintile"] >= 4)
        _shared_store()[_konf_median_key(asset_class)] = (time.time(), med)
    return ok, confs, scs, cats, med


def konf_median_of(asset_class: str) -> Optional[float]:
    """Median konfluensi ✅ Kandidat di daftar Peringkat cepat (20 Skor Kekuatan tertinggi + bawaan, data 1d).
    Dihitung sekali lalu dibagi ke Detail, Analisa & Watchlist (cache 15 menit, kosong setelah Refresh)."""
    hit = _shared_store().get(_konf_median_key(asset_class))
    if hit and time.time() - hit[0] <= SCREEN_TTL_SECONDS:
        return hit[1]
    try:
        with st.spinner("Menghitung patokan konfluensi kandidat (sekali, ±25 aset)…"):
            return ranking_inputs(asset_class)[4]
    except Exception:  # noqa: BLE001 — patokan opsional
        return None


def assess(ticker: str, asset_class: str, r: Optional[AnalysisResult] = None, conf: Any = None) -> Any:
    """KEPUTUSAN PUSAT satu aset (dc.Decision) — dipakai Detail, laporan Analisa, Watchlist & Peringkat.
    Selalu memakai data harian (1d) agar sama di semua halaman, apa pun timeframe chart di sidebar."""
    if asset_class not in dc.TESTED_CLASSES:
        return dc.decide(asset_class, None)
    _v2, sc = _v2_score_for(ticker, asset_class)
    if conf is None:
        try:
            r1 = r if (r is not None and r.ok and r.timeframe == "1d") else find_result(
                ticker, "1d", SETTINGS["enforce"], SETTINGS["redistribute"])
            conf = confluence_for(r1) if r1.ok else None
            r = r1
        except Exception:  # noqa: BLE001 — konfluensi opsional untuk keputusan
            conf = None
    below = _below_ema200(r) if r is not None and getattr(r, "ok", False) else False
    return dc.decide(asset_class, sc, getattr(conf, "score", None), below, konf_median_of(asset_class),
                     calib_for(asset_class))


def decision_html(d: Any, compact: bool = False) -> str:
    """Kartu keputusan (satu-satunya angka keputusan = Skor Kekuatan)."""
    noun = dc.NOUN.get(d.asset_class, "aset")
    rows = []
    if d.pct is not None:
        rows.append(f'<div class="qp-kv"><span>Skor Kekuatan · teruji{tip("Skor Kekuatan")}</span>'
                    f'<b>{d.pct:.0f} · Q{d.quintile} · #{d.rank}/{d.n}</b></div>')
    if d.konf is not None and d.asset_class in dc.TESTED_CLASSES:
        tier = (f" · {d.konf_tier} (median kandidat {d.konf_median:.0f})" if d.konf_tier else
                " · bandingkan di Peringkat cepat" if d.is_candidate else "")
        rows.append(f'<div class="qp-kv"><span>Konfluensi · pemecah seri{tip("Konfluensi")}</span>'
                    f'<b>{d.konf:.0f}{esc(tier)}</b></div>')
    line = dc.calib_line(d.calib, noun)
    if line:
        rows.append(f'<div class="qp-mean"><b>Peluang Q{d.quintile}:</b> {esc(line)} '
                    f'<span style="color:var(--qp-muted)">(uji out-of-sample {esc(" → ".join(d.calib.get("oos") or []))}, '
                    f'tanpa SL, sebelum biaya)</span></div>')
    elif d.quintile is not None and not compact:
        rows.append('<div class="qp-mean" style="color:var(--qp-muted)">Peluang historis belum dihitung — jalankan '
                    '<code>python score_model.py CALIBRATE</code> sekali (bobot model tidak berubah).</div>')
    fit = dc.style_fit(d)
    if fit:
        rows.append('<div class="qp-mean"><b>Cocok untuk:</b> ' + " · ".join(
            f'<span title="{esc(note)}">{esc(lbl)}</span>' for lbl, note in fit) + "</div>")
    notes = "".join(f'<div class="qp-mean">• {esc(n)}</div>' for n in d.notes)
    return (f'<div class="qp-hero" style="margin-bottom:10px"><div class="qp-hero-label">Keputusan{tip("Keputusan")}</div>'
            f'<div style="margin:10px 0 8px"><span class="qp-badge {d.badge_class}" style="font-size:1.05rem;'
            f'padding:7px 14px">{esc(d.label)}</span></div><div class="qp-mean"><b>Tindakan:</b> {esc(d.action)}</div>'
            f'{"".join(rows)}{notes}</div>')


def render_v2_panel(ticker: str, asset_class: str) -> None:
    """Skor Kekuatan (teruji) di Deep-Dive untuk kelas aset yang modelnya LOLOS."""
    v2, sc = _v2_score_for(ticker, asset_class)
    if v2 is None:
        return
    noun = V2_CLASSES.get(asset_class, ("", "aset"))[1]
    if sc is None:
        st.caption(f"Skor Kekuatan tidak bisa dihitung untuk {noun} ini (histori < ±1,2 tahun atau data tidak terbaru).")
        return
    summ = (v2.model.get("summary") or {}).get("model") or {}
    q = sc["quintile"]
    color = "var(--qp-good-text)" if q >= 4 else ("var(--qp-crit-text)" if q == 1 else "var(--qp-text)")
    note = {5: f"kelompok teratas — historis rata-rata {summ.get('q5_excess', 0):+.2f}% vs {noun} lain per 20 hari",
            1: f"⚠️ kelompok terbawah — historis paling tertinggal dari {noun} lain",
            4: "cukup diunggulkan", 3: "netral", 2: "kurang diunggulkan"}.get(q, "netral")
    extra = " · dihitung untuk ticker di luar universe" if sc.get("custom") else ""
    st.markdown(
        f'<div class="qp-news-inline"><b style="color:var(--qp-text)">🧠 Skor Kekuatan</b>'
        f'<span style="color:{color};font-weight:700">{sc["pct"]:.0f}/100</span>'
        f'<span>peringkat {sc["rank"]} dari {sc["n"]} {esc(noun)} · Q{q}</span>'
        f'<span>· {esc(note)}{esc(extra)}</span>'
        f'<span style="color:var(--qp-muted)">· horizon 20 hari · lolos uji out-of-sample (IC '
        f'{summ.get("mean_ic", 0):+.3f}) · per {esc(v2.as_of or "-")}</span></div>',
        unsafe_allow_html=True,
    )


def render_deep_dive(timeframe: str, enforce: bool, redistribute: bool) -> None:
    target = st.session_state.inspect
    if not target:
        st.markdown(
            '<div class="qp-empty">Belum ada aset dipilih.<br>'
            'Cari kode di atas, atau buka pasar <b>Saham IDX / Crypto / Forex</b> lalu tekan “Buka detail” di laporan.</div>',
            unsafe_allow_html=True,
        )
        return

    ticker = target["ticker"]
    with st.spinner(f"Menganalisis {ticker} · TF {timeframe}…"):
        try:
            r = find_result(ticker, timeframe, enforce, redistribute)
        except Exception as exc:  # safety net UI
            st.error(f"Analisis gagal: {friendly_error(exc)}")
            return

    back = {"IDX": "m_idx", "CRYPTO": "m_crypto", "FOREX": "m_fx"}.get(r.asset_class, "overview")
    if target.get("origin") == "pick":
        back = "overview"
    if PAGES.get(back) is not None:
        st.page_link(PAGES[back], label=f"Kembali ke {PAGES[back].title}", icon=":material/arrow_back:")

    if not r.ok:
        st.error(f"**{esc(r.display)}** tidak dapat dianalisis.\n\n{r.error}")
        st.info("Periksa format ticker, koneksi internet, atau coba timeframe lain. "
                "Sebagian bursa crypto memblokir region tertentu — engine otomatis mencoba sumber alternatif.")
        return

    render_deep_dive_header(r)
    if r.warnings:
        with st.expander(icon=":material/warning:", label=f"{len(r.warnings)} catatan kualitas data", expanded=False):
            for w in r.warnings:
                st.markdown(f"- {esc(w)}")

    names = ["Analisa 6 langkah", "Chart", "Rencana & lot", "Katalis & berita"]
    lab = research_on()
    tabs = st.tabs(names + (["Konfluensi 4 pilar (Lab)", "Rincian skor (Lab)"] if lab else []))
    t_rep, t_chart, t_plan, t_cat = tabs[:4]
    t_more = tabs[5] if lab else None
    with t_rep:
        try:
            reports, _shared = build_reports(r.asset_class, [r.ticker])
        except Exception as exc:  # noqa: BLE001 — laporan opsional, tab lain tetap jalan
            reports = []
            st.error(f"Laporan 6 langkah gagal dimuat: {friendly_error(exc)}")
        if reports:
            render_stock_report(reports[0], show_open=False, show_decision=False)   # keputusan sudah di header
        else:
            st.caption("Laporan 6 langkah tidak tersedia untuk aset ini.")
    if lab:
        with tabs[4]:
            render_confluence(confluence_for(r, with_news=True))
    with t_chart:
        render_chart_panel(r, ticker, timeframe)
    with t_cat:
        if r.asset_class == AssetClass.FOREX.value:
            render_pair_news_inline(r.ticker)
        if r.asset_class == AssetClass.IDX.value:
            render_catalyst_panel(r.ticker)
            fa = foreign_of(r.ticker)
            if fa:
                st.markdown(f'<div class="qp-summary"><b>{esc(foreign_line(r.ticker)[0])}</b> · aturan 🌏: beli bersih ≥ 5/7 '
                            'hari & ≥ 5% transaksi (uji Des 2026: tidak terbukti; gabungan semua akun asing)</div>', unsafe_allow_html=True)
                st.dataframe(foreign_table(fa), hide_index=True, width="stretch")
        if r.asset_class in (AssetClass.IDX.value, AssetClass.CRYPTO.value):
            render_ticker_news(r.ticker)
    with t_plan:
        render_trade_plan(r)
        p = r.trade_plan
        section("Kalkulator lot", "Modal & risiko % diingat untuk semua halaman")
        if p is not None and not _idx_short(r):
            pair = r.display.replace("/", "") if r.asset_class == AssetClass.FOREX.value else ""
            tgt = None if _tested_swing(r) else p.take_profit_1
            render_lot_calculator(r.asset_class, p.entry, p.stop_loss, tgt, pair=pair, key=f"dd_{r.ticker}")
        else:
            render_lot_calculator(r.asset_class, r.snapshot.get("close"), None, None,
                                  pair=r.display.replace("/", ""), key=f"dd_{r.ticker}")
    if t_more is None:
        return
    with t_more:
        if r.asset_class in V2_CLASSES:
            render_v2_panel(r.ticker, r.asset_class)
        with st.expander("Rincian bobot makro/flow (mesin lama)"):
            chosen = r.chosen
            if chosen and chosen.macro.components:
                st.dataframe(pd.DataFrame([{
                    "Komponen": c.label, "Status": c.status, "Sinyal": c.signal, "Sumber": c.source,
                    "Dukungan %": round(c.support * 100, 1), "Dihitung": "Ya" if c.included else "Tidak",
                } for c in chosen.macro.components]), hide_index=True, width="stretch")
            else:
                st.caption("Tidak ada komponen makro untuk aset ini.")


@st.fragment
def _draw_chart(r: AnalysisResult, bars: int, show_plan: bool, show_sr: bool, df: pd.DataFrame,
                live_note: str = "") -> None:
    try:
        fig = build_chart(r, bars, show_plan, show_sr, df_override=df)
        st.plotly_chart(fig, width="stretch", theme=None,
                        config={"displaylogo": False, "scrollZoom": True,
                                "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
    except Exception as exc:
        st.error(f"Gagal merender chart: {exc}")
    st.markdown(_levels_volume_html(r, df, live_note), unsafe_allow_html=True)


def _session_fraction(asset_class: str, now_utc: datetime) -> Optional[float]:
    """Perkiraan porsi sesi hari ini yang sudah berjalan (untuk proyeksi volume harian kasar)."""
    if asset_class == AssetClass.CRYPTO.value:
        return (now_utc.hour * 60 + now_utc.minute) / 1440
    if asset_class == AssetClass.IDX.value:
        wib = now_utc + timedelta(hours=7)
        m = wib.hour * 60 + wib.minute
        s1 = max(0, min(m, 12 * 60) - 9 * 60)                    # sesi 1 09:00–12:00
        s2 = max(0, min(m, 15 * 60 + 50) - (13 * 60 + 30))       # sesi 2 13:30–15:50
        frac = (s1 + s2) / 320
        return frac if 0 < frac < 1 else None
    return None


def _levels_volume_html(r: AnalysisResult, df: pd.DataFrame, live_note: str = "") -> str:
    """Ringkasan: support/resistance terdekat + konteks volume (seberapa besar volume biasanya)."""
    if df is None or df.empty:
        return ""
    close = float(df["Close"].iloc[-1])
    sups = [x for x in (r.levels.get("supports") or []) if is_num(x) and x < close][:3]
    ress = [x for x in (r.levels.get("resistances") or []) if is_num(x) and x > close][:3]
    lv = " · ".join([f"S{i} {fmt_price(x, r.asset_class)} ({(x / close - 1) * 100:+.1f}%)" for i, x in enumerate(sups, 1)]
                    + [f"R{i} {fmt_price(x, r.asset_class)} ({(x / close - 1) * 100:+.1f}%)" for i, x in enumerate(ress, 1)])
    vol = df["Volume"].astype(float)
    sma = df["VOL_SMA_20"].astype(float).replace(0, np.nan)
    ratio = (vol / sma).replace([np.inf, -np.inf], np.nan)
    hist = ratio.iloc[-121:-1].dropna()
    parts = []
    last = ratio.iloc[-1]
    if is_num(last) and not r.snapshot.get("volume_proxy"):
        tag = " — <b>SPIKE</b>" if last >= VOL_SPIKE_X else ""
        parts.append(f"Volume candle terakhir <b>{last:.2f}×</b> rata-rata 20{tag}")
        if live_note and r.timeframe == "1d":
            frac = _session_fraction(r.asset_class, datetime.now(timezone.utc))
            if frac and frac > 0.05:
                parts.append(f"bila laju sama, perkiraan akhir hari ≈ <b>{last / frac:.1f}×</b> (kasar)")
        if len(hist) >= 20:
            parts.append(f"biasanya (median {len(hist)} candle) {hist.median():.2f}×")
            parts.append(f"≥{VOL_SPIKE_X:g}× terjadi {(hist >= VOL_SPIKE_X).mean() * 100:.0f}% candle")
            parts.append(f"tertinggi {hist.max():.1f}×")
    elif r.snapshot.get("volume_proxy"):
        parts.append("Volume tidak tersedia (Forex) — panel bawah memakai proxy True Range")
    return (f'<div class="qp-summary">{live_note}{"<br>" if live_note else ""}'
            f'<b>Level</b>: {esc(lv) if lv else "—"}<br><b>Volume</b>: {" · ".join(parts) or "—"}</div>')


def _render_live_chart(r: AnalysisResult, ticker: str, timeframe: str, bars: int, show_plan: bool,
                       show_sr: bool) -> None:
    @st.fragment(run_every=60)
    def _live() -> None:
        try:
            raw, src = te.load_ohlcv_live(ticker, timeframe)
            df = te.compute_indicators(raw)
        except Exception as exc:
            st.warning(f"Data live tidak tersedia ({exc}); menampilkan candle tertutup.")
            _draw_chart(r, bars, show_plan, show_sr, r.indicators)
            return
        last, prev = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2]) if len(df) > 1 else float("nan")
        chg = (last / prev - 1) * 100 if prev else float("nan")
        delay = "" if r.asset_class == AssetClass.CRYPTO.value else " · tertunda ±10–15 menit"
        note = (f'🔴 LIVE <b>{fmt_price(last, r.asset_class)}</b> ({fmt_signed(chg)} vs candle sebelumnya) · update '
                f'{datetime.now(WITA).strftime("%H:%M:%S")} WITA · {esc(src)}{delay} · candle terakhir belum tutup')
        _draw_chart(r, bars, show_plan, show_sr, df, note)

    _live()


def render_chart_panel(r: AnalysisResult, ticker: str, timeframe: str) -> None:
    """Fragment: slider & toggle chart hanya me-render ulang panel ini, bukan seluruh halaman."""
    st.markdown('<div class="qp-section"><h3>Chart</h3>'
                '<span class="qp-section-sub">OHLC · EMA 200 · MA 20/50 · RSI 14 · Volume + SMA 20</span></div>',
                unsafe_allow_html=True)
    n_bars = len(r.indicators) if r.indicators is not None else 0
    o1, o2, o3 = st.columns([2, 1, 1], vertical_alignment="bottom")
    with o1:
        if n_bars > 60:
            bars = st.slider("Jumlah bar ditampilkan", min_value=60, max_value=n_bars,
                             value=min(250, n_bars), step=10, key=f"bars_{ticker}_{timeframe}")
        else:
            bars = n_bars
            st.caption(f"Menampilkan seluruh {n_bars} bar.")
    with o2:
        show_sr = st.toggle("Support / Resistance", value=True, key=f"sr_{ticker}_{timeframe}")
    with o3:
        show_plan = st.toggle("Trade Plan (SL)", value=True, key=f"plan_{ticker}_{timeframe}")
    live = st.toggle("Live — harga & candle berjalan, refresh tiap 60 detik", value=False,
                     key=f"live_{ticker}_{timeframe}",
                     help="Hanya untuk melihat. Skor & Trade Plan tetap dari candle yang sudah tutup. "
                          "Saham IDX dari Yahoo tertunda ±10–15 menit; crypto hampir realtime.")

    if r.indicators is not None and n_bars:
        if live:
            _render_live_chart(r, ticker, timeframe, bars, show_plan, show_sr)
        else:
            _draw_chart(r, bars, show_plan, show_sr, r.indicators)
        with st.expander("Tabel data (50 bar terakhir)"):
            cols = ["Open", "High", "Low", "Close", "Volume", "EMA_200", "SMA_20", "SMA_50",
                    "RSI_14", "MACD_HIST", "ATR_PCT", "VOL_RATIO"]
            st.dataframe(r.indicators[cols].tail(50).iloc[::-1].round(6), width="stretch")


# =============================================================================
# FOREX NEWS RADAR
# =============================================================================

NEWS_LEVEL_ICON = {"CRITICAL": "🛑", "HIGH": "⚠️", "INFO": "ℹ️"}


def _countdown(dt: Optional[datetime], now: datetime) -> str:
    if dt is None:
        return "—"
    secs = (dt - now).total_seconds()
    if secs < 0:
        h = -secs / 3600
        if h < 1:
            return f"{max(1, -secs / 60):.0f} mnt lalu"
        return f"{h:.0f} jam lalu" if h < 48 else f"{h / 24:.0f} hari lalu"
    h = secs / 3600
    if h < 1:
        return f"dalam {secs / 60:.0f} mnt"
    if h < 48:
        return f"dalam {int(h)} j {int(secs % 3600 // 60)} mnt" if h < 6 else f"dalam {h:.0f} jam"
    return f"dalam {h / 24:.0f} hari"


def _fmt_time(dt: Optional[datetime], tz: timezone) -> str:
    return dt.astimezone(tz).strftime("%a %d %b · %H:%M") if dt else "—"


def _news_impact_label(i: EventImpact) -> str:
    ccy = i.event.currency
    if i.basis == ImpactBasis.EVENT_RISK:
        return f"⚡ {ccy} bergejolak, arah belum jelas"
    if i.label == "BULLISH":
        return f"▲ {ccy} menguat · {signal_strength(i.bias)}"
    if i.label == "BEARISH":
        return f"▼ {ccy} melemah · {signal_strength(i.bias)}"
    return f"■ {ccy} netral"


def _pair_badge(direction: str) -> str:
    cls = {"BUY": "qp-badge-good", "SELL": "qp-badge-crit"}.get(direction, "qp-badge-neutral")
    text = {"BUY": "▲ Condong naik", "SELL": "▼ Condong turun"}.get(direction, "■ Netral")
    return f'<span class="qp-badge {cls}">{text}</span>'


def driver_reasons(radar: Any, ccy: str, top: int = 3) -> List[Dict[str, Any]]:
    """Alasan arah satu mata uang: per event penggerak → angka vs perkiraan, besar kejutan, dan keyakinan teruji."""
    evs = [i for i in radar.events if i.event.currency == ccy and i.label in ("BULLISH", "BEARISH")]
    evs.sort(key=lambda i: abs(i.weight * i.bias), reverse=True)
    out = []
    for i in evs[:top]:
        ev, word = i.event, ("menguat" if i.label == "BULLISH" else "melemah")
        z = abs(getattr(i, "z_score", 0.0) or 0.0)
        size = "besar" if z >= 1.5 else "sedang" if z >= 0.5 else "kecil"
        zt = f"{z:.1f}".replace(".", ",")
        if ev.actual_raw:
            why = (f"Aktual {ev.actual_raw} vs perkiraan {ev.forecast_raw or '—'} · kejutan {size} ({zt}× kejutan biasa)"
                   + (" · untuk data ini angka tinggi = buruk" if getattr(ev, "polarity", 1) < 0 else ""))
            cf_ = release_confidence(radar, i)
            conf = (f"keyakinan {cf_['hit']:.0f}% (arah jam pertama benar pada {cf_['n']} rilis serupa)" if cf_
                    else "keyakinan: jalankan news_lab.py CONFIDENCE")
        else:
            why = f"Belum rilis · perkiraan {ev.forecast_raw or '—'} vs sebelumnya {ev.previous_raw or '—'}"
            conf = "sebelum rilis arahnya 50/50 (teruji) — ini hanya perkiraan ekonom"
        out.append({"title": ev.title, "word": word, "why": why, "conf": conf, "released": bool(ev.actual_raw)})
    return out


def build_strength_meter(radar: NewsRadar, currencies: List[str], now: Optional[datetime] = None) -> go.Figure:
    t = TOKENS
    rows = [radar.outlooks[c] for c in currencies if c in radar.outlooks]
    rows.sort(key=lambda o: o.score)
    colors = ["#2e9fdb" if o.score >= 0.0005 else "#e66767" if o.score <= -0.0005 else "#4a4a46" for o in rows]
    fig = go.Figure(go.Bar(
        x=[o.score * 100 for o in rows],
        y=[o.currency for o in rows],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0), cornerradius=4),
        text=[{"STRONG": f"Menguat · {signal_strength(o.score)}", "WEAK": f"Melemah · {signal_strength(o.score)}",
               "NO DATA": "Tidak ada event"}.get(o.label, "Netral") for o in rows],
        textposition="outside",
        textfont=dict(color=t["text_2"], size=11),
        customdata=[[o.n_events, "<br>".join(
                         f"• {d['title']}: {d['word']}<br>&nbsp;&nbsp;{d['why']}<br>&nbsp;&nbsp;{d['conf']}"
                         for d in driver_reasons(radar, o.currency, 2)) or "—",
                     (f"{o.next_event_title} ({_countdown(o.next_event_time, now or datetime.now(timezone.utc))})"
                      if o.next_event_title else "—")] for o in rows],
        hovertemplate=("<b>%{y}</b> · skor %{x:+.1f} · %{customdata[0]} event<br>%{customdata[1]}"
                       "<br>Berikutnya: %{customdata[2]}<extra></extra>"),
    ))
    fig.add_vline(x=0, line=dict(color=t["muted"], width=1))
    fig.update_layout(
        height=max(240, 34 * len(rows) + 60), paper_bgcolor=t["surface"], plot_bgcolor=t["surface"],
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=t["text_2"], size=12),
        margin=dict(l=56, r=10, t=36, b=48), bargap=0.35, showlegend=False,
        title=dict(text="Arah mata uang dari berita", font=dict(size=13, color=t["text"]), x=0),
        hoverlabel=dict(bgcolor=t["surface_2"], bordercolor=t["border"], font=dict(color=t["text"])),
    )
    fig.update_xaxes(range=[-110, 110], zeroline=False, gridcolor=t["grid"], tickfont=dict(color=t["text_2"]),
                     title=dict(text="◀ melemah · menguat ▶  (skor ×100)", font=dict(size=11, color=t["text_2"]),
                                standoff=12))
    fig.update_yaxes(tickfont=dict(color=t["text"], size=12),
                     automargin=True, ticksuffix="  ")
    return fig


PAIR_TEST_FILE = Path(__file__).resolve().parent / ".qp_cache" / "news_lab_pairs.json"
PAIR_TEST_STEPS = (("pre", "Sebelum rilis", "tebakan dari perkiraan ekonom vs angka bulan lalu"),
                   ("post", "Jam pertama sesudah rilis", "arah dari angka aktual vs perkiraan"),
                   ("after", "Masuk 1 jam sesudah rilis", "tahan 24 jam"))


@st.cache_data(show_spinner=False)
def _pair_tests(mtime: float) -> Dict[str, Any]:
    try:
        return json.loads(PAIR_TEST_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_pair_tests() -> Dict[str, Any]:
    try:
        return _pair_tests(PAIR_TEST_FILE.stat().st_mtime)
    except OSError:
        return {}


CONF_TEST_FILE = PAIR_TEST_FILE.with_name("news_lab_confidence.json")
SEQ_TEST_FILE = PAIR_TEST_FILE.with_name("news_lab_sequence.json")


@st.cache_data(show_spinner=False)
def _seq_tests(mtime: float) -> Dict[str, Any]:
    try:
        return json.loads(SEQ_TEST_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _json_file(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def render_forex_extra_tests() -> None:
    """Uji tambahan berita forex: tren pair 4 minggu (TREND) & harga Fed dari yield 2 tahun (FED). Info sampai lolos."""
    su = _json_file(SEQ_TEST_FILE.with_name("news_lab_surprise.json"))
    if su.get("s1_persisten"):
        s1, s2, s3 = su["s1_persisten"], su.get("s2_pendahulu") or {}, su.get("s3_fed") or {}
        good = [n for n, v in (("kejutan bulan lalu", s1), ("data pendahulu", s2)) if v.get("verdict") == "BISA DITEBAK"]
        if s3.get("verdict") == "BERGUNA":
            good.append("siklus kenaikan bunga Fed")
        st.markdown("**Bisakah aktual vs perkiraan ditebak SEBELUM rilis?**")
        st.caption(f"Kejutan bulan lalu → sekarang searah {s1.get('hit', '—')}% (CI {s1.get('lo', '—')}–{s1.get('hi', '—')}) · "
                   f"data pendahulu (ADP→NFP, PPI→CPI) {s2.get('hit', '—')}% · sesudah Fed naik, data aktivitas AS lebih "
                   f"lemah dari perkiraan {s3.get('weak_after', '—')}% vs lainnya {s3.get('weak_other', '—')}% · "
                   + (f"**terbukti: {', '.join(good)}** — tampil sebagai peluang kejutan sebelum rilis." if good else
                      "**tidak ada yang terbukti** — perkiraan ekonom sudah memuat informasi itu, sebelum rilis tetap 50/50.")
                   + f" ({su.get('n_releases')} rilis, {su.get('period')})")
    elif not SEQ_TEST_FILE.with_name("news_lab_surprise.json").exists():
        st.caption("Uji 'kejutan bisa ditebak sebelum rilis?' belum dijalankan — "
                   "`venv\\Scripts\\python.exe news_lab.py SURPRISE`.")
    tr = _json_file(SEQ_TEST_FILE.with_name("news_lab_trend.json"))
    fd = _json_file(SEQ_TEST_FILE.with_name("news_lab_fed.json"))
    if not tr and not fd:
        st.caption("Uji tren pair & harga Fed belum dijalankan — `venv\\Scripts\\python.exe news_lab.py NEXT`.")
        return
    if tr.get("groups"):
        g, t = tr["groups"], tr.get("test") or {}
        word = {"BERGUNA": "terbukti: berita yang searah tren lebih sering benar",
                "TERBALIK": "terbalik: berita yang melawan tren lebih sering benar"}.get(t.get("verdict"), "tidak terbukti — tren tidak mengubah keyakinan")
        st.caption(f"**Tren pair 4 minggu:** searah tren {g.get('searah', {}).get('hit', '—')}% vs berlawanan "
                   f"{g.get('berlawanan', {}).get('hit', '—')}% arah benar · selisih {t.get('diff')} poin "
                   f"(CI {t.get('lo')}..{t.get('hi')}) → {word}.")
    if fd.get("verdict"):
        if fd.get("reversal"):
            r = fd["reversal"]
            word = {"BERBALIK": "terbukti 'sell the news': USD cenderung berbalik dari arah yield",
                    "MENGIKUTI": "terbukti USD cenderung mengikuti arah yield"}.get(fd["verdict"], "tidak terbukti — arah sesudah FOMC tidak bisa ditebak dari harga yang sudah terbentuk")
            st.caption(f"**Harga Fed (yield 2 tahun ≥ {fd.get('min_move')} poin dalam 20 hari sebelum FOMC):** USD berbalik "
                       f"{r.get('hit')}% dari {fd.get('n')} keputusan (CI {r.get('lo')}–{r.get('hi')}%) → {word}.")
        else:
            st.caption(f"**Harga Fed:** {fd.get('verdict')} {fd.get('error', '')}")


def render_sequence_result() -> None:
    """Hasil uji rangkaian data (news_lab SEQUENCE): apakah rilis yang searah data 14 hari sebelumnya lebih sering benar."""
    try:
        rep = _seq_tests(SEQ_TEST_FILE.stat().st_mtime)
    except OSError:
        st.caption("Uji rangkaian data (rilis searah data 14 hari sebelumnya lebih yakin?) belum dijalankan — "
                   "`venv\\Scripts\\python.exe news_lab.py SEQUENCE`.")
        return
    g, t = rep.get("groups") or {}, rep.get("test") or {}
    if not g:
        return
    label = {"searah": "Searah data 14 hari sebelumnya", "berlawanan": "Berlawanan dengan data sebelumnya",
             "tanpa": "Tanpa konteks / campur"}
    items = [(label.get(k, k), f"{v['hit']:.0f}%", f"{v['n']} reaksi", f"CI 95%: {v.get('lo')}–{v.get('hi')}%", "")
             for k, v in g.items() if v.get("hit") is not None]
    st.markdown("**Rangkaian data** · contoh: NFP jelek lalu CPI juga di bawah perkiraan untuk USD")
    st.markdown(_stat_grid(items), unsafe_allow_html=True)
    ok = t.get("verdict") == "BERGUNA"
    st.caption(f"Uji (pra-registrasi): searah − berlawanan = {t.get('diff')} poin (CI {t.get('lo')}..{t.get('hi')}) → "
               + ("**terbukti** — rilis yang searah rangkaian data lebih sering benar di jam pertama." if ok else
                  "**tidak terbukti** — data sebelumnya sudah masuk ke perkiraan ekonom, jadi tidak menambah keyakinan. "
                  "Pakai besar kejutan & jumlah data searah di jam yang sama (teruji).")
               + f" Periode {rep.get('period', '—')}.")


@st.cache_data(show_spinner=False)
def _conf_tests(mtime: float) -> Dict[str, Any]:
    try:
        return json.loads(CONF_TEST_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def release_confidence(radar: Any, item: Any) -> Optional[Dict[str, Any]]:
    """Keyakinan arah jam pertama sesudah rilis dari uji historis (news_lab CONFIDENCE): gabungkan semua data mata uang
    yang sama dalam 60 menit → ukuran kejutan terbesar & kesepakatan → % arah benar kelompok itu (bukan 100%)."""
    try:
        tab = _conf_tests(CONF_TEST_FILE.stat().st_mtime)
    except OSError:
        return None
    pooled = tab.get("pooled") or {}
    if not pooled:
        return None
    ev = item.event
    same = [j for j in radar.events if j.event.currency == ev.currency and j.event.actual_raw
            and j.label in ("BULLISH", "BEARISH") and j.event.time_utc
            and abs((j.event.time_utc - ev.time_utc).total_seconds()) <= 3600]
    if not same:
        return None
    bias = sum(j.bias for j in same)
    zmax = max(abs(getattr(j, "z_score", 0.0) or 0.0) for j in same)
    lo_e, hi_e = tab.get("edges") or (0.5, 1.5)
    size = "kecil" if zmax < lo_e else "sedang" if zmax < hi_e else "besar"
    pos, neg = sum(1 for j in same if j.bias > 0), sum(1 for j in same if j.bias < 0)
    agree = "tunggal" if len(same) == 1 else ("searah" if pos == 0 or neg == 0 else "campur")
    pick = None
    for key in (f"combo:{size}|{agree}", f"size:{size}", "semua"):
        r = pooled.get(key) or {}
        if r.get("hit") is not None and r.get("n", 0) >= 30:
            pick = (key, r)
            break
    if pick is None:
        return None
    tests = tab.get("tests") or {}
    reasons = [(size == "besar", f"Kejutan {size} (terbesar {zmax:.1f}".replace(".", ",") + "× kejutan biasa)"),
               (agree == "searah", {"tunggal": "Satu data saja",
                                    "searah": f"{len(same)} data searah",
                                    "campur": f"{len(same)} data, arahnya berlawanan"}[agree])]
    notes = []
    for name, label in (("besar_vs_kecil", "Besar kejutan"), ("searah_vs_tunggal", "Beberapa data searah")):
        t = tests.get(name) or {}
        if t.get("verdict"):
            notes.append(f"{label}: {'terbukti menaikkan peluang' if t['verdict'] == 'BERGUNA' else 'belum terbukti menaikkan peluang'}"
                         + (f" ({t['diff']:+.0f} poin)" if t.get("diff") is not None else ""))
    return {"dir": 1 if bias > 0 else -1, "hit": pick[1]["hit"], "n": pick[1]["n"], "lo": pick[1].get("lo"),
            "hi": pick[1].get("hi"), "group": pick[0], "reasons": reasons, "notes": notes}


def pair_test_cell(r: Dict[str, Any]) -> str:
    """'✓ 65% terbukti' / '≈ 47% acak' / '✗ 41% berlawanan'."""
    if not r or "hit" not in r:
        return "—"
    mark, word = {"TERBUKTI": ("✓", "terbukti"), "TERBALIK": ("✗", "berlawanan")}.get(
        r.get("verdict"), ("≈", "acak"))
    return f"{mark} {r['hit']:.0f}% {word}"


def pair_test_line(pair: str) -> str:
    """Satu baris ringkas hasil uji untuk kartu pair / Detail aset (HTML)."""
    res = (load_pair_tests().get("pairs") or {}).get(pair.replace("/", "").upper())
    if not res:
        return ""
    return (f'Uji historis: sebelum rilis <b>{esc(pair_test_cell(res.get("pre")))}</b> · jam pertama sesudah rilis '
            f'<b>{esc(pair_test_cell(res.get("post")))}</b> · masuk 1 jam sesudah '
            f'<b>{esc(pair_test_cell(res.get("after")))}</b>')


def _fmt_data(v: float, unit: str, nd: int = 1) -> str:
    u = (unit or "").upper()
    if u in ("K", "M", "B", "T"):
        div = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[u]
        x = v / div
        txt = f"{x:.0f}" if abs(x) >= 10 else f"{x:.1f}"
        return txt.replace(".", ",") + u
    if u == "%":
        return f"{v:.{nd}f}%".replace(".", ",")
    return f"{v:.{max(nd, 2)}f}".replace(".", ",")


def pre_release_plan(radar: Any, item: Any) -> Optional[Dict[str, Any]]:
    """SEBELUM rilis: arah tetap 50/50 (teruji), tetapi keyakinan SESUDAH rilis bisa direncanakan per skenario angka:
    ambang kejutan besar (perkiraan ± 1,5× kejutan biasa) → % arah benar historis kelompoknya."""
    import forex_news_engine as fne
    try:
        tab = _conf_tests(CONF_TEST_FILE.stat().st_mtime)
    except OSError:
        return None
    pooled = tab.get("pooled") or {}
    if not pooled:
        return None
    ev = item.event
    rule = fne_classify(ev.title)
    fc, unit = fne.parse_value(ev.forecast_raw)
    if fc is None:
        return None
    step = fne._surprise_step(rule, ev.title, unit, fc)
    lo_e, hi_e = tab.get("edges") or (0.5, 1.5)
    same = [j for j in radar.events if j.event.currency == ev.currency and j.event.time_utc
            and abs((j.event.time_utc - ev.time_utc).total_seconds()) <= 1800 and j.event.forecast_raw]
    hit = lambda k: (pooled.get(k) or {}).get("hit")  # noqa: E731
    freq = (tab.get("tag_freq") or {}).get(rule.key_tag) or {}
    nd = 2 if lo_e * step < 0.1 else 1
    return {"polarity": rule.polarity, "hi": _fmt_data(fc + hi_e * step, unit, nd),
            "lo": _fmt_data(fc - hi_e * step, unit, nd),
            "band_lo": _fmt_data(fc - lo_e * step, unit, nd), "band_hi": _fmt_data(fc + lo_e * step, unit, nd),
            "big": hit("size:besar"), "small": hit("size:kecil"), "combo": hit("combo:besar|searah"),
            "searah": hit("agree:searah"), "n_same": len(same), "freq_big": freq.get("besar"), "freq_n": freq.get("n")}


def render_confidence_table() -> None:
    """Ringkasan uji keyakinan sesudah rilis (news_lab CONFIDENCE) — angka yang dipakai banner Mode rilis."""
    try:
        tab = _conf_tests(CONF_TEST_FILE.stat().st_mtime)
    except OSError:
        tab = {}
    pooled = tab.get("pooled") or {}
    st.markdown('<div class="qp-section"><h3>Seberapa yakin arah sesudah rilis?</h3><span class="qp-section-sub">'
                'Persentase arah jam pertama benar, dikelompokkan menurut besar kejutan & jumlah data searah · angka ini '
                'yang tampil di banner Mode rilis</span></div>', unsafe_allow_html=True)
    if not pooled:
        st.caption("Belum dihitung — jalankan `venv\\Scripts\\python.exe news_lab.py CONFIDENCE`.")
        return
    cards = [("semua", "Semua rilis", "rata-rata"), ("size:kecil", "Kejutan kecil", "angka dekat perkiraan"),
             ("size:besar", "Kejutan besar", "≥ 1,5× kejutan biasa"), ("agree:searah", "Beberapa data searah",
                                                                        "mis. NFP + pengangguran + upah"),
             ("combo:besar|searah", "Besar + searah", "kondisi paling kuat"),
             ("combo:sedang|campur", "Sedang + berlawanan", "hindari")]
    items = []
    for key, title, sub_ in cards:
        r = pooled.get(key) or {}
        if r.get("hit") is None:
            continue
        hit = float(r["hit"])
        items.append((title, f"{hit:.0f}%", f"{sub_} · {r['n']} rilis",
                      f"Rentang kepercayaan 95%: {r.get('lo')}–{r.get('hi')}%", "good" if hit >= 75 else
                      "crit" if hit < 55 else ""))
    st.markdown(_stat_grid(items), unsafe_allow_html=True)
    t = tab.get("tests") or {}
    bits = [f"{lbl}: {v['diff']:+.0f} poin ({'terbukti' if v.get('verdict') == 'BERGUNA' else 'belum terbukti'})"
            for lbl, v in (("Kejutan besar vs kecil", t.get("besar_vs_kecil") or {}),
                           ("Data searah vs satu data", t.get("searah_vs_tunggal") or {})) if v.get("diff") is not None]
    st.caption(" · ".join(bits) + f" · periode {tab.get('period', '—')}. Hanya berlaku untuk jam pertama sesudah rilis; "
               "sebagian besar gerak terjadi di menit-menit awal. Acak = 50%.")
    render_sequence_result()
    render_forex_extra_tests()


def render_pair_test_table(ccys: List[str]) -> None:
    rep = load_pair_tests()
    pairs = rep.get("pairs") or {}
    st.markdown('<div class="qp-section"><h3>Seberapa benar arah berita per pair?</h3>'
                '<span class="qp-section-sub">Uji historis: persentase pair bergerak sesuai arah yang dihitung radar'
                '</span></div>', unsafe_allow_html=True)
    if not pairs:
        st.caption("Belum ada hasil uji. Jalankan `python news_lab.py RUN`, `XAU`, lalu `PAIRS` di folder QuantPulse.")
        return
    rows = []
    for pair, r in pairs.items():
        if pair != "XAUUSD" and not ({pair[:3], pair[3:]} & set(ccys)):
            continue
        tag_name = {"JOBS": "Tenaga kerja", "RATE": "Suku bunga"}
        best = ", ".join(f"{tag_name.get(k, k)} {v:.0f}%" for k, v in list((r.get("post_by_event") or {}).items())[:2])
        rows.append({"Pair": f"{pair[:3]}/{pair[3:]}", "Sebelum rilis": pair_test_cell(r.get("pre")),
                     "Jam pertama sesudah rilis": pair_test_cell(r.get("post")),
                     "Masuk 1 jam sesudah": pair_test_cell(r.get("after")),
                     "Paling jelas saat": best or "—", "Jumlah rilis": r.get("events", 0)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Pair": st.column_config.TextColumn("Pair", width="small", pinned=True),
        "Sebelum rilis": st.column_config.TextColumn(
            "Sebelum rilis", help="Masuk ±30 menit sebelum rilis mengikuti tebakan radar (perkiraan ekonom vs angka "
                                  "bulan lalu), keluar akhir jam rilis. ≈ acak / ✗ cenderung berlawanan = jangan diikuti."),
        "Jam pertama sesudah rilis": st.column_config.TextColumn(
            "Jam pertama sesudah rilis", help="Arah dari angka aktual vs perkiraan, diukur selama jam rilis. Benar, "
                                              "tetapi geraknya terjadi dalam menit-menit pertama — hampir tidak bisa dikejar."),
        "Masuk 1 jam sesudah": st.column_config.TextColumn(
            "Masuk 1 jam sesudah", help="Masuk 1 jam setelah rilis searah berita, tahan 24 jam. Dorongan berita sudah habis."),
        "Paling jelas saat": st.column_config.TextColumn(
            "Paling jelas saat", help="Jenis data dengan reaksi jam pertama paling konsisten untuk pair ini"),
        "Jumlah rilis": st.column_config.NumberColumn("Jumlah rilis", format="%d"),
    })
    st.caption(f"✓ terbukti = batas bawah rentang kepercayaan 95% di atas 50% · ≈ acak · ✗ berlawanan = lebih sering salah "
               f"(jangan dijadikan strategi kebalikan — belum diuji tersendiri). {esc(rep.get('note', ''))} "
               "Persentase di radar diganti label kuat/sedang/lemah karena tidak sesuai kenyataan.")

USD_PAIRS_SHOWN = ("EURUSD", "USDJPY", "GBPUSD", "XAUUSD")
CCY_USD_PAIR = {"EUR": "EURUSD", "GBP": "GBPUSD", "JPY": "USDJPY", "AUD": "AUDUSD", "CAD": "USDCAD",
                "CHF": "USDCHF", "NZD": "NZDUSD"}


def _pair_stats(pair: str, tag: str) -> Tuple[Optional[float], Optional[float]]:
    """(persen searah jam pertama, gerak tipikal %) untuk jenis data ini, atau rata-rata pair bila sampel kurang."""
    r = (load_pair_tests().get("pairs") or {}).get(pair) or {}
    t = (r.get("by_tag") or {}).get(tag) or {}
    if t:
        return t.get("hit"), t.get("move_med")
    return (r.get("post") or {}).get("hit"), r.get("move_med")


def _scenario_pairs(ccy: str, only_pair: Optional[str]) -> List[str]:
    pairs = list(USD_PAIRS_SHOWN) if ccy == "USD" else ([CCY_USD_PAIR[ccy]] if ccy in CCY_USD_PAIR else [])
    if only_pair:
        pairs = [p for p in pairs if p == only_pair] or ([only_pair] if ccy in (only_pair[:3], only_pair[3:]) else [])
    return pairs


def _move_rows(pairs: List[str], ccy_dir: int, ccy: str, tag: str) -> str:
    """Baris ringkas per pair: nama · arah · % searah historis · gerak tipikal."""
    rows = []
    for pair in pairs:
        up = ccy_dir * (1 if pair.startswith(ccy) else -1) > 0
        hit, move = _pair_stats(pair, tag)
        stat = f"{hit:.0f}% · ±{move:.2f}%" if hit is not None and move is not None else "—"
        rows.append(f'<div class="qp-rel-row"><span>{pair[:3]}/{pair[3:]}</span>'
                    f'<b class="{"qp-delta-up" if up else "qp-delta-down"}">{"▲ naik" if up else "▼ turun"}</b>'
                    f'<span class="qp-rel-stat">{stat}</span></div>')
    head = ('<div class="qp-rel-row qp-rel-rowhead"><span>Pair</span><span>Arah</span>'
            '<span class="qp-rel-stat">searah · gerak</span></div>')
    return head + "".join(rows) if rows else ""


def render_release_banner(radar: NewsRadar, ccys: Optional[List[str]] = None, only_pair: Optional[str] = None,
                          key_only: bool = False) -> None:
    """Kotak "Mode rilis": event 60 menit sebelum s.d. 60 menit sesudah rilis.
    Sebelum rilis: TIDAK ada tebakan arah (sudah diuji, acak) — hanya skenario bila angka di atas/di bawah perkiraan.
    Sesudah rilis: arah dari kejutan + statistik jam pertama + peringatan jangan mengejar."""
    if not radar or not radar.events:
        return
    now = datetime.now(timezone.utc)
    win = timedelta(minutes=RELEASE_WINDOW_MIN)
    items = [i for i in radar.events
             if i.event.time_utc and now - win <= i.event.time_utc <= now + win
             and (not ccys or i.event.currency in ccys) and (not key_only or i.event.is_key_event)
             and (not only_pair or i.event.currency in (only_pair[:3], only_pair[3:]))]
    for i in sorted(items, key=lambda x: x.event.time_utc):
        ev = i.event
        rule = fne_classify(ev.title)
        tag, ccy = rule.key_tag, ev.currency
        pairs = _scenario_pairs(ccy, only_pair)
        mins = (ev.time_utc - now).total_seconds() / 60
        name = f'{"⭐ " if ev.is_key_event else ""}{esc(ccy)} · {esc(ev.title)}'
        fc = esc(ev.forecast_raw or "—")
        if mins > 0:
            up = rule.polarity                    # arah mata uang bila angka DI ATAS perkiraan
            state, when = "pre", f"Sebelum rilis · {mins:.0f} mnt lagi"
            chips = f'<span class="qp-chip">Perkiraan {fc}</span><span class="qp-chip">Sebelumnya {esc(ev.previous_raw or "—")}</span>'
            plan = pre_release_plan(radar, i)
            plan_html = ""
            if plan and plan.get("big") is not None:
                w_up = "menguat" if up > 0 else "melemah"
                w_dn = "melemah" if up > 0 else "menguat"
                extra = ""
                if plan["n_same"] >= 2 and plan.get("combo") is not None:
                    extra = (f'<li>{plan["n_same"]} data {esc(ccy)} keluar bersamaan — bila semuanya searah & kejutannya '
                             f'besar → keyakinan <b>{plan["combo"]:.0f}%</b></li>')
                freq = (f' Data ini memberi kejutan besar <b>{plan["freq_big"]:.0f}%</b> dari {plan["freq_n"]} rilis terakhir.'
                        if plan.get("freq_big") is not None else "")
                plan_html = (
                    '<div class="qp-rel-note"><b>Rencana keyakinan sesudah angka keluar (teruji):</b><ul style="margin:4px 0 0 18px">'
                    f'<li>Aktual ≥ <b>{esc(plan["hi"])}</b> (kejutan besar) → {esc(ccy)} {w_up} · keyakinan <b>{plan["big"]:.0f}%</b></li>'
                    f'<li>Aktual ≤ <b>{esc(plan["lo"])}</b> (kejutan besar) → {esc(ccy)} {w_dn} · keyakinan <b>{plan["big"]:.0f}%</b></li>'
                    f'<li>Aktual {esc(plan["band_lo"])}–{esc(plan["band_hi"])} (dekat perkiraan) → keyakinan hanya '
                    f'<b>{plan["small"]:.0f}%</b> · lebih baik tidak ikut</li>{extra}</ul>'
                    f'<div style="color:var(--qp-muted);font-size:.85em">Sebelum angka keluar arahnya tetap 50/50.{freq} '
                    'Keyakinan = % arah jam pertama benar pada rilis serupa.</div></div>')
            body = (plan_html + '<div class="qp-rel-note"><b>Arah belum bisa ditebak (50/50)</b> — dua cara menebak sudah diuji dan '
                    'tidak lolos. Siapkan dua skenario:</div><div class="qp-rel-grid">'
                    f'<div><div class="qp-rel-sub">Aktual &gt; {fc} → {esc(ccy)} {"menguat" if up > 0 else "melemah"}</div>'
                    f'{_move_rows(pairs, up, ccy, tag)}</div>'
                    f'<div><div class="qp-rel-sub">Aktual &lt; {fc} → {esc(ccy)} {"melemah" if up > 0 else "menguat"}</div>'
                    f'{_move_rows(pairs, -up, ccy, tag)}</div></div>')
            foot = "Spread melebar ±1–2 menit sekitar rilis · gerak terjadi di menit-menit pertama."
        elif ev.actual_raw and i.label in ("BULLISH", "BEARISH"):
            d = 1 if i.label == "BULLISH" else -1
            state, when = "post", f"Sesudah rilis · {-mins:.0f} mnt lalu"
            chips = (f'<span class="qp-chip">Aktual <b>{esc(ev.actual_raw)}</b></span><span class="qp-chip">Perkiraan {fc}</span>'
                     f'<span class="qp-badge {"qp-badge-good" if d > 0 else "qp-badge-crit"}">{esc(ccy)} '
                     f'{"menguat" if d > 0 else "melemah"} · kejutan {signal_strength(i.bias)}</span>')
            body = f'<div class="qp-rel-grid qp-rel-one"><div>{_move_rows(pairs, d, ccy, tag)}</div></div>'
            cf_ = release_confidence(radar, i)
            if cf_:
                word = "menguat" if cf_["dir"] > 0 else "melemah"
                rs = "".join(f'<li>{"✔" if ok else "•"} {esc(t)}</li>' for ok, t in cf_["reasons"])
                body += (f'<div class="qp-rel-note"><b>{esc(ccy)} {word} · keyakinan {cf_["hit"]:.0f}%</b> '
                         f'<span style="color:var(--qp-muted)">(arah benar di jam pertama pada {cf_["n"]} rilis serupa, '
                         f'rentang {cf_.get("lo", "—")}–{cf_.get("hi", "—")}%)</span><ul style="margin:4px 0 0 18px">{rs}</ul>'
                         + (f'<div style="color:var(--qp-muted);font-size:.85em">{esc(" · ".join(cf_["notes"]))}</div>'
                            if cf_["notes"] else "") + '</div>')
            foot = "<b>Biasanya sudah terjadi di menit pertama — jangan kejar.</b> Masuk setelah 1 jam: acak."
        elif ev.actual_raw:
            state, when = "flat", f"Sesudah rilis · {-mins:.0f} mnt lalu"
            chips = f'<span class="qp-chip">Aktual <b>{esc(ev.actual_raw)}</b></span><span class="qp-chip">Perkiraan {fc}</span>'
            body = ""
            foot = "Hampir sesuai perkiraan → biasanya tidak ada gerak besar dari data ini."
        else:
            state, when = "wait", f"Sesudah rilis · {-mins:.0f} mnt lalu"
            chips = f'<span class="qp-chip">Perkiraan {fc}</span>'
            body = ""
            foot = "Menunggu angka aktual (dicek tiap 1 menit). Gerak awal biasanya sudah terjadi di menit pertama."
        st.markdown(f'<div class="qp-rel qp-rel-{state}"><div class="qp-rel-when">{when}</div>'
                    f'<div class="qp-rel-head"><b>{name}</b>{chips}</div>{body}'
                    f'<div class="qp-rel-foot">{foot}</div></div>', unsafe_allow_html=True)


@st.fragment(run_every=60)
def release_banner_fragment(ccys: Optional[List[str]] = None, only_pair: Optional[str] = None,
                            key_only: bool = False, include_medium: bool = False) -> None:
    """Diperbarui otomatis tiap menit tanpa memuat ulang seluruh halaman."""
    try:
        render_release_banner(get_news_radar(include_medium), ccys, only_pair, key_only)
    except Exception as exc:  # safety net UI
        st.caption(f"Mode rilis tidak tersedia: {friendly_error(exc)}")



def render_pair_news_inline(ticker: str) -> None:
    """Ringkasan News Radar untuk pair Forex di Deep-Dive."""
    try:
        radar = get_news_radar(False)
        sig = pair_news_signal(ticker, radar)
    except Exception as exc:
        st.caption(f"News Radar tidak tersedia: {exc}")
        return
    if sig is None:
        return
    release_banner_fragment(only_pair=sig.pair)
    now = datetime.now(timezone.utc)
    nxt = (f"Event berikutnya: <b>{esc(sig.next_event_title)}</b> ({esc(_countdown(sig.next_event_time, now))})"
           if sig.next_event_title else "Tidak ada event high-impact terjadwal")
    risk = {"CRITICAL": "🛑 CRITICAL", "HIGH": "⚠️ HIGH"}.get(sig.risk_level, "✓ NORMAL")
    st.markdown(
        f'<div class="qp-news-inline"><b style="color:var(--qp-text)">Radar berita</b>'
        f'{_pair_badge(sig.direction)}<span>{esc(sig.rationale)}</span>'
        f'<span>· {nxt}</span><span>· Risk: <b>{risk}</b></span></div>',
        unsafe_allow_html=True,
    )
    line = pair_test_line(sig.display)
    if line:
        st.markdown(f'<div class="qp-summary">{line}. Pakai untuk jadwal & memahami gerak harga, '
                    'bukan untuk masuk posisi.</div>', unsafe_allow_html=True)


CB_COLORS = {"Turun": "#2e9fdb", "Tahan": "#7a7a7a", "Naik": "#d0700a"}


def build_fed_prob_chart(probs: List[Any]) -> go.Figure:
    t = TOKENS
    labels = [f"FOMC {p.date}" for p in probs][::-1]
    fig = go.Figure()
    for name, attr in (("Turun", "p_cut"), ("Tahan", "p_hold"), ("Naik", "p_hike")):
        vals = [getattr(p, attr) * 100 for p in probs][::-1]
        fig.add_trace(go.Bar(
            y=labels, x=vals, name=name, orientation="h",
            marker=dict(color=CB_COLORS[name], line=dict(width=0)),
            text=[f"{v:.0f}%" if v >= 6 else "" for v in vals], textposition="inside",
            textfont=dict(color="#ffffff", size=12),
            hovertemplate="%{y}<br>" + name + ": %{x:.0f}%<extra></extra>"))
    fig.update_layout(
        barmode="stack", height=90 + 46 * len(probs), paper_bgcolor=t["surface"], plot_bgcolor=t["surface"],
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=t["text_2"], size=12),
        margin=dict(l=10, r=10, t=36, b=40), bargap=0.35,
        title=dict(text="Peluang keputusan Fed (dibanding target saat ini)", font=dict(size=13, color=t["text"]), x=0),
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0, font=dict(color=t["text"]),
                    traceorder="normal"),
        hoverlabel=dict(bgcolor=t["surface_2"], bordercolor=t["border"], font=dict(color=t["text"])),
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", gridcolor=t["grid"], tickfont=dict(color=t["text_2"]))
    fig.update_yaxes(automargin=True, tickfont=dict(color=t["text"]))
    return fig


def render_central_banks(tz: Any) -> None:
    st.markdown('<div class="qp-section"><h3>Bank sentral</h3>'
                '<span class="qp-section-sub">Suku bunga · rapat berikutnya · konsensus ekonom · peluang pasar (Fed)'
                '</span></div>', unsafe_allow_html=True)
    manual = (cbe._read_cache().get("BI") or {}).get("manual") or {}
    with st.spinner("Mengambil data bank sentral…"):
        snap = cached_cb_snapshot(st.session_state.nonce, str(manual.get("saved", "")))
    today = datetime.now(timezone.utc).date()

    def _meeting(r: Any) -> str:
        if not r.next_meeting:
            return "—"
        try:
            d = datetime.fromisoformat(r.next_meeting)
            dd = d.astimezone(tz) if d.tzinfo else d
            days = (dd.date() - today).days
            when = dd.strftime("%d %b %Y") + (dd.strftime(" %H:%M") if d.tzinfo else "")
            return f"{when} · {'hari ini' if days == 0 else f'{days} hari lagi' if days > 0 else 'baru lewat'}"
        except Exception:
            return r.next_meeting[:10]

    rows = []
    for r in snap.rates:
        chg = (f"{'+' if r.last_change[1] > 0 else '−'}{abs(int(r.last_change[1]))} bp · {r.last_change[0]}"
               if r.last_change else "—")
        rows.append({
            "Bank": f"{r.bank.flag} {r.bank.name}", "Mata uang": r.bank.currency,
            "Suku bunga": r.rate_text, "Perubahan terakhir": chg, "Rapat berikutnya": _meeting(r),
            "Konsensus": (r.consensus["label"] + f" → {r.consensus['forecast']:.2f}%") if r.consensus else "—",
            "Sumber": f"{r.source or '—'}" + ("" if r.status in ("LIVE",) else f" · {r.status.lower()}"),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={
                     "Bank": st.column_config.TextColumn("Bank sentral", width="medium"),
                     "Suku bunga": st.column_config.TextColumn("Suku bunga", help="Suku bunga acuan saat ini"),
                     "Perubahan terakhir": st.column_config.TextColumn(
                         "Perubahan terakhir", help="bp = basis poin; 25 bp = 0,25%. + naik (mata uang cenderung "
                                                    "menguat) · − turun (cenderung melemah)"),
                     "Rapat berikutnya": st.column_config.TextColumn("Rapat berikutnya", width="medium"),
                     "Konsensus": st.column_config.TextColumn(
                         "Konsensus", help="Perkiraan ekonom dari kalender ForexFactory — hanya tersedia ±2 minggu "
                                           "sebelum rapat. Bukan probabilitas pasar."),
                     "Sumber": st.column_config.TextColumn("Sumber", width="small")})

    c1, c2 = st.columns([1.15, 1], gap="medium")
    with c1:
        st.markdown("**🇺🇸 The Fed — peluang pasar**")
        if snap.fed_probs:
            st.plotly_chart(build_fed_prob_chart(snap.fed_probs), width="stretch", theme=None,
                            config={"displaylogo": False, "displayModeBar": False})
            detail = " · ".join(f"{p.date}: " + ", ".join(f"{k}% {v:.0%}" for k, v in sorted(p.probs.items()))
                                for p in snap.fed_probs)
            st.caption(f"{snap.fed_note} Kisaran target: {detail}. Jadwal FOMC dari daftar internal — cek "
                       "federalreserve.gov bila ragu.")
        else:
            st.info(snap.fed_note)
    with c2:
        bi = next((r for r in snap.rates if r.bank.key == "BI"), None)
        st.markdown("**🇮🇩 Bank Indonesia — faktor pendorong**")
        if bi is not None:
            st.markdown(f'<div class="qp-kv"><span>BI-Rate</span><b>{esc(bi.rate_text)}</b></div>'
                        f'<div class="qp-kv"><span>RDG berikutnya</span><b>{esc(_meeting(bi))}</b></div>',
                        unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(snap.bi_drivers), hide_index=True, width="stretch",
                     column_config={"faktor": "Faktor", "nilai": "Nilai", "arah": "Arah untuk BI"})
        st.caption("BI tidak punya pasar futures suku bunga → **tidak ada probabilitas pasar**. "
                   "Faktor di atas hanya membantu membaca arah, bukan peluang.")
        with st.expander("Isi manual BI-Rate / jadwal RDG"):
            st.caption("Dipakai bila halaman bi.go.id tidak bisa dibaca, atau untuk mengisi jadwal RDG.")
            m1, m2 = st.columns(2)
            rate_in = m1.number_input("BI-Rate (%)", min_value=0.0, max_value=20.0, step=0.25,
                                      value=float(manual.get("rate") or (bi.rate if bi and bi.rate else 5.0)),
                                      key="bi_manual_rate")
            nxt_default = None
            try:
                nxt_default = date.fromisoformat(str(manual.get("next"))[:10]) if manual.get("next") else None
            except ValueError:
                nxt_default = None
            next_in = m2.date_input("Tanggal RDG berikutnya", value=nxt_default, key="bi_manual_next")
            if st.button("Simpan", key="bi_manual_save"):
                cbe.save_manual_bi(rate_in, next_in.isoformat() if next_in else None)
                st.toast("Data BI tersimpan.", icon="🏦")
                st.rerun()
    if snap.errors:
        with st.expander(icon=":material/warning:", label=f"{len(snap.errors)} sumber gagal (memakai cache bila ada)"):
            st.dataframe(pd.DataFrame([{"Sumber": k, "Error": v} for k, v in snap.errors.items()]),
                         hide_index=True, width="stretch")


# =============================================================================
# BERITA PASAR (Google News RSS) — informasi, tidak memengaruhi skor
# =============================================================================

@st.cache_data(ttl=900, show_spinner=False, max_entries=4)
def cached_market_news(days: int, nonce: int) -> Any:
    return mnews.get_market_news(days=days)


@st.cache_data(ttl=900, show_spinner=False, max_entries=64)
def cached_ticker_news(ticker: str, nonce: int) -> Any:
    return mnews.get_ticker_news(ticker)


def _ago(iso: Optional[str]) -> str:
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(iso)
    except Exception:
        return "—"
    mins = (datetime.now(timezone.utc) - dt).total_seconds() / 60
    if mins < 60:
        return f"{max(mins, 0):.0f} mnt lalu"
    if mins < 48 * 60:
        return f"{mins / 60:.0f} jam lalu"
    return dt.astimezone(WITA).strftime("%d %b")


def _news_rows_html(items: List[Any], show_cat: bool = True) -> str:
    rows = []
    for n in items:
        title = esc(n.title[:160])
        if n.url:
            title = f'<a href="{esc(n.url)}" target="_blank" style="color:var(--qp-text)">{title}</a>'
        flag = (f'<span class="qp-badge qp-badge-warn" title="Kata kunci: {esc(", ".join(n.reasons))}">⚠️ '
                f'{esc(n.reasons[0] if n.reasons else "penting")}</span> ' if n.important else "")
        cat = f' · {esc(n.category)}' if show_cat else ""
        rows.append(f'<div class="qp-kv" style="gap:14px;align-items:flex-start"><span>{flag}{title}</span>'
                    f'<span style="white-space:nowrap;color:var(--qp-muted)">{esc(n.source[:24])}{cat} · '
                    f'{esc(_ago(n.published))}</span></div>')
    return "".join(rows)


def _feed_status_note(feed: Any) -> str:
    if feed.status == "CACHE":
        return f" · ⚠️ feed tidak bisa diakses, menampilkan salinan {esc(str(feed.fetched or '')[:16])} UTC"
    if feed.errors:
        return f" · {len(feed.errors)} kategori gagal dimuat"
    return ""


@st.cache_data(ttl=1800, show_spinner=False, max_entries=2)
def cached_trends(nonce: int) -> Any:
    return ntr.get_trends()


def _code_status(code: str, v2s: Dict[str, Any]) -> str:
    sc = v2s.get(f"{code}.JK")
    if not sc:
        return code
    q = sc["quintile"]
    mark = "✅" if q >= 4 else ("⚠️" if q == 1 else "·")
    return f"{code} {mark}Q{q}"


def render_news_trends() -> None:
    st.markdown('<div class="qp-section"><h3>Tren berita</h3>'
                '<span class="qp-section-sub">Tema, sektor & saham paling ramai diberitakan · 7 hari vs 7 hari '
                'sebelumnya · otomatis tanpa AI</span></div>', unsafe_allow_html=True)
    with st.spinner("Menganalisis tren berita (±20–40 detik pertama kali)…"):
        rep = cached_trends(st.session_state.nonce)
    if not rep.themes or rep.n_recent == 0:
        st.warning("Tren berita tidak tersedia saat ini. "
                   + "; ".join(f"{k}: {v}" for k, v in list(rep.errors.items())[:2]))
        return
    live = load_v2_live().get(AssetClass.IDX.value)
    v2s = live.scores if live is not None else {}

    def _chg(n_recent: int, n_prev: Optional[int]) -> str:
        if not rep.prev_available or n_prev is None:
            return "—"
        if n_prev == 0:
            return "baru" if n_recent else "—"
        return f"{(n_recent / n_prev - 1) * 100:+.0f}%"

    trows = []
    for t in rep.themes:
        if t.n_recent == 0:
            continue
        h = t.headlines[0] if t.headlines else None
        trows.append({
            "Tema": t.label, "Berita 7h": t.n_recent, "vs minggu lalu": _chg(t.n_recent, t.n_prev),
            "Nada judul": f"{t.tone_label} (+{t.pos} / −{t.neg})",
            "Sektor": t.sector,
            "Saham terkait": ", ".join(_code_status(c, v2s) for c in t.tickers) or "—",
            "Catatan": t.note, "Judul terbaru": h.title if h else "", "_url": h.url if h else "",
        })
    st.markdown(f'<div class="qp-summary"><b>{rep.n_recent}</b> berita 7 hari terakhir'
                + (f" · <b>{rep.n_prev}</b> berita 7 hari sebelumnya" if rep.prev_available
                   else " · data minggu lalu tidak tersedia (perubahan tidak dihitung)")
                + (f" · ⚠️ {len(rep.errors)} kueri gagal" if rep.errors else "") + "</div>",
                unsafe_allow_html=True)
    tdf = pd.DataFrame(trows)
    if not tdf.empty:
        tdf["Link"] = tdf["_url"]
        st.dataframe(tdf, hide_index=True, width="stretch", height=min(38 + 35 * len(tdf), 460),
                     column_order=["Tema", "Berita 7h", "vs minggu lalu", "Nada judul", "Sektor", "Saham terkait",
                                   "Judul terbaru", "Link", "Catatan"],
                     column_config={
                         "Berita 7h": st.column_config.ProgressColumn(
                             "Jumlah berita · 7 hari", min_value=0, max_value=int(tdf["Berita 7h"].max()), format="%d",
                             help="Jumlah judul berita 7 hari terakhir yang membahas tema ini"),
                         "vs minggu lalu": st.column_config.TextColumn(
                             "Naik/turun vs minggu lalu", help="Perubahan JUMLAH berita dibanding 7 hari sebelumnya "
                                                               "(bukan perubahan harga). + = makin ramai dibahas."),
                         "Nada judul": st.column_config.TextColumn(
                             "Nada judul", help="Hitungan kata di judul: +positif (naik, menguat, rekor) / −negatif "
                                                "(turun, anjlok, melemah). Judul netral tidak dihitung."),
                         "Link": st.column_config.LinkColumn("Link", display_text="buka"),
                         "Saham terkait": st.column_config.TextColumn(
                             "Saham terkait", width="large",
                             help="Pemetaan umum tema → saham (bukan hasil uji). ✅/⚠️/· = Status Skor Kekuatan saat ini"),
                         "Catatan": st.column_config.TextColumn("Arah dampak umum", width="large"),
                     })

    krows = []
    for k in rep.tickers[:15]:
        h = k.headlines[0]
        krows.append({"Saham": _code_status(k.code, v2s), "Disebut 7h": k.n_recent,
                      "Minggu lalu": k.n_prev if rep.prev_available else None,
                      "Nada": f"+{k.pos}/−{k.neg}", "Judul terbaru": h.title, "Link": h.url})
    if krows:
        st.markdown("**Saham paling sering disebut di judul berita**")
        st.dataframe(pd.DataFrame(krows), hide_index=True, width="stretch",
                     height=min(38 + 35 * len(krows), 460),
                     column_config={"Link": st.column_config.LinkColumn("Link", display_text="buka"),
                                    "Saham": st.column_config.TextColumn("Saham", help="Status Skor Kekuatan saat ini: "
                                                                         "✅ Q4–Q5 (kuat) · ⚠️ Q1 (lemah) · · Q2–Q3"),
                                    "Disebut 7h": st.column_config.NumberColumn(
                                        "Disebut · 7 hari", format="%d", help="Jumlah judul yang menyebut saham ini"),
                                    "Minggu lalu": st.column_config.NumberColumn("Minggu lalu", format="%d"),
                                    "Nada": st.column_config.TextColumn(
                                        "Nada", help="+positif / −negatif dari kata di judul yang menyebut saham ini")})
    st.caption("Otomatis tanpa AI: tema & saham dicocokkan dari kata di judul, \"nada\" = hitungan kata positif vs "
               "negatif (bisa keliru, mis. \"net sell turun\" terbaca negatif). Pemetaan tema → saham adalah "
               "pengetahuan pasar umum, bukan hasil uji, dan berita tidak mengubah Skor Kekuatan. Ramai diberitakan "
               "≠ akan naik — pakai sebagai peta perhatian, lalu cek Status & Deep-Dive.")


def render_market_news() -> None:
    st.markdown('<div class="qp-section"><h3>Berita pasar</h3>'
                '<span class="qp-section-sub">IHSG · MSCI/FTSE · OJK & BI · asing & rupiah · komoditas · crypto — '
                'Google News, 7 hari</span></div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2.6, 1, 0.8], vertical_alignment="bottom")
    cats = c1.multiselect("Kategori", list(mnews.MARKET_QUERIES), default=list(mnews.MARKET_QUERIES),
                          key="mn_cats")
    only_imp = c2.toggle("Hanya ⚠️ penting", value=False, key="mn_imp",
                         help="Judul yang memuat kata kunci penggerak pasar: MSCI/FTSE, rebalancing, suspensi, "
                              "BI-Rate, OJK, free float, akuisisi, right issue, buyback, IPO, aliran asing, dll.")
    if c3.button("⟳ Muat ulang", key="mn_refresh", width="stretch"):
        mnews.clear_cache()
        cached_market_news.clear()
    with st.spinner("Mengambil berita…"):
        feed = cached_market_news(7, st.session_state.nonce)
    if not feed.items:
        st.warning("Berita tidak bisa diambil saat ini. "
                   + "; ".join(f"{k}: {v}" for k, v in list(feed.errors.items())[:2]))
        return
    items = [n for n in feed.items if (not cats or n.category in cats) and (n.important or not only_imp)]
    n_imp = sum(1 for n in feed.items if n.important)
    st.markdown(f'<div class="qp-summary"><b>{len(items)}</b> berita ditampilkan · <b>{n_imp}</b> bertanda ⚠️ penting'
                f'{_feed_status_note(feed)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="qp-card" style="padding:10px 16px">{_news_rows_html(items[:40])}</div>',
                unsafe_allow_html=True)
    st.caption("⚠️ = penyaring kata kunci di judul, bukan penilaian dampak. Berita tidak mengubah Skor Kekuatan dan "
               "pengaruhnya ke harga belum diuji — baca sumber aslinya sebelum bertindak.")


def render_ticker_news(ticker: str) -> None:
    """Berita terbaru untuk satu saham/koin di Deep-Dive (14 hari)."""
    try:
        feed = cached_ticker_news(ticker, st.session_state.nonce)
    except Exception as exc:  # get_ticker_news tidak seharusnya raise
        st.caption(f"Berita tidak tersedia: {exc}")
        return
    label, _q = mnews.ticker_query(ticker)
    if not feed.items:
        st.caption(f"Tidak ada berita {esc(label)} dalam 14 hari terakhir"
                   + (" (feed tidak bisa diakses)." if feed.errors else "."))
        return
    n_imp = sum(1 for n in feed.items if n.important)
    with st.expander(f"Berita {label} · {len(feed.items)} dalam 14 hari"
                     + (f" · ⚠️ {n_imp} penting" if n_imp else ""), expanded=n_imp > 0):
        st.markdown(f'<div style="padding:2px 4px">{_news_rows_html(feed.items, show_cat=False)}</div>'
                    f'<div style="color:var(--qp-muted);font-size:0.78rem;margin-top:6px">Google News · '
                    f'pencarian nama ticker bisa memuat berita yang tidak terkait{_feed_status_note(feed)}</div>',
                    unsafe_allow_html=True)


def render_news_radar() -> None:

    c1, c2, c3, c4 = st.columns([1.1, 2.4, 1, 1], vertical_alignment="bottom")
    tz_name = c1.selectbox("Zona waktu", list(DISPLAY_TIMEZONES.keys()), index=1, key="news_tz")
    ccys = c2.multiselect("Mata uang", list(MAJOR_CURRENCIES), default=list(MAJOR_CURRENCIES), key="news_ccy")
    key_only = c3.toggle("Key events saja", value=False, key="news_key_only",
                         help="Hanya FOMC, Rate Decision, statement bank sentral, NFP, CPI/PCE, dan PPI")
    include_medium = c4.toggle("Sertakan Medium", value=False, key="news_medium",
                               help="Tambahkan event Medium impact ke perhitungan bias")
    tz = DISPLAY_TIMEZONES[tz_name]
    ccys = ccys or list(MAJOR_CURRENCIES)

    with st.spinner("Mengambil economic calendar…"):
        radar = get_news_radar(include_medium)
    now = datetime.now(timezone.utc)

    status_cls = {FeedStatus.LIVE: "qp-badge-good", FeedStatus.CACHED: "qp-badge-warn"}.get(radar.status, "qp-badge-crit")
    st.markdown(
        f'<div class="qp-asset-head"><span class="qp-badge {status_cls}">● {esc(radar.status.value)}</span>'
        f'<span class="qp-chip">Sumber: {esc(radar.source)}</span>'
        f'<span class="qp-chip">Diambil: {esc(_fmt_time(radar.fetched_at, tz))}</span>'
        f'<span class="qp-chip">{len(radar.events)} event {"High+Medium" if include_medium else "High"} impact</span>'
        f'<span class="qp-chip">{radar.total_records} record feed</span></div>',
        unsafe_allow_html=True,
    )
    for err in radar.errors:
        st.caption(f"⚠️ {friendly_error(err) if 'Error' in str(err) or 'HTTP' in str(err) else err}",
                   help=str(err))
    release_banner_fragment(ccys=list(ccys), key_only=key_only, include_medium=include_medium)

    try:
        render_central_banks(tz)
    except Exception as exc:  # safety net UI
        st.caption(f"Panel Bank Sentral gagal dimuat: {exc}")

    # ---- Risk Management Warning ----
    st.markdown('<div class="qp-section"><h3>Peringatan risiko</h3>'
                '<span class="qp-section-sub">Diurutkan dari paling kritis</span></div>', unsafe_allow_html=True)
    shown = [w for w in radar.warnings if not w.currencies or set(w.currencies) & set(ccys)]
    urgent = [w for w in shown if w.level in ("CRITICAL", "HIGH")]
    rest = [w for w in shown if w not in urgent[:3]]

    def _warn_html(w: Any) -> str:
        when = f" · {_fmt_time(w.event_time, tz)}" if w.event_time else ""
        return (f'<div class="qp-warn qp-warn-{esc(w.level)}"><div class="qp-warn-title">'
                f'{NEWS_LEVEL_ICON.get(w.level, "•")} {esc(w.level)} — {esc(w.title)}{esc(when)}</div>'
                f'<div class="qp-warn-msg">{esc(w.message)}</div></div>')

    if urgent:
        st.markdown("".join(_warn_html(w) for w in urgent[:3]), unsafe_allow_html=True)
    else:
        st.markdown('<div class="qp-warn qp-warn-INFO"><div class="qp-warn-title">✓ Tidak ada risiko berita '
                    'mendesak</div><div class="qp-warn-msg">Tidak ada rilis high-impact dalam 24 jam ke depan '
                    'untuk mata uang terpilih.</div></div>', unsafe_allow_html=True)
    if rest:
        with st.expander(f"Lihat semua catatan risiko ({len(rest)} lainnya)"):
            st.markdown("".join(_warn_html(w) for w in rest), unsafe_allow_html=True)

    if not radar.ok:
        st.markdown('<div class="qp-empty">Economic calendar tidak dapat dimuat. Coba <b>Refresh Data</b> '
                    'beberapa saat lagi (feed publik membatasi frekuensi permintaan).</div>',
                    unsafe_allow_html=True)
        return

    # ---- Currency Impact Signals (satu meter, detail di tooltip) ----
    st.markdown('<div class="qp-section"><h3>Dampak berita per mata uang</h3>'
                '<span class="qp-section-sub">Arah & kekuatan sinyal berita (bukan peluang) · arahkan kursor ke bar '
                'untuk driver & event berikutnya</span></div>', unsafe_allow_html=True)
    st.plotly_chart(build_strength_meter(radar, ccys, now), width="stretch", theme=None,
                    config={"displaylogo": False, "displayModeBar": False})
    lines = []
    for c in ccys:
        for d in driver_reasons(radar, c, 1):
            arrow = "▲" if d["word"] == "menguat" else "▼"
            lines.append(f'<div class="qp-mean"><b>{esc(c)} {arrow} {esc(d["word"])}</b> — {esc(d["title"])}: '
                         f'{esc(d["why"])} · <span style="color:var(--qp-muted)">{esc(d["conf"])}</span></div>')
    if lines:
        with st.expander(f"Alasan arah tiap mata uang ({len(lines)})", icon=":material/help:", expanded=True):
            st.markdown("".join(lines), unsafe_allow_html=True)

    # ---- Pair Direction Signals ----
    st.markdown('<div class="qp-section"><h3>Arah pair dari berita</h3>'
                '<span class="qp-section-sub">Konteks, bukan sinyal masuk · USD kuat → USD/XXX condong naik, '
                'XXX/USD condong turun</span></div>', unsafe_allow_html=True)
    pairs_all = [p for p in radar.pairs if p.base in ccys or p.quote in ccys]
    n_neutral = sum(1 for p in pairs_all if p.direction == "NEUTRAL")
    show_neutral = st.toggle(f"Tampilkan pair NEUTRAL ({n_neutral})", value=False, key="news_show_neutral")
    pairs = [p for p in pairs_all if show_neutral or p.direction != "NEUTRAL"]
    if not pairs:
        st.markdown('<div class="qp-empty">Belum ada pair dengan arah BUY/SELL yang jelas dari kalender.</div>',
                    unsafe_allow_html=True)
    word = {"STRONG": "menguat", "WEAK": "melemah"}
    for start in range(0, len(pairs), 4):
        cols = st.columns(4, gap="small")
        for col, p in zip(cols, pairs[start:start + 4]):
            o = radar.outlooks.get(p.driver)
            driver = (f"{p.driver} {word[o.label]}" if o and o.label in word else "tidak ada pendorong jelas")
            risk_cls, risk_txt = {"CRITICAL": ("qp-badge-crit", "Rilis < 2 jam"),
                                  "HIGH": ("qp-badge-warn", "Event penting < 24 jam")}.get(
                p.risk_level, ("qp-badge-neutral", "Tenang"))
            nxt = (f"{esc(p.next_event_title)} · {esc(_countdown(p.next_event_time, now))}"
                   if p.next_event_title else "—")
            strength = signal_strength(p.net_score) if p.direction != "NEUTRAL" else "—"
            col.markdown(
                f'<div class="qp-news-card"><div class="qp-news-head"><span class="qp-news-ccy">{esc(p.display)}</span>'
                f'{_pair_badge(p.direction)}</div>'
                f'<div class="qp-kv"><span>Dorongan berita</span><b>{esc(strength)}</b></div>'
                f'<div class="qp-kv"><span>Penggerak</span><b>{esc(driver)}</b></div>'
                f'<div class="qp-kv"><span>Berikutnya</span><b>{nxt}</b></div>'
                f'<div style="margin-top:10px"><span class="qp-badge {risk_cls}">{risk_txt}</span></div></div>',
                unsafe_allow_html=True,
            )

    render_pair_test_table(ccys)
    render_confidence_table()

    # ---- High Impact Calendar Table ----
    st.markdown('<div class="qp-section"><h3>Kalender berita penting</h3>'
                f'<span class="qp-section-sub">Waktu dalam {esc(tz_name)}</span></div>', unsafe_allow_html=True)
    t1, t2 = st.columns(2)
    show_past = t1.toggle("Tampilkan juga yang sudah rilis", value=True, key="news_show_past")
    cal_detail = t2.toggle("Kolom detail (kategori, dasar hitung, penjelasan)", value=False, key="news_cal_detail")
    events = [i for i in radar.events if i.event.currency in ccys and (not key_only or i.event.is_key_event)
              and (show_past or i.event.time_utc >= now)]
    if not events:
        st.markdown('<div class="qp-empty">Tidak ada event sesuai filter.</div>', unsafe_allow_html=True)
    else:
        basis_txt = {"ACTUAL vs FORECAST": "Aktual vs perkiraan", "FORECAST vs PREVIOUS": "Perkiraan vs sebelumnya",
                     "EVENT RISK": "Risiko event (tanpa angka)"}

        def _status(i: Any) -> str:
            if i.event.time_utc and i.event.time_utc > now:
                return "⏳ Belum rilis"
            return "✅ Sudah rilis" if i.event.actual_raw else "🕒 Aktual belum ada"

        table = pd.DataFrame([{
            "Waktu": i.event.time_utc.astimezone(tz).strftime("%d %b %H:%M") if i.event.time_utc else "—",
            "Kapan": _countdown(i.event.time_utc, now),
            "Mata uang": i.event.currency,
            "Event": ("⭐ " if i.event.is_key_event else "") + i.event.title,
            "Kategori": i.event.category.value.title(),
            "Perkiraan": i.event.forecast_raw or "—",
            "Sebelumnya": i.event.previous_raw or "—",
            "Aktual": i.event.actual_raw or "—",
            "Dasar hitung": basis_txt.get(i.basis.value, i.basis.value),
            "Perkiraan dampak": _news_impact_label(i),
            "Status": _status(i),
            "Penjelasan": i.explanation,
        } for i in events])
        basic_cols = ["Waktu", "Kapan", "Mata uang", "Event", "Perkiraan", "Sebelumnya", "Aktual",
                      "Perkiraan dampak", "Status"]
        st.dataframe(
            table, hide_index=True, width="stretch", height=min(38 + 35 * len(table), 520),
            column_order=list(table.columns) if cal_detail else basic_cols,
            column_config={
                "Waktu": st.column_config.TextColumn("Waktu", width=100, help=f"Jadwal rilis ({tz_name})"),
                "Kapan": st.column_config.TextColumn("Kapan", width=110),
                "Mata uang": st.column_config.TextColumn("Ccy", width=55, help="Mata uang"),
                "Event": st.column_config.TextColumn("Event", width=230, pinned=True,
                                                     help="⭐ = event utama (FOMC, suku bunga, NFP, CPI/PCE, PPI)"),
                "Perkiraan": st.column_config.TextColumn(
                    "Perkiraan", width=80, help="Forecast: angka yang diperkirakan ekonom sebelum rilis"),
                "Sebelumnya": st.column_config.TextColumn(
                    "Sebelumnya", width=95, help="Previous: angka rilis periode sebelumnya"),
                "Aktual": st.column_config.TextColumn(
                    "Aktual", width=70, help="Angka yang benar-benar dirilis. Kosong = sumber belum memuatnya."),
                "Perkiraan dampak": st.column_config.TextColumn(
                    "Dampak", width=190,
                    help="Arah mata uang akibat event ini + kekuatan sinyalnya (kuat/sedang/lemah — bukan peluang; "
                         "uji historis: arah benar ±68% hanya dalam ±1 jam setelah rilis). Sebelum rilis dihitung dari perkiraan vs "
                         "sebelumnya (sudah diperhitungkan pasar → bobot dikurangi); sesudah rilis dari aktual vs perkiraan."),
                "Status": st.column_config.TextColumn(
                    "Status", width=150, help="🕒 Aktual belum ada = sudah lewat, tapi sumber belum memuat angkanya"),
                "Dasar hitung": st.column_config.TextColumn("Dasar hitung", width="medium"),
                "Penjelasan": st.column_config.TextColumn("Penjelasan", width="large"),
            },
        )
        st.caption("Cara baca: Perkiraan lebih tinggi dari Sebelumnya pada data inflasi/suku bunga/tenaga kerja "
                   "biasanya membuat mata uang itu menguat (pengangguran & klaim sebaliknya). ⭐ = event utama; PPI "
                   "selalu disertakan walau berlabel Medium.")

    with st.expander("Metodologi Forex News Radar"):
        st.markdown(
            "- **Sumber**: feed kalender publik ForexFactory (minggu ini + minggu depan), cache 30 menit, "
            "fallback ke cache lokal terakhir.\n"
            "- **Bias event** = polaritas × tanh(z / 1.5); z = (aktual − forecast) / surprise tipikal. "
            "Tanpa angka aktual dipakai (forecast − previous) dengan diskon 0.6 karena sudah di-price-in.\n"
            "- **PPI** (producer price) diperlakukan sebagai leading indicator inflasi: key event, bobot 0.75, "
            "selalu disertakan walau berlabel Medium.\n"
            "- **Polaritas**: inflasi (CPI/PCE/PPI)/suku bunga/GDP/NFP lebih tinggi = bullish; unemployment/claims lebih tinggi = bearish.\n"
            "- **Skor mata uang** = rata-rata berbobot (bobot importance × waktu) → STRONG ≥ +0.15, WEAK ≤ −0.15.\n"
            "- **Arah pair**: net = skor(BASE) − skor(QUOTE) → BUY ≥ +0.15, SELL ≤ −0.15, selain itu NEUTRAL.\n"
            "- News Radar **tidak** mengubah Skor Setup screener; gunakan sebagai filter konfirmasi & risiko."
        )


# =============================================================================
# BACKTEST & CALIBRATION
# =============================================================================

BT_CLASSES = {"IDX": "🇮🇩 Saham IDX", "CRYPTO": "🪙 Crypto", "FOREX": "💱 Forex"}


COMPONENT_VERDICT = {"BERGUNA": "✅ BERGUNA", "NOISE": "⚠️ NOISE", "TERBALIK": "🔻 TERBALIK"}
SETUP_VERDICT_LABEL = {
    "EDGE ROBUST": "🏆 EDGE ROBUST",
    "EDGE TERVALIDASI": "✅ EDGE TERVALIDASI", "GAGAL OUT-OF-SAMPLE": "❌ GAGAL OUT-OF-SAMPLE",
    "TIDAK ADA EDGE": "⛔ TIDAK ADA EDGE", "SAMPEL KURANG": "⏳ SAMPEL KURANG",
}


SETUP_SERIES_COLORS = {"TREND_PULLBACK": "#2e9fdb", "BREAKOUT": "#d0700a", "RANGE_REVERSAL": "#c23cdb"}


EXIT_MODE_COLORS = {"FIXED": "#2e9fdb", "TRAIL": "#d0700a"}


V2_VERDICT_STYLE = {
    "LOLOS": "qp-badge-good", "LEMAH": "qp-badge-warn",
    "TIDAK LOLOS": "qp-badge-crit", "SAMPEL KURANG": "qp-badge-neutral",
}


def _v2_bar_layout(fig: go.Figure, title: str, y_suffix: str = "", y_format: str = "") -> go.Figure:
    t = TOKENS
    fig.update_layout(
        barmode="group", bargap=0.3, bargroupgap=0.08, height=360, paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"], font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=t["text_2"], size=12),
        margin=dict(l=60, r=10, t=40, b=70),
        title=dict(text=title, font=dict(size=13, color=t["text"]), x=0),
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="left", x=0, font=dict(color=t["text"])),
        hoverlabel=dict(bgcolor=t["surface_2"], bordercolor=t["border"], font=dict(color=t["text"])),
    )
    fig.update_yaxes(ticksuffix=y_suffix, tickformat=y_format, gridcolor=t["grid"], zeroline=False,
                     automargin=True, tickfont=dict(color=t["text_2"]))
    fig.update_xaxes(tickfont=dict(color=t["text_2"]))
    return fig


def build_v2_fold_chart(folds: pd.DataFrame) -> go.Figure:
    t = TOKENS
    fig = go.Figure()
    period = [f"P{int(k)}" for k in folds["fold"]]
    span = [f"{a} → {b}" for a, b in zip(folds["start"], folds["end"])]
    for col, name, color in (("ic_base", "Momentum 120 hari (pembanding)", t["s_rsi"]),
                             ("ic_model", "Model", t["accent"])):
        fig.add_trace(go.Bar(x=period, y=folds[col], name=name, customdata=span,
                             marker=dict(color=color, line=dict(width=0), cornerradius=4),
                             hovertemplate="%{customdata}<br>IC %{y:.3f}<extra>" + name + "</extra>"))
    fig.add_hline(y=0, line=dict(color=t["muted"], width=1))
    fig.add_hline(y=TARGET_IC, line=dict(color=t["good"], width=1, dash="dash"),
                  annotation_text=f"target {TARGET_IC:.2f}", annotation_position="top left",
                  annotation_font=dict(color=t["text_2"], size=11))
    return _v2_bar_layout(fig, "Rank IC per periode (out-of-sample)", y_format=".2f")


def build_v2_quintile_chart(q: pd.DataFrame, horizon: int) -> go.Figure:
    t = TOKENS
    fig = go.Figure()
    for col, name, color in (("baseline", "Momentum 120 hari", t["s_rsi"]), ("model", "Model", t["accent"])):
        fig.add_trace(go.Bar(x=q["quintile"], y=q[col], name=name,
                             marker=dict(color=color, line=dict(width=0), cornerradius=4),
                             hovertemplate="%{x}: %{y:+.2f}%<extra>" + name + "</extra>"))
    fig.add_hline(y=0, line=dict(color=t["muted"], width=1))
    return _v2_bar_layout(fig, f"Rata-rata return {horizon} hari per kelompok skor (Q1 terendah → Q5 tertinggi)",
                          y_suffix="%")


def render_score_v2(cls: str, tickers: List[str]) -> None:
    st.markdown('<div class="qp-section"><h3>Skor Kekuatan · model terlatih (1d)</h3>'
                '<span class="qp-section-sub">Apakah skor bisa mengurutkan aset dengan benar di data baru?</span></div>',
                unsafe_allow_html=True)
    horizon = DEFAULT_HORIZON["1d"]
    v1, v2 = st.columns([2, 1], vertical_alignment="bottom")
    v1.caption(f"Memakai kelas aset & universe di atas ({len(tickers)} instrumen), timeframe 1d, horizon {horizon} hari. "
               "16 fitur angka → regresi logistik, dilatih ulang tiap 63 hari, dinilai hanya di data yang belum "
               "pernah dilihat model. Tidak mengubah skor screener."
               + {"IDX": " Saham IDX: + 3 fitur foreign flow BEI (unduhan pertama ±1.200 hari bursa, ±5–15 menit).",
                  "CRYPTO": " Crypto: + 3 fitur funding rate perpetual (unduhan pertama ±2–6 menit)."}.get(cls, ""))
    run = v2.button("▶ Latih & uji Skor Kekuatan", width="stretch", key="v2_run")
    if run:
        bar = st.progress(0.0, text="Memuat histori…")

        def _p(done: int, total: int, ticker: str) -> None:
            bar.progress(done / total, text=f"Histori {ticker} ({done}/{total})")

        try:
            def _fp(done: int, total: int, day: str) -> None:
                bar.progress(done / total, text=f"{sm.EXTRA_NAME.get(cls, 'Data tambahan')} {day} ({done}/{total}) "
                                                "— sekali saja, lalu tersimpan")

            rep = run_score_model(tickers, "1d", horizon, progress=_p, flow_progress=_fp)
        except Exception as exc:  # run_score_model tidak seharusnya raise
            st.error(f"Skor Kekuatan gagal: {exc}")
            rep = None
        finally:
            bar.empty()
        if rep is not None:
            st.session_state["v2_report"] = rep

    rep: Optional[ScoreModelReport] = st.session_state.get("v2_report")
    if rep is None:
        return
    m, b = rep.summary.get("model", {}), rep.summary.get("baseline", {})
    if not m or m.get("mean_ic") is None:
        st.warning("Sampel belum cukup untuk menilai model. " + " ".join(rep.notes + list(rep.errors.values())[:3]))
        return

    verdict = m.get("verdict", "—")
    rec = {"model": "Pakai model Skor Kekuatan", "baseline": "Pakai momentum sederhana"}.get(rep.recommended or "",
                                                                                "Belum layak menggantikan skor screener")
    st.markdown(
        f'<div class="qp-asset-head"><span class="qp-badge {V2_VERDICT_STYLE.get(verdict, "qp-badge-neutral")}">'
        f'{esc(verdict)}</span><span class="qp-chip">{esc(rep.key)} · {rep.n_assets} aset</span>'
        f'<span class="qp-chip">Out-of-sample {esc(rep.oos_start or "")} → {esc(rep.oos_end or "")}</span>'
        f'<span class="qp-chip">Momentum 120h: {esc(b.get("verdict", "—"))}</span>'
        + (f'<span class="qp-chip">Tanpa {esc(sm.EXTRA_NAME.get(rep.asset_class, "data tambahan").lower())}: '
           f'IC {nf["mean_ic"]:+.3f} · {esc(nf.get("verdict", ""))}</span>'
           if (nf := rep.summary.get("model_no_flow") or {}).get("mean_ic") is not None else "") +
        f'<span class="qp-chip">{esc(rec)}</span></div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rank IC rata-rata", f"{m['mean_ic']:+.3f}",
              f"momentum {b['mean_ic']:+.3f}" if b.get("mean_ic") is not None else None, delta_color="off",
              help=f"Korelasi urutan skor vs return {horizon} hari ke depan, per tanggal. 0 = acak; target ≥ {TARGET_IC}.")
    k2.metric("Batas bawah CI 90%", f"{m['ci_lo']:+.3f}", f"batas atas {m['ci_hi']:+.3f}", delta_color="off",
              help="Batas bawah harus > 0 agar tidak sekadar kebetulan.")
    k3.metric("Stabilitas", f"{m['folds_pos']}/{m['folds_valid']} periode", help="Periode dengan IC positif. Target ≥ 4/5.")
    k4.metric(f"Q5 net / {horizon} hari", f"{m['q5_net']:+.2f}%", f"vs rata-rata universe {m['q5_excess']:+.2f}%",
              delta_color="off", help="Return 20% aset berskor tertinggi setelah biaya round-trip.")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        if not rep.folds.empty:
            st.plotly_chart(build_v2_fold_chart(rep.folds), width="stretch", theme=None,
                            config={"displaylogo": False, "displayModeBar": False})
    with c2:
        if not rep.quintiles.empty:
            st.plotly_chart(build_v2_quintile_chart(rep.quintiles, horizon), width="stretch", theme=None,
                            config={"displaylogo": False, "displayModeBar": False})
    st.caption(f"Skor yang bagus: batang emas konsisten di atas garis target, dan Q1→Q5 naik bertahap. "
               f"AUC model {m['auc']:.3f} (0.50 = acak).")

    if not rep.features.empty:
        fv = rep.features.copy()
        fv["stabil"] = [f"{int(p)}/{int(v)}" for p, v in zip(fv["folds_pos"], fv["folds_valid"])]
        with st.expander("Kontribusi tiap fitur", expanded=False):
            st.dataframe(
                fv[["label", "ic_oos", "stabil", "coef"]], hide_index=True, width="stretch",
                column_config={
                    "label": "Fitur",
                    "ic_oos": st.column_config.NumberColumn("IC sendiri", format="%+.3f",
                                                            help="Rank IC fitur ini sendirian (out-of-sample)"),
                    "stabil": st.column_config.TextColumn("Periode positif"),
                    "coef": st.column_config.NumberColumn("Bobot model", format="%+.3f",
                                                          help="Bobot di model final (fitur saling berkorelasi, "
                                                               "jadi baca bersama IC sendiri)"),
                })
    for n in rep.notes:
        st.caption(f"ℹ️ {n}")
    if rep.errors:
        with st.expander(icon=":material/warning:", label=f"{len(rep.errors)} instrumen gagal / dilewati"):
            st.dataframe(pd.DataFrame([{"Ticker": k, "Error": v} for k, v in rep.errors.items()]),
                         hide_index=True, width="stretch")


EVS_COLORS = {"POSITIF": "good", "NEGATIF": "crit"}


# =============================================================================
# TIMING LAB (setup & stop loss untuk saham Q5 Skor Kekuatan)
# =============================================================================

TIMING_VERDICT_COLOR = {"LEBIH BAIK": "good", "MELINDUNGI": "good", "LEBIH BURUK": "crit", "MERUGIKAN": "crit",
                        "LOLOS": "good", "SETARA STRATEGI": "warn"}


def build_timing_diff_chart(df: pd.DataFrame, title: str) -> go.Figure:
    """Selisih rata-rata per putaran vs pembanding, dengan CI 90%."""
    t = TOKENS
    d = df[df["diff"].notna()].iloc[::-1]
    colors = [t[TIMING_VERDICT_COLOR.get(v, "muted")] for v in d["verdict"]]
    fig = go.Figure(go.Bar(
        y=d["label"], x=d["diff"], orientation="h", marker=dict(color=colors, line=dict(width=0)),
        error_x=dict(type="data", symmetric=False, array=(d["ci_hi"] - d["diff"]).tolist(),
                     arrayminus=(d["diff"] - d["ci_lo"]).tolist(), color=t["text"], thickness=1.2, width=4),
        customdata=np.stack([d["ci_lo"], d["ci_hi"], d["verdict"]], axis=-1),
        hovertemplate="%{y}<br>selisih %{x:+.2f}% per putaran<br>CI 90%: %{customdata[0]:+.2f} … "
                      "%{customdata[1]:+.2f}<br>%{customdata[2]}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=t["border"], width=1))
    fig.update_layout(
        height=90 + 48 * len(d), paper_bgcolor=t["surface"], plot_bgcolor=t["surface"], showlegend=False,
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=t["text_2"], size=12),
        margin=dict(l=10, r=10, t=36, b=36), bargap=0.4,
        title=dict(text=title, font=dict(size=13, color=t["text"]), x=0),
        hoverlabel=dict(bgcolor=t["surface_2"], bordercolor=t["border"], font=dict(color=t["text"])))
    fig.update_xaxes(ticksuffix="%", gridcolor=t["grid"], zeroline=False, tickfont=dict(color=t["text_2"]))
    fig.update_yaxes(automargin=True, tickfont=dict(color=t["text"]))
    return fig


def _timing_table(df: pd.DataFrame, cols: Dict[str, Any]) -> None:
    st.dataframe(df[[c for c in cols if c in df.columns]], hide_index=True, width="stretch",
                 column_config=cols)


def render_timing_lab(cls: str, tickers: List[str]) -> None:
    st.markdown('<div class="qp-section"><h3>Timing Lab · setup & stop loss</h3>'
                '<span class="qp-section-sub">Untuk saham Q5 Skor Kekuatan: perlu tunggu setup? stop loss mana?'
                '</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    c1.caption(f"Memakai {len(tickers)} instrumen di atas, 1d, putaran 20 hari, biaya "
               f"{tlab.bt.DEFAULT_COST_PCT.get(cls, 0.2):.2f}% per posisi. Skor Kekuatan dihitung ulang "
               "out-of-sample (sama seperti ujinya). Kriteria lolos ditetapkan sebelum tes — lihat README. "
               "±2–5 menit. Pakai Universe **Besar** agar sama dengan Skor Kekuatan di screener.")
    run = c2.button("▶ Jalankan Timing Lab", width="stretch", key="tl_run")
    if run:
        bar = st.progress(0.0, text="Memuat histori…")

        def _p(done: int, total: int, ticker: str) -> None:
            bar.progress(done / total, text=f"Histori {ticker} ({done}/{total}) — lalu menghitung…")

        try:
            st.session_state["tl_report"] = tlab.run_timing_lab(tickers, progress=_p)
        except Exception as exc:  # run_timing_lab tidak seharusnya raise
            st.error(f"Timing Lab gagal: {exc}")
        finally:
            bar.empty()

    rep = st.session_state.get("tl_report")
    if rep is None or rep.asset_class != cls:
        saved = tlab.load_saved(cls)
        if not saved:
            st.markdown('<div class="qp-empty">Tekan <b>Jalankan Timing Lab</b>.</div>', unsafe_allow_html=True)
            return
        timing, stops, summ, notes = (pd.DataFrame(saved["timing"]), pd.DataFrame(saved["stops"]),
                                      saved["summary"], saved.get("notes", []))
        edge = pd.DataFrame(saved.get("edge") or [])
        st.caption(f"Hasil tersimpan {esc(saved.get('created', '')[:16].replace('T', ' '))} UTC.")
    else:
        timing, stops, summ, notes = rep.timing, rep.stops, rep.summary, rep.notes
        edge = rep.edge
        for e in list(rep.errors.values())[:1]:
            st.caption(f"⚠️ {len(rep.errors)} instrumen gagal dimuat (mis. {esc(e[:80])}).")
    if timing.empty:
        st.warning("Sampel tidak cukup. " + " ".join(notes))
        return

    rt, rs = summ.get("recommended_timing", "DIRECT"), summ.get("recommended_stop", "NONE")
    st.markdown(
        f'<div class="qp-summary">Out-of-sample {esc(summ.get("start"))} → {esc(summ.get("end"))} · '
        f'{summ.get("n_rounds")} tanggal putaran · rata-rata {summ.get("avg_q5_per_round")} saham Q5 · '
        f'<b>Saran timing: {esc(tlab.TIMING_RULES.get(rt, rt).replace(" (pembanding)", ""))}</b> · '
        f'<b>Saran stop: {esc(tlab.STOP_RULES.get(rs, rs).replace(" (pembanding)", ""))}</b></div>', unsafe_allow_html=True)

    pct = {"format": "%+.2f%%"}
    t1, t2 = st.columns(2)
    with t1:
        st.plotly_chart(build_timing_diff_chart(timing, "Tes 1 · timing vs langsung beli"), width="stretch",
                        config={"displayModeBar": False})
        _timing_table(timing, {
            "label": st.column_config.TextColumn("Aturan"),
            "avg_round": st.column_config.NumberColumn("Rata² / putaran", **pct),
            "invested": st.column_config.NumberColumn("Terbeli", format="%.0f%%",
                                                      help="Porsi saham Q5 yang akhirnya dibeli"),
            "diff": st.column_config.NumberColumn("Selisih", **pct),
            "folds": st.column_config.TextColumn("Periode +"),
            "verdict": st.column_config.TextColumn("Vonis")})
    with t2:
        st.plotly_chart(build_timing_diff_chart(stops, "Tes 2 · stop loss vs tanpa SL"), width="stretch",
                        config={"displayModeBar": False})
        _timing_table(stops, {
            "label": st.column_config.TextColumn("Aturan"),
            "avg_round": st.column_config.NumberColumn("Rata² / putaran", **pct),
            "worst5": st.column_config.NumberColumn("5% terburuk", **pct,
                                                    help="Rata-rata 5% putaran paling rugi"),
            "diff": st.column_config.NumberColumn("Selisih", **pct),
            "folds": st.column_config.TextColumn("Periode +"),
            "verdict": st.column_config.TextColumn("Vonis")})
    st.caption("Vonis: **LEBIH BAIK** = selisih positif, CI 90% di atas 0, positif ≥4/5 periode · "
               "**TIDAK TERBUKTI / TIDAK BEDA** = tidak bisa dibedakan dari kebetulan · **LEBIH BURUK / MERUGIKAN** = "
               "terbukti lebih jelek · **MELINDUNGI** = rata-rata tidak terbukti berubah, tetapi 5% putaran terburuk "
               "membaik ≥1 poin. Aturan yang tidak LEBIH BAIK/MELINDUNGI sebaiknya tidak dijadikan syarat.")
    render_sl_edge(edge, summ)
    for n in notes:
        st.caption("• " + esc(n))


def render_sl_edge(edge: pd.DataFrame, summ: Dict[str, Any]) -> None:
    """Tes 3 · apakah SL menghapus keunggulan Q5 atas saham acak?"""
    st.markdown('<div class="qp-section"><h3>Tes 3 · SL vs keunggulan Q5</h3>'
                '<span class="qp-section-sub">Q5 dibanding SEMUA aset di tanggal yang sama, dengan SL yang sama</span>'
                '</div>', unsafe_allow_html=True)
    if edge is None or edge.empty:
        st.caption("Belum ada hasil — jalankan ulang Timing Lab (Tes 3 ditambahkan 22 Okt 2026).")
        return
    pick = summ.get("sl_choice")
    st.markdown(f'<div class="qp-summary"><b>Pilihan SL: {esc(tlab.STOP_RULES.get(pick, str(pick)))}</b> · '
                f'{esc(summ.get("sl_reason") or "")}</div>', unsafe_allow_html=True)
    chart = edge.rename(columns={"edge": "diff"}).assign(
        verdict=edge["status"].map({"MENJAGA + MELINDUNGI": "LEBIH BAIK", "MELEMAHKAN KEUNGGULAN": "MERUGIKAN"}))
    g1, g2 = st.columns([1, 1.3])
    with g1:
        st.plotly_chart(build_timing_diff_chart(chart, "Keunggulan Q5 vs acak per putaran (CI 90%)"),
                        width="stretch", config={"displayModeBar": False})
    with g2:
        pct = {"format": "%+.2f%%"}
        st.dataframe(edge[[c for c in ("label", "q5_avg", "rand_avg", "edge", "folds", "kept_pct", "worst5", "status")
                           if c in edge.columns]], hide_index=True, width="stretch", column_config={
            "label": st.column_config.TextColumn("Aturan SL"),
            "q5_avg": st.column_config.NumberColumn("Q5 / putaran", **pct),
            "rand_avg": st.column_config.NumberColumn("Acak / putaran", **pct),
            "edge": st.column_config.NumberColumn("Keunggulan", **pct),
            "folds": st.column_config.TextColumn("Periode +"),
            "kept_pct": st.column_config.NumberColumn("Sisa keunggulan", format="%.0f%%",
                                                      help="Keunggulan dengan SL ÷ keunggulan tanpa SL"),
            "worst5": st.column_config.NumberColumn("5% terburuk Q5", **pct),
            "status": st.column_config.TextColumn("Status")})
    st.caption("Aturan ditetapkan sebelum tes: MENJAGA = sisa keunggulan ≥ 50% dan Q5 tetap terbukti "
               "mengalahkan acak (CI 90% bawah > 0); MELINDUNGI = 5% putaran terburuk membaik ≥ 1 poin. Pilihan = SL ATR paling ketat yang "
               "MENJAGA + MELINDUNGI; bila tidak ada → 3×ATR dengan lot kecil. Lot selalu diatur agar rugi bila kena "
               "SL ≈ 1% modal (SL lebih longgar = lot lebih sedikit).")


def render_regime_lab(cls: str, tickers: List[str]) -> None:
    st.markdown('<div class="qp-section"><h3>Regime Lab · kondisi pasar & kalender</h3>'
                '<span class="qp-section-sub">Perlu pegang kas saat pasar buruk, atau hindari beli menjelang FOMC / '
                'RDG BI?</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    c1.caption(f"Pembanding = strategi sekarang: beli semua Q5, SL {rlab.STOP_ATR:g}×ATR, jual hari ke-20, biaya "
               f"{tlab.bt.DEFAULT_COST_PCT.get(cls, 0.2):.2f}%. Kondisi dibaca di close hari sinyal. "
               + ("Saham IDX: IHSG < SMA200 · IHSG −5%/20 hari · rupiah −2%/20 hari · FOMC · RDG BI (bi.go.id). "
                  if cls == "IDX" else "Crypto: BTC < SMA200 · BTC −10%/20 hari · FOMC. ")
               + "Pakai Universe Besar. ±3–6 menit.")
    run = c2.button("▶ Jalankan Regime Lab", width="stretch", key="rl_run")
    if run:
        bar = st.progress(0.0, text="Memuat histori…")

        def _p(done: int, total: int, ticker: str) -> None:
            bar.progress(done / total, text=f"Histori {ticker} ({done}/{total}) — lalu kondisi pasar & kalender…")

        try:
            st.session_state["rl_report"] = rlab.run_regime_lab(tickers, progress=_p)
        except Exception as exc:  # run_regime_lab tidak seharusnya raise
            st.error(f"Regime Lab gagal: {exc}")
        finally:
            bar.empty()

    rep = st.session_state.get("rl_report")
    if rep is None or rep.asset_class != cls:
        saved = rlab.load_saved(cls)
        if not saved:
            st.markdown('<div class="qp-empty">Tekan <b>Jalankan Regime Lab</b>.</div>', unsafe_allow_html=True)
            return
        table, summ, notes = pd.DataFrame(saved["table"]), saved["summary"], saved.get("notes", [])
        st.caption(f"Hasil tersimpan {esc(saved.get('created', '')[:16].replace('T', ' '))} UTC.")
    else:
        table, summ, notes = rep.table, rep.summary, rep.notes
        for e in list(rep.errors.values())[:1]:
            st.caption(f"⚠️ {len(rep.errors)} instrumen gagal dimuat (mis. {esc(e[:80])}).")
    if table.empty:
        st.warning("Sampel tidak cukup. " + " ".join(notes))
        return
    rec = summ.get("recommended", "BASE")
    rec_txt = ("tidak ada aturan yang memperbaiki — tetap strategi sekarang" if rec == "BASE"
               else rlab.RULE_LABELS.get(rec, rec))
    st.markdown(f'<div class="qp-summary">Out-of-sample {esc(summ.get("start"))} → {esc(summ.get("end"))} · '
                f'{summ.get("n_rounds")} tanggal putaran · <b>Saran: {esc(rec_txt)}</b></div>',
                unsafe_allow_html=True)
    g1, g2 = st.columns([1, 1.25])
    with g1:
        st.plotly_chart(build_timing_diff_chart(table, "Selisih vs strategi sekarang (per putaran)"),
                        width="stretch", config={"displayModeBar": False})
    with g2:
        pct = {"format": "%+.2f%%"}
        st.dataframe(table[[c for c in ("label", "avg_round", "worst5", "cash_share", "diff", "folds", "verdict")
                            if c in table.columns]], hide_index=True, width="stretch", column_config={
            "label": st.column_config.TextColumn("Aturan"),
            "avg_round": st.column_config.NumberColumn("Rata² / putaran", **pct),
            "worst5": st.column_config.NumberColumn("5% terburuk", **pct),
            "cash_share": st.column_config.NumberColumn("Putaran kas/tunda", format="%.0f%%",
                                                        help="Porsi tanggal ketika aturan membuat Anda pegang kas atau menunda"),
            "diff": st.column_config.NumberColumn("Selisih", **pct),
            "folds": st.column_config.TextColumn("Periode +"),
            "verdict": st.column_config.TextColumn("Vonis")})
    st.caption("Vonis sama dengan Timing Lab. Aturan kas/skip baru LEBIH BAIK atau MELINDUNGI bila juga mengalahkan "
               "melewatkan putaran secara acak dengan porsi yang sama (setara memperkecil ukuran posisi). Uji data acak: ±1–3% salah vonis per aturan — satu aturan yang "
               "lolos tipis tetap perlu dicek ulang setelah latih ulang berikutnya.")
    for n in notes:
        st.caption("• " + esc(n))


def build_event_chart(summ: pd.DataFrame) -> go.Figure:
    t = TOKENS
    d = summ.dropna(subset=["mean_ar"]).sort_values("mean_ar")
    colors = [t[EVS_COLORS[v]] if v in EVS_COLORS else t["s_rsi"] for v in d["verdict"]]
    fig = go.Figure(go.Bar(
        y=[f"{i} {l}" for i, l in zip(d["icon"], d["label"])], x=d["mean_ar"], orientation="h",
        marker=dict(color=colors, line=dict(width=0), cornerradius=4),
        error_x=dict(type="data", symmetric=False, array=(d["ci_hi"] - d["mean_ar"]).fillna(0),
                     arrayminus=(d["mean_ar"] - d["ci_lo"]).fillna(0), color=t["text_2"], thickness=1.2, width=4),
        customdata=np.stack([d["n"], d["verdict"], d["ci_lo"].fillna(np.nan), d["ci_hi"].fillna(np.nan)], axis=1),
        hovertemplate="%{y}<br>%{x:+.2f}% vs saham lain<br>CI %{customdata[2]:+.2f} … %{customdata[3]:+.2f}"
                      "<br>n=%{customdata[0]} · %{customdata[1]}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=t["muted"], width=1))
    fig.update_layout(
        height=max(260, 46 * len(d) + 80), paper_bgcolor=t["surface"], plot_bgcolor=t["surface"],
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=t["text_2"], size=12),
        margin=dict(l=10, r=20, t=40, b=40), showlegend=False,
        title=dict(text=f"Return {ce.PRIMARY_HORIZON} hari setelah pengumuman vs saham lain (CI 90%)",
                   font=dict(size=13, color=t["text"]), x=0),
        hoverlabel=dict(bgcolor=t["surface_2"], bordercolor=t["border"], font=dict(color=t["text"])),
    )
    fig.update_xaxes(ticksuffix="%", gridcolor=t["grid"], zeroline=False, tickfont=dict(color=t["text_2"]))
    fig.update_yaxes(automargin=True, tickfont=dict(color=t["text"]))
    return fig


def render_event_study() -> None:
    st.markdown('<div class="qp-section"><h3>Event Study Katalis · Saham IDX</h3>'
                '<span class="qp-section-sub">Apakah buyback, right issue, insider, dll. diikuti return lebih baik '
                'dari saham lain?</span></div>', unsafe_allow_html=True)
    e0, e1, e2 = st.columns([1, 1, 1], vertical_alignment="bottom")
    uni_key = e0.selectbox("Universe IDX", ["EXTENDED", "LARGE"], key="evs_universe",
                           format_func=lambda u: (f"Diperluas ({len(EXTENDED_UNIVERSE['IDX'])})" if u == "EXTENDED"
                                                  else f"Besar ({len(LARGE_UNIVERSE['IDX'])})"))
    uni = (LARGE_UNIVERSE if uni_key == "LARGE" else EXTENDED_UNIVERSE).get("IDX", [])
    since = e1.selectbox("Data sejak", ["2019-01-01", "2021-01-01", "2023-01-01"], key="evs_since",
                         help="Histori harga 1d ±6 tahun; event sebelum itu otomatis tidak dihitung.")
    run = e2.button("▶ Jalankan Event Study", width="stretch", key="evs_run")
    st.caption(f"Universe IDX {len(uni)} saham. Unduhan pertama pengumuman BEI ±2–6 menit; "
               "setelah itu tersimpan di `.qp_cache/idx_ann/` dan hanya diperbarui. Entry = open hari bursa setelah "
               "pengumuman.")
    if run:
        bar = st.progress(0.0, text="Mengunduh pengumuman BEI…")

        def _p(done: int, total: int, ticker: str) -> None:
            bar.progress(done / total, text=f"{ticker} ({done}/{total})")

        try:
            rep = ce.run_event_study(uni, since=since, progress=_p)
        except Exception as exc:  # run_event_study tidak seharusnya raise
            st.error(f"Event study gagal: {exc}")
            rep = None
        finally:
            bar.empty()
        if rep is not None:
            st.session_state["evs_report"] = rep
            if rep.saved:
                ce.clear_cache()
                st.toast("Event study tersimpan — Deep-Dive menampilkan efek historis tiap katalis.", icon="🗂️")

    rep = st.session_state.get("evs_report")
    if rep is None:
        return
    if rep.summary.empty:
        st.warning("Event study tidak menghasilkan data. " + " ".join(rep.notes))
        if rep.errors:
            st.caption(f"Contoh error: {next(iter(rep.errors.values()))}")
        return
    summ = rep.summary
    s20 = summ[(summ["horizon"] == ce.PRIMARY_HORIZON) & (summ["n"] > 0)]
    n_pos = int((s20["verdict"] == "POSITIF").sum())
    n_neg = int((s20["verdict"] == "NEGATIF").sum())
    st.markdown(
        f'<div class="qp-asset-head"><span class="qp-chip">{rep.n_tickers} saham · sejak {esc(rep.since)}</span>'
        f'<span class="qp-chip">{int(rep.events.shape[0])} event setelah dedupe</span>'
        f'<span class="qp-badge {"qp-badge-good" if n_pos else "qp-badge-neutral"}">{n_pos} positif</span>'
        f'<span class="qp-badge {"qp-badge-crit" if n_neg else "qp-badge-neutral"}">{n_neg} negatif</span>'
        f'<span class="qp-chip">{rep.elapsed_s:.0f} detik</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.2], gap="medium")
    with c1:
        st.plotly_chart(build_event_chart(s20), width="stretch", theme=None,
                        config={"displaylogo": False, "displayModeBar": False})
    with c2:
        view = s20[["icon", "label", "n", "mean_ar", "ci_lo", "hit", "half_1", "half_2", "pre_20", "verdict"]].copy()
        view["jenis"] = view["icon"] + " " + view["label"]
        st.dataframe(
            view[["jenis", "n", "mean_ar", "ci_lo", "hit", "half_1", "half_2", "pre_20", "verdict"]],
            hide_index=True, width="stretch",
            column_config={
                "jenis": "Katalis", "n": "Event",
                "mean_ar": st.column_config.NumberColumn("Rata² vs pasar", format="%+.2f%%"),
                "ci_lo": st.column_config.NumberColumn("CI bawah", format="%+.2f%%"),
                "hit": st.column_config.NumberColumn("Menang", format="percent",
                                                     help="Porsi event dengan return di atas saham lain"),
                "half_1": st.column_config.NumberColumn("Paruh awal", format="%+.2f%%"),
                "half_2": st.column_config.NumberColumn("Paruh akhir", format="%+.2f%%"),
                "pre_20": st.column_config.NumberColumn("20h sebelum", format="%+.2f%%",
                                                        help="Kenaikan sebelum pengumuman (info sudah bocor/terantisipasi?)"),
                "verdict": "Verdict",
            })
    st.caption("POSITIF/NEGATIF hanya bila CI 90% tidak memotong 0, ≥30 event, dan arahnya sama di paruh awal & akhir. "
               "‘20h sebelum’ besar = harga sudah bergerak sebelum pengumuman.")
    with st.expander("Semua horizon (1 · 5 · 20 · 60 hari)"):
        full = summ[summ["n"] > 0].copy()
        full["jenis"] = full["icon"] + " " + full["label"]
        st.dataframe(full[["jenis", "horizon", "n", "mean_ar", "ci_lo", "ci_hi", "mean_ret", "verdict"]],
                     hide_index=True, width="stretch",
                     column_config={"jenis": "Katalis", "horizon": "Hari", "n": "Event",
                                    "mean_ar": st.column_config.NumberColumn("vs pasar", format="%+.2f%%"),
                                    "ci_lo": st.column_config.NumberColumn("CI bawah", format="%+.2f%%"),
                                    "ci_hi": st.column_config.NumberColumn("CI atas", format="%+.2f%%"),
                                    "mean_ret": st.column_config.NumberColumn("Return mentah", format="%+.2f%%"),
                                    "verdict": "Verdict"})
    for n in rep.notes:
        st.caption(f"ℹ️ {n}")
    if rep.errors:
        with st.expander(icon=":material/warning:", label=f"{len(rep.errors)} saham dengan data tidak lengkap"):
            st.dataframe(pd.DataFrame([{"Ticker": k, "Catatan": v} for k, v in rep.errors.items()]),
                         hide_index=True, width="stretch")


def render_calibration(cls: str) -> None:
    """Peluang historis per kuintil untuk model tersimpan (dipakai kartu Keputusan). Bobot model tidak diubah."""
    section("Peluang historis per kuintil", "Dasar angka peluang di kartu Keputusan · out-of-sample · tanpa SL · sebelum biaya")
    cal = calib_for(cls)
    if cal:
        rows = [{"Kuintil": f"Q{q}", "Di atas median % (acak 50)": r["beat"], "Naik %": r["up"],
                 "Selisih vs rata-rata %": r["excess"], "Median %": r["median"], "10% terburuk ≤ %": r["p10"],
                 "Sampel": r["n"]} for q, r in sorted(cal.get("by_q", {}).items())]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Periode uji {' → '.join(cal.get('oos') or [])} · {cal.get('n_dates', '?')} tanggal · "
                   f"{cal.get('n_assets', '?')} aset · {cal.get('note', '')}. Crypto: angka cenderung terlalu bagus "
                   "(universe = koin yang masih ada sekarang).")
    else:
        st.caption("Belum dihitung untuk model ini.")
    if st.button("Hitung ulang peluang historis", key=f"cal_run_{cls}", icon=":material/calculate:",
                 help="Walk-forward yang sama dengan uji; hanya menyimpan statistik. Bobot model (aturan beku) tidak berubah."):
        bar = st.progress(0.0, text="Memuat histori…")
        res = sm.calibrate_saved(cls, progress=lambda i, n, t: bar.progress(i / max(n, 1), text=f"Histori {t} ({i}/{n})"))
        bar.empty()
        if res.get("ok"):
            st.success("Peluang historis tersimpan.")
            st.rerun()
        else:
            st.error(f"Gagal: {res.get('error')}")


def render_backtest_tab(enforce: bool, redistribute: bool) -> None:
    """Uji yang masih dipakai aturan sekarang: Skor Kekuatan, Timing Lab, Regime Lab, event study."""
    section("Uji model", "Latih ulang Skor Kekuatan & uji timing — dipakai saat pemeliharaan (Jan 2027)")
    c1, c2 = st.columns([1.2, 1.4], vertical_alignment="bottom")
    cls = c1.selectbox("Kelas aset", list(BT_CLASSES.keys()), format_func=lambda k: BT_CLASSES[k], key="bt_class")
    universe = c2.selectbox(
        "Universe", ["PRESET", "EXTENDED"] + (["LARGE"] if cls in LARGE_UNIVERSE else []),
        format_func=lambda u: {"PRESET": f"Preset ({len(PRESET_UNIVERSE.get(cls, []))})",
                               "EXTENDED": f"Diperluas ({len(EXTENDED_UNIVERSE.get(cls, []))})",
                               "LARGE": f"Besar ({len(LARGE_UNIVERSE.get(cls, []))})"}[u],
        key="bt_universe", help="Universe lebih besar = lebih banyak sampel → hasil lebih andal (lebih lama).")
    tickers = {"EXTENDED": EXTENDED_UNIVERSE, "LARGE": LARGE_UNIVERSE}.get(universe, PRESET_UNIVERSE).get(cls, [])
    render_score_v2(cls, tickers)
    if cls in V2_CLASSES:
        render_calibration(cls)
        render_timing_lab(cls, tickers)
        render_regime_lab(cls, tickers)
    render_event_study()
    render_edge_lab()


def render_edge_lab() -> None:
    """Batch uji Januari 2027 (dijalankan lewat CLI karena lama). Hasil hanya info sampai diputuskan saat pemeliharaan."""
    section("Edge Lab · batch uji Januari 2027",
            "Horizon 60 hari · insider · keluar cepat · crypto 4 jam · batch menu: radar saham kecil, radar crypto, "
            "COT emas · berikutnya: 🌏 asing akumulasi & konfirmasi volume")
    st.code("venv\\Scripts\\python.exe edge_lab.py HORIZON IDX CRYPTO\n"
            "venv\\Scripts\\python.exe edge_lab.py INSIDER-DATA   (lama, bisa dilanjutkan)\n"
            "venv\\Scripts\\python.exe edge_lab.py INSIDER\n"
            "venv\\Scripts\\python.exe edge_lab.py EXIT IDX CRYPTO\n"
            "venv\\Scripts\\python.exe edge_lab.py INTRADAY\n"
            "venv\\Scripts\\python.exe edge_lab.py MENU   (GOLDCOT · CRYPTOFEES · SMALLCAP)\n"
            "venv\\Scripts\\python.exe edge_lab.py NEXT   (FOREIGN · VOLCONF IDX CRYPTO)\n"
            "venv\\Scripts\\python.exe edge_lab.py SQUEEZE   (🧨 short squeeze crypto)\n"
            "venv\\Scripts\\python.exe edge_lab.py SQUEEZE-OOS   (konfirmasi 'tertinggal' 2021–2023)\n"
            "venv\\Scripts\\python.exe edge_lab.py SUBMENU   (SMALLQ · TVL · CRYPTOMOM)", language="text")
    data = edge_lab.load_saved()
    lines = edge_lab._summary_lines(data)
    if not lines:
        st.markdown('<div class="qp-empty">Belum ada hasil — jalankan perintah di atas.</div>', unsafe_allow_html=True)
        return
    st.code("\n".join(lines), language="text")
    st.caption("Syarat lolos tiap uji ditulis di edge_lab.py sebelum dijalankan. Hasil tidak mengubah aturan beli sampai "
               "pemeliharaan Januari 2027 (lihat README → Perawatan).")


# =============================================================================
# MAIN
# =============================================================================

# =============================================================================
# F2 FUNDAMENTAL (value investing — snapshot Yahoo Finance, BELUM teruji seperti Skor Kekuatan)
# =============================================================================

FUND_COLUMN_CONFIG = {
    "Lolos": st.column_config.TextColumn("✓", width="small",
                                         help="✓ lolos filter · ⏳ lolos tapi Skor Kekuatan masih Q1 (tren turun) — tunggu"),
    "Ticker": st.column_config.TextColumn("Ticker", width="small"),
    "Nama": st.column_config.TextColumn("Nama"),
    "Sektor": st.column_config.TextColumn("Sektor"),
    "Harga": st.column_config.NumberColumn("Harga", format="%,.0f"),
    "Mcap (T)": st.column_config.NumberColumn("Mcap (T)", format="%,.1f", help="Kapitalisasi pasar, triliun Rupiah"),
    "P/E": st.column_config.NumberColumn("P/E", format="%.1f", help="Harga / laba per saham 12 bulan terakhir"),
    "PBV": st.column_config.NumberColumn("PBV", format="%.2f", help="Harga / nilai buku per saham"),
    "ROE %": st.column_config.NumberColumn("ROE %", format="%.1f",
                                           help="Laba bersih ÷ ekuitas. Makin tinggi = modal makin produktif (>15% bagus)"),
    "DER": st.column_config.NumberColumn("DER", format="%.2f",
                                         help="Utang / ekuitas (x). Kosong untuk bank — tidak bermakna"),
    "Div %": st.column_config.NumberColumn("Div %", format="%.2f", help="Dividend yield 12 bulan terakhir"),
    "Net margin %": st.column_config.NumberColumn("Net margin %", format="%.1f",
                                                  help="Laba bersih ÷ pendapatan — sisa laba dari tiap Rp100 penjualan"),
    "Rev growth %": st.column_config.NumberColumn("Rev growth %", format="%.1f", help="Pertumbuhan pendapatan YoY"),
    "EPS growth %": st.column_config.NumberColumn("EPS growth %", format="%.1f", help="Pertumbuhan laba YoY"),
    "Skor Kekuatan": st.column_config.ProgressColumn("Skor Kekuatan", min_value=0, max_value=100, format="%.0f",
                                               help="Timing teknikal teruji (0–100). Hindari Q1 = 'pisau jatuh'"),
    "Peringkat": st.column_config.TextColumn("Peringkat", help="Urutan Skor Kekuatan · Q5 teratas … Q1 terbawah"),
    "Catatan": st.column_config.TextColumn("Catatan", help="Lap. USD / Rugi / Bank/keuangan / Data minim"),
}


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=4)
def cached_fundamentals(tickers: Tuple[str, ...], nonce: int, force: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    bar = st.progress(0.0, text="Mengambil data fundamental…")

    def _p(done: int, total: int, t: str) -> None:
        bar.progress(done / max(total, 1), text=f"Fundamental {t} ({done}/{total}) — sekali per hari, lalu tersimpan")

    try:
        return fe.load_fundamentals(list(tickers), progress=_p, force=force)
    finally:
        bar.empty()


def build_value_map(df: pd.DataFrame, passed: pd.Series, coe: Optional[float] = None) -> go.Figure:
    """Peta PBV × ROE: kanan-bawah = mahal & kurang produktif, kiri-atas = murah & produktif."""
    t = TOKENS
    d = df.assign(_pass=passed.reindex(df.index).fillna(False)).dropna(subset=["pbv", "roe"])
    d = d[(d["pbv"] <= 15) & (d["roe"].between(-30, 80))]
    fig = go.Figure()
    for is_pass, color, name, size in ((False, t["muted"], "Tidak lolos", 7), (True, t["accent"], "Lolos filter", 11)):
        sub = d[d["_pass"] == is_pass]
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["pbv"], y=sub["roe"], mode="markers+text" if is_pass else "markers", name=name,
            text=sub["ticker"].str.replace(".JK", "", regex=False) if is_pass else None,
            textposition="top center", textfont=dict(color=t["text"], size=11),
            marker=dict(color=color, size=size, opacity=1.0 if is_pass else 0.55, line=dict(width=0)),
            customdata=np.stack([sub["ticker"], sub["pe"].astype(float), sub["div_yield"].astype(float)], axis=-1),
            hovertemplate="<b>%{customdata[0]}</b><br>PBV %{x:.2f} · ROE %{y:.1f}%<br>"
                          "P/E %{customdata[1]:.1f} · Div %{customdata[2]:.2f}%<extra></extra>"))
    if coe:
        xmax = float(max(d["pbv"].max() if not d.empty else 3.0, 3.0))
        fig.add_trace(go.Scatter(x=[0, xmax], y=[0, xmax * coe], mode="lines", name=f"PBV = ROE ÷ {coe:g}",
                                 line=dict(color=t["warn"], dash="dash", width=1.5), hoverinfo="skip"))
        fig.add_annotation(x=min(xmax, 30 / coe), y=min(xmax * coe, 30), text="di atas garis = murah vs ROE",
                           showarrow=False, xanchor="right", yanchor="bottom", font=dict(color=t["warn"], size=11))
    fig.add_hline(y=10, line=dict(color=t["border"], dash="dot", width=1))
    fig.add_vline(x=1, line=dict(color=t["border"], dash="dot", width=1))
    fig.update_layout(
        height=420, paper_bgcolor=t["surface"], plot_bgcolor=t["surface"],
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif", color=t["text_2"], size=12),
        margin=dict(l=10, r=10, t=40, b=40),
        title=dict(text="Peta nilai: PBV × ROE (kiri-atas = murah & produktif)", font=dict(size=13, color=t["text"]), x=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=t["text"])),
        hoverlabel=dict(bgcolor=t["surface_2"], bordercolor=t["border"], font=dict(color=t["text"])),
    )
    fig.update_xaxes(title="PBV (x)", gridcolor=t["grid"], zeroline=False, tickfont=dict(color=t["text_2"]))
    if not d.empty:
        fig.update_yaxes(range=[min(float(d["roe"].min()), 0) - 2, float(d["roe"].max()) + 4])
        fig.update_xaxes(range=[0, float(d["pbv"].max()) * 1.05])
    fig.update_yaxes(title="ROE (%)", gridcolor=t["grid"], zeroline=False, ticksuffix="%",
                     tickfont=dict(color=t["text_2"]))
    return fig


def _opt(v: float, off: float) -> Optional[float]:
    """Nilai slider pada posisi 'mati' → None (kriteria tidak dipakai)."""
    return None if v == off else float(v)


def render_fundamental_tab() -> None:

    c1, c2, c3 = st.columns([1.3, 2.2, 1], vertical_alignment="bottom")
    preset = c1.selectbox("Preset", list(fe.PRESETS), key="fund_preset")
    extra = c2.text_input("Tambah ticker (pisahkan koma)", key="fund_extra", placeholder="mis. PGAS.JK, ESSA, MBMA")
    refresh = c3.button("⟳ Ambil ulang", width="stretch", key="fund_refresh",
                        help="Abaikan cache harian dan ambil ulang dari Yahoo Finance (±1–3 menit)")
    st.caption(f"Preset **{esc(preset)}**: {esc(fe.PRESET_NOTES.get(preset, ''))}. Geser slider untuk menyesuaikan; "
               "posisi paling ujung = kriteria tidak dipakai.")

    base = fe.PRESETS[preset]
    if st.session_state.get("fund_preset_prev") != preset:      # preset baru → setel ulang slider
        st.session_state.fund_preset_prev = preset
        st.session_state.f_pe = base.max_pe if base.max_pe is not None else 50.0
        st.session_state.f_pbv = base.max_pbv if base.max_pbv is not None else 10.0
        st.session_state.f_roe = base.min_roe if base.min_roe is not None else 0.0
        st.session_state.f_der = base.max_der if base.max_der is not None else 5.0
        st.session_state.f_div = base.min_div if base.min_div is not None else 0.0
        st.session_state.f_eps = base.min_eps_growth if base.min_eps_growth is not None else -50.0
        st.session_state.f_coe = float(base.coe) if base.coe else 0.0
        st.session_state.f_loss = base.exclude_loss
        st.session_state.f_usd = base.exclude_usd

    s = st.columns(7)
    coe = s[6].slider("PBV ≤ ROE ÷", 0.0, 20.0, step=1.0, key="f_coe",
                      help="Biaya modal (%). PBV wajar ≈ ROE ÷ biaya modal; contoh ROE 18% ÷ 12 → PBV wajar 1,5x. "
                           "0 = aturan tidak dipakai")
    pe = s[0].slider("P/E maks", 1.0, 50.0, step=1.0, key="f_pe")
    pbv = s[1].slider("PBV maks", 0.2, 10.0, step=0.1, key="f_pbv")
    roe = s[2].slider("ROE min %", 0.0, 40.0, step=1.0, key="f_roe")
    der = s[3].slider("DER maks", 0.1, 5.0, step=0.1, key="f_der")
    div = s[4].slider("Dividen min %", 0.0, 15.0, step=0.5, key="f_div")
    epsg = s[5].slider("EPS growth min %", -50.0, 100.0, step=5.0, key="f_eps")
    spec = fe.FilterSpec(max_pe=_opt(pe, 50.0), max_pbv=_opt(pbv, 10.0), min_roe=_opt(roe, 0.0),
                         max_der=_opt(der, 5.0), min_div=_opt(div, 0.0), min_eps_growth=_opt(epsg, -50.0), coe=_opt(coe, 0.0),
                         exclude_loss=st.session_state.f_loss, exclude_usd=st.session_state.f_usd)

    tickers = list(LARGE_UNIVERSE.get("IDX", []))
    for raw in extra.split(","):
        tk = raw.strip().upper()
        if tk:
            tickers.append(tk if tk.endswith(".JK") else f"{tk}.JK")
    df, info = cached_fundamentals(tuple(dict.fromkeys(tickers)), st.session_state.nonce, force=refresh)
    if refresh:
        cached_fundamentals.clear()
        st.rerun()
    if df.empty:
        st.warning("Data fundamental tidak tersedia (Yahoo Finance tidak bisa diakses?). "
                   + "; ".join(f"{k}: {v}" for k, v in list(info.get("errors", {}).items())[:3]))
        return

    f1, f2, f3 = st.columns([2.2, 1, 1], vertical_alignment="center")
    sectors = sorted(x for x in df["sector"].dropna().unique() if x != "—")
    pick_sec = f1.multiselect("Sektor", sectors, key="f_sector", placeholder="Semua sektor")
    f2.toggle("Buang yang rugi", key="f_loss")
    f3.toggle("Buang lap. non-IDR", key="f_usd",
              help="Emiten yang melapor dalam USD (mis. tambang). P/E & PBV sudah dikonversi kurs, tapi tetap cek manual")

    view = df[df["sector"].isin(pick_sec)] if pick_sec else df
    passed = fe.apply_filter(view, spec)

    v2 = load_v2_live().get("IDX")
    v2s = v2.scores if v2 is not None else {}
    out = pd.DataFrame({
        "_ticker": view["ticker"],
        "Lolos": ["⏳" if (p and v2s.get(t, {}).get("quintile") == 1) else ("✓" if p else "")
                  for p, t in zip(passed, view["ticker"])],
        "Ticker": view["ticker"].str.replace(".JK", "", regex=False),
        "Nama": view["name"], "Sektor": view["sector"], "Harga": view["price"], "Mcap (T)": view["mcap_t"],
        "P/E": view["pe"], "PBV": view["pbv"], "ROE %": view["roe"], "DER": view["der"], "Div %": view["div_yield"],
        "Net margin %": view["net_margin"], "Rev growth %": view["rev_growth"], "EPS growth %": view["eps_growth"],
        "Skor Kekuatan": [v2s.get(t, {}).get("pct") for t in view["ticker"]],
        "Peringkat": [v2_cell(v2s.get(t)) for t in view["ticker"]],
        "Catatan": view["flags"],
    })
    for c in ("Harga", "Mcap (T)", "P/E", "PBV", "ROE %", "DER", "Div %", "Net margin %", "Rev growth %",
              "EPS growth %", "Skor Kekuatan"):
        out[c] = pd.to_numeric(out[c], errors="coerce")       # None → NaN (tampil kosong, bukan "None")
    out["_pass"] = passed.values
    out["_rank"] = out["Lolos"].map({"✓": 0, "⏳": 1}).fillna(2)
    out = out.sort_values(["_rank", "Skor Kekuatan", "ROE %"], ascending=[True, False, False], na_position="last")
    only = st.session_state.get("f_only", True)
    shown = out[out["_pass"]] if only else out
    top = out[out["Lolos"] == "✓"].head(5)
    items = []
    for _, r in top.iterrows():
        def _f(v: Any, fmt: str) -> str:
            return fmt.format(v).replace(".", ",") if pd.notna(v) else "—"
        try:
            hist_df, _ = load_history(r["_ticker"], "1d")
        except Exception:  # noqa: BLE001
            hist_df = None
        items.append({"name": r["Ticker"], "badge": (str(r["Sektor"])[:24], "qp-badge-neutral"),
                      "big": f"{r['Skor Kekuatan']:.0f}" if pd.notna(r["Skor Kekuatan"]) else "—",
                      "big_sub": "Skor Kekuatan (timing)", "color": score_color(r["Skor Kekuatan"]) if pd.notna(r["Skor Kekuatan"]) else None,
                      "why": [f"P/E {_f(r['P/E'], '{:.1f}')} · PBV {_f(r['PBV'], '{:.2f}')}",
                              f"ROE {_f(r['ROE %'], '{:.0f}')}% · DER {_f(r['DER'], '{:.2f}')}",
                              f"Dividen {_f(r['Div %'], '{:.1f}')}%"] + vol_line(hist_df, "IDX") + foreign_line(r["_ticker"]),
                      "act": ("detail", r["_ticker"])})
    render_top_cards("5 terkuat: lolos fundamental + timing terbaik",
                     "Dari yang lolos semua filter (tanpa yang Skor Kekuatan Q1), diurutkan Skor Kekuatan lalu ROE. Filter "
                     "fundamental belum teruji — cek laporan resmi sebelum investasi.", "no", items, "fund")
    render_pick_evidence([(it["act"][1], it["name"], it["why"]) for it in items], "fund")

    n_pass = int(passed.sum())
    n_q1 = sum(1 for t in view.loc[passed, "ticker"] if v2s.get(t, {}).get("quintile") == 1)
    a1, a2 = st.columns([4, 1], vertical_alignment="center")
    a1.markdown(
        f'<div class="qp-summary"><b>{n_pass}</b> dari {len(view)} emiten lolos · '
        f'data per {esc(str(info.get("as_of") or "-")[:16].replace("T", " "))} UTC'
        + (f' · ⏳ <b>{n_q1}</b> di antaranya Skor Kekuatan Q1 (tren masih turun — tunggu)' if n_q1 else "")
        + "</div>", unsafe_allow_html=True)
    a2.toggle("Hanya yang lolos", value=True, key="f_only")

    cols = [c for c in FUND_COLUMN_CONFIG if c in shown.columns and (v2s or c not in ("Skor Kekuatan", "Peringkat"))]
    event = st.dataframe(shown, key="fund_table", hide_index=True, width="stretch",
                         height=min(38 + 35 * max(len(shown), 1), 600), column_order=cols,
                         column_config=FUND_COLUMN_CONFIG, on_select="rerun", selection_mode="single-row")
    try:
        rows = list(event.selection.rows)  # type: ignore[union-attr]
    except AttributeError:
        rows = []
    if rows and 0 <= rows[0] < len(shown):
        tk = str(shown.iloc[rows[0]]["_ticker"])
        if (st.session_state.inspect or {}).get("ticker") != tk:
            st.session_state.inspect = {"ticker": tk, "origin": "custom"}
        st.info(f"{tk} dipilih — buka tab **📊 Screener** untuk chart & checklist teknikal.")
    if not v2s:
        st.caption("Skor Kekuatan IDX belum aktif — latih Skor Kekuatan di Mode Riset agar kolom timing muncul.")

    st.plotly_chart(build_value_map(view, passed, spec.coe), width="stretch", config={"displayModeBar": False})

    errs = info.get("errors") or {}
    if errs:
        with st.expander(icon=":material/warning:", label=f"{len(errs)} emiten gagal diambil"
                         + (f" ({len(info.get('stale', []))} memakai data lama)" if info.get("stale") else "")):
            st.dataframe(pd.DataFrame([{"Ticker": k, "Error": v} for k, v in errs.items()]),
                         hide_index=True, width="stretch")
    st.caption("Sumber: Yahoo Finance (snapshot terbaru, cache harian). Filter fundamental ini BELUM diuji historis "
               "seperti Skor Kekuatan — pakai sebagai daftar kandidat, lalu cek laporan keuangan resmi (idx.co.id). "
               "DER bank dikosongkan (simpanan nasabah = liabilitas). Emiten lap. USD dikonversi pakai kurs terkini.")



# =============================================================================
# IPO (e-IPO + statistik riwayat — BELUM teruji sebagai sinyal)
# =============================================================================

IPO_FLAG = {"good": ("✅", "qp-badge-good"), "warn": ("⚠️", "qp-badge-warn"), "bad": ("⛔", "qp-badge-crit"),
            "info": ("ℹ️", "qp-badge-neutral")}


def _fmt_d(iso: Optional[str]) -> str:
    try:
        return datetime.fromisoformat(str(iso)).strftime("%d %b %Y") if iso else "—"
    except ValueError:
        return str(iso)


def _ipo_card(rec: Any, hist: pd.DataFrame) -> None:
    status_cls = "qp-badge-good" if rec.status in ("Book Building", "Offering") else "qp-badge-neutral"
    price = (f"Rp{rec.final_price:,.0f} (final)" if rec.final_price else
             f"Rp{rec.bb_low or 0:,.0f} – Rp{rec.bb_high or 0:,.0f}" if rec.bb_high else "—")
    sched = []
    if rec.bb_start:
        sched.append(f"Book building {_fmt_d(rec.bb_start)} – {_fmt_d(rec.bb_end)}")
    if rec.offer_start:
        sched.append(f"Penawaran {_fmt_d(rec.offer_start)} – {_fmt_d(rec.offer_end)}")
    if rec.listing_date:
        sched.append(f"Listing {_fmt_d(rec.listing_date)}")
    guide, why = ipo.size_guide(rec, hist)
    with st.container(border=True):
        st.markdown(
            f'<div class="qp-asset-head"><span class="qp-asset-name">{esc(rec.code or "?")}</span>'
            f'<span class="qp-chip">{esc(rec.name)}</span><span class="qp-badge {status_cls}">{esc(rec.status_id)}</span>'
            f'{"<span class=qp-chip>Syariah</span>" if rec.syariah else ""}'
            f'<span class="qp-chip">{esc(rec.sector)} · {esc(rec.subsector)}</span></div>',
            unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1.1, 1.1, 1], gap="medium")
        with c1:
            st.markdown(f"""
<div class="qp-hero qp-hero-ipo">
  <div class="qp-hero-label">Penawaran{tip("Book building")}</div>
  <div class="qp-kv"><span>Harga</span><b>{esc(price)}</b></div>
  <div class="qp-kv"><span>Saham ditawarkan</span><b>{(rec.shares or 0) / 100:,.0f} lot</b></div>
  <div class="qp-kv"><span>Dana IPO</span><b>{"Rp" + format(rec.size_bn, ",.0f") + " miliar" if rec.size_bn else "—"}</b></div>
  <div class="qp-kv"><span>Saham publik{tip("Free float")}</span><b>{esc(f"{rec.float_pct:g}%" if rec.float_pct else "—")}</b></div>
  <div class="qp-kv"><span>Waran{tip("Waran")}</span><b>{esc(f"{rec.warrant_ratio} · Rp{rec.warrant_price or 0:,.0f}" if rec.warrant_ratio else "tidak ada")}</b></div>
  <div class="qp-mean">{"<br>".join(esc(x) for x in sched) or "Jadwal belum tersedia"}</div>
</div>""", unsafe_allow_html=True)
        with c2:
            uws = "<br>".join(esc(u) for u in rec.underwriters) or "—"
            links = " · ".join(f'<a href="{esc(u)}" target="_blank">{lbl}</a>' for u, lbl in
                               ((rec.prospectus_summary_url, "Prospektus ringkas"), (rec.prospectus_url, "Prospektus lengkap"),
                                (rec.url, "Halaman e-IPO")) if u)
            st.markdown(f"""
<div class="qp-hero qp-hero-ipo">
  <div class="qp-hero-label">Underwriter{tip("Underwriter")}</div>
  <div class="qp-mean" style="border-top:none;margin-top:4px;padding-top:0">{uws}</div>
  <div class="qp-mean"><b>Usaha:</b> {esc(rec.business[:220])}</div>
  <div class="qp-mean">{links}</div>
</div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
<div class="qp-hero qp-hero-ipo">
  <div class="qp-hero-label">Panduan ukuran · belum teruji{tip("Aturan sederhana dari statistik riwayat IPO serupa (underwriter utama, atau semua IPO bila datanya kurang). Bukan prediksi.")}</div>
  <div class="qp-hero-number" style="font-size:1.5rem">{esc(guide)}</div>
  <div class="qp-mean">{esc(why)}</div>
</div>""", unsafe_allow_html=True)
        items = ipo.checklist(rec, hist)
        if items:
            rows = "".join(
                f'<div class="qp-cl-row"><div class="qp-cl-icon">{IPO_FLAG[i["flag"]][0]}</div>'
                f'<div class="qp-cl-main"><div class="qp-cl-label">{esc(i["label"])}</div>'
                f'<div class="qp-cl-note">{esc(i["note"])}</div></div>'
                f'<div class="qp-cl-value">{esc(i["value"])}</div></div>' for i in items)
            st.markdown(f'<div class="qp-cl"><div class="qp-cl-title">Checklist otomatis'
                        f'<span>✅ baik · ⚠️ perhatikan · ⛔ waspada · ℹ️ info</span></div>{rows}</div>',
                        unsafe_allow_html=True)
        sim = pd.DataFrame(ipo.similar_stats(rec, hist))
        if not sim.empty:
            with st.expander("Riwayat IPO serupa (ARA hari 1, ARA beruntun, hasil 20 hari)"):
                st.dataframe(sim[[c for c in ("dim", "value", "n", "ara_day1_pct", "ara2_pct", "avg_streak", "day1_med",
                                              "d20_med", "d20_pos_pct", "a20_med", "a20_pos_pct") if c in sim.columns]],
                             hide_index=True, width="stretch", column_config=IPO_STATS_COLS)
                st.caption("Hari 1 & hari ke-20 dihitung dari harga IPO (perlu dapat jatah). Dua kolom terakhir = bila "
                           "membeli di harga penutupan hari 1. ARA ≥2 = kena ARA di hari 1 DAN hari 2. "
                           "Frekuensi masa lalu, bukan peluang pasti; Jumlah IPO < 20 = gambaran kasar.")


IPO_STATS_COLS = {
    "dim": st.column_config.TextColumn("Dibanding"),
    "group": st.column_config.TextColumn("Kelompok"),
    "value": st.column_config.TextColumn("Nilai IPO ini"),
    "n": st.column_config.NumberColumn("Jumlah IPO", format="%d"),
    "ara_day1_pct": st.column_config.NumberColumn("ARA hari 1", format="%.0f%%", help=GLOSSARY["ARA"]),
    "ara2_pct": st.column_config.NumberColumn("ARA ≥ 2 hari", format="%.0f%%",
                                              help="Porsi IPO yang kena ARA beruntun minimal 2 hari sejak listing"),
    "avg_streak": st.column_config.NumberColumn("Rata² hari ARA", format="%.1f"),
    "day1_med": st.column_config.NumberColumn("Median hari 1", format="%+.1f%%"),
    "d20_med": st.column_config.NumberColumn("Median hari ke-20", format="%+.1f%%",
                                             help="Median return dari harga IPO setelah 20 hari bursa"),
    "d20_pos_pct": st.column_config.NumberColumn("Untung di hari ke-20", format="%.0f%%"),
    "a20_med": st.column_config.NumberColumn("Beli hari 1 → hari 20", format="%+.1f%%",
                                             help="Median hasil bila TIDAK dapat jatah dan membeli di harga penutupan "
                                                  "hari pertama, lalu dipegang sampai hari ke-20"),
    "a20_pos_pct": st.column_config.NumberColumn("Untung (beli hari 1)", format="%.0f%%",
                                                 help="Porsi IPO yang tetap untung di hari ke-20 bila dibeli di "
                                                      "harga penutupan hari pertama"),
}


def render_ipo_tab() -> None:
    db = ipo.load_db()
    age = ipo.db_age_hours()
    c1, c2 = st.columns([3, 1], vertical_alignment="center")
    c1.caption(("Belum ada data. Tekan Perbarui (pertama kali ±5–10 menit: ±260 halaman e-IPO + harga sesudah "
                "listing dari Yahoo; berikutnya hanya yang baru)." if not db else
                f"{len(db)} IPO tersimpan · diperbarui {age:.0f} jam lalu." if age is not None else ""))
    if c2.button("⟳ Perbarui data IPO", width="stretch", key="ipo_refresh"):
        bar = st.progress(0.0, text="Mengambil daftar IPO…")

        def _p(i: int, n: int, t: str) -> None:
            bar.progress(min(1.0, i / max(n, 1)), text=f"{t} ({i}/{n})")

        try:
            db, notes = ipo.crawl(progress=_p)
            ipo.build_history(db, progress=lambda i, n, t: _p(i, n, f"harga sesudah listing {t}"))
            for n in notes[:3]:
                st.caption("⚠️ " + esc(n))
        except Exception as exc:  # crawl tidak seharusnya raise
            st.error(f"Gagal memperbarui IPO: {exc}")
        finally:
            bar.empty()
        db = ipo.load_db()
    if not db:
        st.markdown('<div class="qp-empty">Tekan <b>⟳ Perbarui data IPO</b> untuk mengambil data dari e-IPO.</div>',
                    unsafe_allow_html=True)
        return
    hist = ipo.history_frame(db)

    st.markdown('<div class="qp-section"><h3>IPO berjalan & segera listing</h3>'
                '<span class="qp-section-sub">Book building, penawaran, penjatahan, atau listing dalam waktu dekat'
                '</span></div>', unsafe_allow_html=True)
    act = ipo.active(db)
    if not act:
        st.markdown('<div class="qp-empty">Tidak ada IPO yang sedang berjalan.</div>', unsafe_allow_html=True)
    for rec in act:
        _ipo_card(rec, hist)

    st.markdown('<div class="qp-section"><h3>Riwayat IPO</h3><span class="qp-section-sub">Kinerja dari harga IPO '
                '(Yahoo Finance) — untuk melihat pola, bukan menebak IPO berikutnya</span></div>',
                unsafe_allow_html=True)
    s = ipo.summarize(hist)
    if not s["n"]:
        st.caption("Riwayat belum dihitung — tekan Perbarui.")
        return
    st.markdown(
        f'<div class="qp-cards">'
        f'<div class="qp-card"><div class="qp-card-label"><span>IPO tercatat</span></div><div class="qp-card-value">{s["n"]}</div>'
        f'<div class="qp-card-sub">punya data harga sesudah listing</div></div>'
        f'<div class="qp-card"><div class="qp-card-label"><span>ARA hari pertama{tip("ARA")}</span></div>'
        f'<div class="qp-card-value">{s["ara_day1_pct"]:.0f}%</div><div class="qp-card-sub">dari semua IPO</div></div>'
        f'<div class="qp-card"><div class="qp-card-label"><span>ARA ≥ 2 hari beruntun</span></div>'
        f'<div class="qp-card-value">{s["ara2_pct"]:.0f}%</div><div class="qp-card-sub">rata² {s["avg_streak"]} hari ARA</div></div>'
        f'<div class="qp-card"><div class="qp-card-label"><span>Median hari ke-20</span></div>'
        f'<div class="qp-card-value">{(s["d20_med"] or 0):+.1f}%</div>'
        f'<div class="qp-card-sub">{(s["d20_pos_pct"] or 0):.0f}% masih untung dari harga IPO</div></div>'
        f'<div class="qp-card"><div class="qp-card-label"><span>Beli hari 1 → hari 20'
        f'{tip("Bila tidak dapat jatah dan membeli di harga penutupan hari pertama, lalu dipegang 20 hari bursa.")}'
        f'</span></div><div class="qp-card-value">{(s.get("a20_med") or 0):+.1f}%</div>'
        f'<div class="qp-card-sub">{(s.get("a20_pos_pct") or 0):.0f}% untung bila beli di close hari 1</div></div></div>',
        unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["Daftar IPO", "Per underwriter", "Per ukuran & harga"])
    with t1:
        st.dataframe(hist[["code", "name", "listing", "price", "lead_uw", "size_bn", "float_pct", "warrant", "day1",
                           "ara_streak", "d5", "d20", "d1_to_d20", "dd20"]], hide_index=True, width="stretch", height=420,
                     column_config={
                         "code": st.column_config.TextColumn("Kode", pinned=True), "name": "Nama",
                         "listing": st.column_config.TextColumn("Listing"),
                         "price": st.column_config.NumberColumn("Harga IPO", format="Rp%.0f"),
                         "lead_uw": st.column_config.TextColumn("Underwriter utama", help=GLOSSARY["Underwriter"]),
                         "size_bn": st.column_config.NumberColumn("Dana (Rp M)", format="%.0f"),
                         "float_pct": st.column_config.NumberColumn("Publik", format="%.0f%%", help=GLOSSARY["Free float"]),
                         "warrant": st.column_config.CheckboxColumn("Waran"),
                         "day1": st.column_config.NumberColumn("Hari 1", format="%+.1f%%"),
                         "ara_streak": st.column_config.NumberColumn("Hari ARA", format="%d", help=GLOSSARY["ARA"]),
                         "d5": st.column_config.NumberColumn("Hari 5", format="%+.1f%%"),
                         "d20": st.column_config.NumberColumn("Hari 20", format="%+.1f%%"),
                         "d1_to_d20": st.column_config.NumberColumn(
                             "Beli hari 1 → 20", format="%+.1f%%",
                             help="Hasil hari ke-20 bila membeli di harga penutupan hari pertama (tidak dapat jatah)"),
                         "dd20": st.column_config.NumberColumn("Terendah 20h", format="%+.1f%%",
                                                               help="Harga terendah 20 hari pertama vs harga IPO")})
    with t2:
        g = ipo.group_stats(hist, "lead_uw")
        if g.empty:
            st.caption("Belum ada underwriter dengan ≥3 IPO.")
        else:
            st.dataframe(g, hide_index=True, width="stretch", column_config=IPO_STATS_COLS)
            st.caption("Hanya underwriter dengan minimal 3 IPO. Sampel kecil = mudah kebetulan.")
    with t3:
        for dim, label in (("size_bucket", "Ukuran dana"), ("price_bucket", "Harga IPO"), ("float_bucket", "Saham publik"),
                           ("warrant", "Waran")):
            g = ipo.group_stats(hist, dim)
            if not g.empty:
                st.markdown(f"**{label}**")
                st.dataframe(g, hide_index=True, width="stretch", column_config=IPO_STATS_COLS)


# =============================================================================
# KONFLUENSI · PASAR PER KELAS ASET · KALKULATOR LOT
# =============================================================================

MARKETS: Dict[str, Tuple[str, str]] = {          # kelas aset -> (judul, keterangan)
    "IDX": ("Saham IDX", "Keputusan dari Skor Kekuatan (teruji) · alasan & risiko: insider · asing · katalis · fundamental → grade A–E"),
    "CRYPTO": ("Crypto", "Keputusan dari Skor Kekuatan (teruji) · alasan & risiko: derivatif · aliran dana · "
                         "katalis · kondisi koin → grade A–E"),
    "FOREX": ("Forex & emas", "Main cepat saat rilis berita (teruji) · swing: COT · bank sentral · DXY · retail"),
}
PILLAR_HELP = {
    "Kondisi pasar": "Arah pasar secara keseluruhan: indeks/BTC, suasana risiko global, gejolak.",
    "Makro & aliran dana": "Faktor makro & aliran dana khusus kelas aset ini (asing, rupiah, komoditas, funding, COT, …).",
    "Teknikal": "Tren, momentum, volume, dan posisi harga terhadap support/resistance.",
    "Katalis & berita": "Aksi korporasi, berita, serta jadwal & kejutan data ekonomi.",
}
STATUS_WORD = {1: "mendukung", -1: "menentang", 0: "netral", None: "tidak ada data"}
CONF_TAG = {"IDX": "lolos uji awal · konfirmasi Jan 2027", "CRYPTO": "lolos uji awal · konfirmasi Jan 2027",
            "FOREX": "belum teruji · alat belajar"}


@st.cache_data(ttl=3600, show_spinner=False, max_entries=6)
def market_context(asset_class: str, nonce: int) -> Dict[str, Any]:
    """Tren indeks acuan: IHSG untuk Saham IDX, BTC untuk Crypto. Tidak raise."""
    try:
        if asset_class == "IDX":
            df = te._yf_download("^JKSE", "1d", "2y", adjust=False)
        elif asset_class == "CRYPTO":
            df = load_history("BTC/USDT", "1d")[0]
        else:
            return {}
        return {"index": cf.index_context(df)}
    except Exception as exc:  # noqa: BLE001 — konteks pasar opsional
        return {"error": str(exc)}


def macro_now() -> Dict[str, Any]:
    try:
        return cached_macro_snapshot(st.session_state.nonce)
    except Exception:  # noqa: BLE001
        return {}


def confluence_for(r: AnalysisResult, catalysts: Any = None, with_news: bool = False) -> Any:
    """Laporan konfluensi satu aset. Berita hanya dimuat di Detail aset (with_news)."""
    news = None
    if with_news and r.asset_class in ("IDX", "CRYPTO"):
        try:
            news = cached_ticker_news(r.ticker, st.session_state.nonce)
        except Exception:  # noqa: BLE001
            news = None
    if r.asset_class == "IDX" and catalysts is None:
        try:
            catalysts = ce.get_catalysts(r.ticker, 30)
        except Exception:  # noqa: BLE001
            catalysts = None
    radar = None
    if r.asset_class == "FOREX":
        try:
            radar = get_news_radar(False)
        except Exception:  # noqa: BLE001
            radar = None
    return cf.build_confluence(r, macro_now(), market_context(r.asset_class, st.session_state.nonce),
                               catalysts, news, radar, ntr.tone)


def parse_tickers(text: str, asset_class: str) -> List[str]:
    """'bbri, bbca antm' → ['BBRI.JK', …]; 'sol eth' → ['SOL/USDT', …]; 'eurusd xau' → ['EURUSD=X', 'XAUUSD']."""
    out: List[str] = []
    for tok in re.split(r"[\s,;]+", (text or "").strip()):
        t = tok.strip().upper()
        if not t:
            continue
        if asset_class == "IDX" and "." not in t:
            t += ".JK"
        elif asset_class == "CRYPTO" and "/" not in t and "-" not in t:
            t += "/USDT"
        elif asset_class == "FOREX":
            t = t.replace("/", "")
            if t in ("XAU", "GOLD", "EMAS"):
                t = "XAUUSD"
            elif len(t) == 6 and not t.startswith("XAU") and not t.endswith("=X"):
                t += "=X"
        if detect_asset_class(t).value == asset_class and t not in out:
            out.append(t)
    return out


def default_tickers(asset_class: str, v2: Dict[str, Any], top: int = 20) -> List[str]:
    """Top Skor Kekuatan (bila model aktif) lalu daftar bawaan."""
    live = v2.get(asset_class)
    picks: List[str] = []
    if live is not None and live.scores:
        picks = [t for t, _ in sorted(live.scores.items(), key=lambda kv: kv[1].get("pct", 0), reverse=True)][:top]
    for t in PRESET_UNIVERSE.get(asset_class, []):
        if t not in picks and len(picks) < top + 5:
            picks.append(t)
    return picks


def analyze_many(tickers: List[str], timeframe: str) -> List[AnalysisResult]:
    """Analisis banyak ticker sekaligus; hasil dibagi antar sesi selama 15 menit."""
    enforce, redistribute = SETTINGS["enforce"], SETTINGS["redistribute"]
    key = ("many", tuple(tickers), timeframe, enforce, redistribute, st.session_state.nonce, ENGINE_VERSION)
    hit = _shared_store().get(key)
    if hit and time.time() - hit[0] <= SCREEN_TTL_SECONDS:
        return hit[1]
    bar = st.progress(0.0, text=f"Menganalisis {len(tickers)} aset · TF {timeframe}")

    def _p(done: int, total: int, t: str) -> None:
        bar.progress(done / max(total, 1), text=f"Menganalisis {t} ({done}/{total})")

    try:
        res = get_engine(enforce, redistribute, False).screen(tickers, timeframe, max_workers=6, progress=_p)
    except Exception as exc:  # safety net UI
        st.error(f"Analisis gagal: {friendly_error(exc)}")
        res = []
    finally:
        bar.empty()
    if res:
        _shared_store()[key] = (time.time(), res)
    return res


def _factor_rows_html(factors: List[Any]) -> str:
    rows = []
    for f in factors:
        cls = {1: "qp-icon-pass", -1: "qp-icon-fail"}.get(f.status, "qp-icon-na")
        tag = {cf.TESTED: '<span class="qp-tag qp-tag-proxy">teruji</span>',
               cf.TESTED_NO: '<span class="qp-tag qp-tag-fallback">uji: tidak terbukti</span>'}.get(f.tested, "")
        if not f.scored:
            tag += ' <span class="qp-tag">info · tidak masuk skor</span>'
        rows.append(f'<div class="qp-row"><div class="qp-icon {cls}">{f.icon}</div><div>'
                    f'<div class="qp-row-label">{esc(f.name)} {tag}</div>'
                    f'<div class="qp-row-detail">{esc(f.meaning)}</div></div>'
                    f'<div class="qp-row-points">{esc(f.value)}<div style="color:var(--qp-muted);font-size:11.5px">'
                    f'{STATUS_WORD.get(f.status)}</div></div></div>')
    return "".join(rows) or '<div class="qp-row-detail" style="padding:10px 0">Tidak ada data.</div>'


def render_confluence(rep: Any) -> None:
    """Ringkasan + empat pilar (dua kolom)."""
    c = rep.counts()
    color = (TOKENS["good_text"] if rep.score >= 60 else TOKENS["crit_text"] if rep.score <= 40 else TOKENS["warn"])
    parts = " · ".join(f'{p}: <b>{rep.counts(p)["plus"]}✔ {rep.counts(p)["minus"]}✘</b>' for p in cf.PILLARS)
    st.markdown(
        f'<div class="qp-card" style="padding:14px 16px;margin-bottom:12px"><div class="qp-card-label">'
        f'<span>Konfluensi untuk: <b style="color:var(--qp-text)">{esc(rep.thesis)}</b>{tip("Konfluensi")}</span>'
        f'<span class="qp-tag">{esc(CONF_TAG.get(rep.asset_class, "belum teruji · alat belajar"))}</span></div>'
        f'<div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-top:4px">'
        f'<span class="qp-card-value" style="color:{color}">{rep.score}<small style="font-size:1rem;color:var(--qp-muted)">/100</small></span>'
        f'<b style="color:{color}">{esc(rep.label)}</b>'
        f'<span style="color:var(--qp-muted);font-size:13px">{c["plus"]} mendukung · {c["minus"]} menentang · '
        f'{c["flat"]} netral · {c["none"]} tanpa data</span></div>'
        f'<div class="qp-card-sub" style="margin-top:6px">{parts}</div></div>', unsafe_allow_html=True)
    cols = st.columns(2, gap="medium")
    for k, p in enumerate(cf.PILLARS):
        cc = rep.counts(p)
        with cols[k % 2]:
            st.markdown(f'<div class="qp-check" style="margin-bottom:12px"><div class="qp-check-title">'
                        f'<span style="color:var(--qp-text)">{esc(p)}{tip(PILLAR_HELP[p])}</span>'
                        f'<span>{cc["plus"]}✔ {cc["minus"]}✘ {cc["flat"]}•</span></div>'
                        f'{_factor_rows_html(rep.pillar(p))}</div>', unsafe_allow_html=True)


def render_market_strip(asset_class: str) -> None:
    """Kondisi pasar untuk kelas aset ini (pilar 1 saja)."""
    macro = macro_now()
    ctx = market_context(asset_class, st.session_state.nonce)
    factors = cf.market_factors(asset_class, "EURUSD", 1, macro, ctx) if asset_class != "FOREX" else []
    if asset_class == "FOREX":
        for key, name in (("risk_status", "Suasana risiko global"), ("dxy", "Indeks dolar (DXY)"),
                          ("vix", "VIX (gejolak)")):
            m = macro.get(key)
            if m is not None:
                val = m.signal if key == "risk_status" else (f"{m.value:,.2f}" if is_num(m.value) else "—")
                note = ("di atas EMA50 → USD cenderung kuat" if m.details.get("above_ema50") else
                        "di bawah EMA50 → USD cenderung lemah") if key == "dxy" else ""
                factors.append(cf.Factor("Kondisi pasar", name, 0, val, note))
    cells = []
    for f in factors:
        color = {1: "var(--qp-good-text)", -1: "var(--qp-crit-text)"}.get(f.status, "var(--qp-text)")
        cells.append(f'<div class="qp-card"><div class="qp-card-label"><span>{esc(f.name)}</span></div>'
                     f'<div class="qp-card-value" style="font-size:1.15rem;color:{color}">{f.icon if f.status in (1, -1) else ""} '
                     f'{esc(f.value)}</div><div class="qp-card-sub">{esc(f.meaning)}</div></div>')
    if cells:
        st.markdown(f'<div class="qp-cards" style="grid-template-columns:repeat(auto-fit,minmax(200px,1fr))">'
                    f'{"".join(cells)}</div>', unsafe_allow_html=True)
    if ctx.get("error"):
        st.caption(f"Data indeks acuan tidak tersedia: {friendly_error(ctx['error'])}")


def render_quick_ranking(asset_class: str) -> None:
    """Peringkat cepat banyak aset (Skor Kekuatan teruji + konfluensi) — klik baris untuk Detail."""
    v2 = load_v2_live() if asset_class in V2_CLASSES else {}
    # Pasar teruji: selalu 1d (horizon uji 20 hari) agar Status & Konfluensi sama dengan Detail & Analisa
    tf = "1d" if asset_class in V2_CLASSES else current_timeframe()
    tickers = default_tickers(asset_class, v2)
    src = ("20 Skor Kekuatan tertinggi + daftar bawaan" if v2.get(asset_class) is not None else "daftar bawaan")
    ok, confs, scs, cats, med = ranking_inputs(asset_class)      # sama persis dengan patokan di Detail/Analisa
    results = analyze_many(tickers, tf)
    rows = []
    cal = calib_for(asset_class) if asset_class in V2_CLASSES else None
    for r in ok:
        rep, sc = confs[r.ticker], scs[r.ticker]
        row = {"_ticker": r.ticker, "Ticker": r.display.replace(".JK", ""),
               "Harga": fmt_price(r.snapshot.get("close"), r.asset_class),
               "Perubahan": r.snapshot.get("change_pct"),
               "Konfluensi": rep.score, "Rincian": f"{rep.short} · {rep.label}"}
        if asset_class in V2_CLASSES:
            d = dc.decide(r.asset_class, sc, rep.score, _below_ema200(r), med, cal)
            row["Status"] = d.label
            row["Skor Kekuatan"] = sc["pct"] if sc else None
            row["Peringkat"] = v2_cell(sc) if sc else "—"
        else:
            row["Arah dinilai"] = "▲ naik" if r.direction == "LONG" else "▼ turun"
        if asset_class == "IDX":
            row["Katalis"] = catalyst_cell(cats.get(r.ticker)) if cats else "?"
            row["Sektor"] = sector_of(r.ticker, r.asset_class)
        rows.append(row)
    if not rows:
        st.markdown('<div class="qp-empty">Belum ada hasil. Periksa kode atau koneksi data.</div>',
                    unsafe_allow_html=True)
        return
    df = pd.DataFrame(rows)
    sort_col = "Skor Kekuatan" if "Skor Kekuatan" in df else "Konfluensi"
    df = df.sort_values([sort_col, "Konfluensi"], ascending=False, na_position="last").reset_index(drop=True)
    order = (["Ticker", "Status", "Skor Kekuatan", "Konfluensi", "Rincian", "Harga", "Perubahan"]
             + (["Katalis", "Sektor"] if asset_class == "IDX" else [])
             if asset_class in V2_CLASSES else
             ["Ticker", "Arah dinilai", "Konfluensi", "Rincian", "Harga", "Perubahan"])
    st.markdown(f'<div class="qp-summary"><b>{len(ok)}</b> aset ({esc(src)}) · centang 1–6 baris lalu tekan '
                f'<b>Analisa yang dipilih</b> untuk laporan 6 langkah'
                + (f' · {len(results) - len(ok)} gagal dimuat' if len(results) > len(ok) else "") + '</div>',
                unsafe_allow_html=True)
    key = f"mkt_{asset_class}_{tf}"
    event = st.dataframe(
        df, key=key, hide_index=True, width="stretch", height=min(40 + 35 * len(df), 640),
        column_order=order, on_select="rerun", selection_mode="multi-row",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width=110, pinned=True),
            "Status": st.column_config.TextColumn(
                "Keputusan", width=260, help="Sama dengan Detail & Analisa. Dari Skor Kekuatan: ✅ Kandidat (Q4/Q5) · "
                                             "⬜ Bukan prioritas (Q2/Q3) · ⚠️ Hindari (Q1). 'konf. tinggi/rendah' = "
                                             "konfluensi di atas/di bawah median kandidat di daftar ini (pemecah seri). "
                                             "<EMA200 = info, pertimbangkan lot lebih kecil."),
            "Skor Kekuatan": st.column_config.ProgressColumn(
                "Skor Kekuatan", min_value=0, max_value=100, format="%.0f", width=150,
                help="TERUJI. Peringkat relatif 0–100 untuk ±20 hari bursa ke depan. Bukan peluang naik."),
            "Peringkat": st.column_config.TextColumn("Peringkat", width=120),
            "Konfluensi": st.column_config.ProgressColumn(
                "Konfluensi", min_value=0, max_value=100, format="%.0f", width=130,
                help="Porsi faktor yang searah (pasar, makro, teknikal, katalis). Saham IDX & Crypto: lolos uji awal "
                     "— di antara ✅ Kandidat, konfluensi tinggi unggul ±1–2%/20 hari; konfirmasi Jan 2027. Forex: "
                     "belum teruji."),
            "Rincian": st.column_config.TextColumn("Rincian", width=190, help="✔ mendukung · ✘ menentang · kesimpulan"),
            "Harga": st.column_config.TextColumn("Harga", width=95),
            "Perubahan": st.column_config.NumberColumn("Perubahan", format="%+.2f%%", width=95,
                                                       help="Perubahan bar terakhir"),
            "Arah dinilai": st.column_config.TextColumn("Arah dinilai", width=110,
                                                        help="Arah teknikal yang lebih kuat (belum teruji)"),
            "Katalis": st.column_config.TextColumn("Katalis", width=140),
            "Sektor": st.column_config.TextColumn("Sektor", width=140),
        })
    try:
        picked = [str(df.iloc[i]["_ticker"]) for i in event.selection.rows if 0 <= i < len(df)]  # type: ignore
    except AttributeError:
        picked = []
    c1, c2 = st.columns([2, 3], vertical_alignment="center")
    if c1.button(f"Analisa yang dipilih ({min(len(picked), 6)})", key=f"rank_go_{asset_class}", type="primary",
                 disabled=not picked, icon=":material/query_stats:", width="stretch"):
        st.session_state[f"an_{asset_class}_list"] = picked[:6]
        st.session_state[f"rank_open_{asset_class}"] = False
        st.rerun()
    if len(picked) > 6:
        c2.caption("Maksimal 6 — yang dipakai 6 baris pertama yang dicentang.")
    if asset_class in V2_CLASSES:
        st.caption("Data harian (1d) — sama dengan Detail & Analisa. Pilih dengan Skor Kekuatan (✅ Kandidat). "
                   "Konfluensi lolos uji awal sebagai pemecah seri antar-kandidat"
                   + (f" (median kandidat di daftar ini: {med:.0f})" if med is not None else "")
                   + ", baru jadi aturan setelah dikonfirmasi Januari 2027.")
    else:
        st.caption("Forex belum punya peringkat yang teruji. Konfluensi di sini = peta kondisi untuk belajar.")


def page_idx_market() -> None:
    page_market("IDX")


def page_crypto_market() -> None:
    page_market("CRYPTO")


def page_forex_market() -> None:
    page_fx_news()


# ---------------------------------------------------------------------------
# Kalkulator lot
# ---------------------------------------------------------------------------

def _keep(name: str, default: float) -> float:
    return float(st.session_state.get(f"_keep_{name}", default))


def _remember(name: str, value: float) -> None:
    st.session_state[f"_keep_{name}"] = value


def render_lot_calculator(asset_class: str, entry: Optional[float] = None, stop: Optional[float] = None,
                          target: Optional[float] = None, pair: str = "", key: str = "calc") -> None:
    """Form kalkulator; nilai modal & risiko diingat antar halaman."""
    ac = asset_class
    c1, c2, c3, c4 = st.columns(4)
    cap_name = {"IDX": "cap_idx", "CRYPTO": "cap_crypto", "FOREX": "cap_fx"}[ac]
    cap_default = {"IDX": 100_000_000.0, "CRYPTO": 1_000.0, "FOREX": 1_000.0}[ac]
    cap = c1.number_input({"IDX": "Modal (Rp)", "CRYPTO": "Modal (USDT)", "FOREX": "Modal akun (USD)"}[ac],
                          min_value=0.0, value=_keep(cap_name, cap_default),
                          step={"IDX": 1_000_000.0, "CRYPTO": 100.0, "FOREX": 100.0}[ac], key=f"{key}_cap",
                          format="%.0f" if ac == "IDX" else "%.2f")
    risk = c2.number_input("Risiko per posisi (% modal)", 0.1, 10.0, _keep("risk_pct", 1.0), 0.1, key=f"{key}_risk",
                           help="Berapa persen modal yang rela hilang bila stop loss kena. Umum: 1%.")
    fmt = "%.0f" if ac == "IDX" else ("%.5f" if ac == "FOREX" else "%.4f")
    e = c3.number_input("Harga masuk", min_value=0.0, value=float(entry or 0.0), format=fmt, key=f"{key}_entry")
    s = c4.number_input("Stop loss", min_value=0.0, value=float(stop or 0.0), format=fmt, key=f"{key}_stop")
    d1, d2, d3 = st.columns(3)
    t = d1.number_input("Target (opsional)", min_value=0.0, value=float(target or 0.0), format=fmt, key=f"{key}_tgt")
    lev, quote_rate, p = 1.0, None, pair
    if ac == "CRYPTO":
        lev = d2.number_input("Leverage (1 = spot)", 1.0, 125.0, 1.0, 1.0, key=f"{key}_lev")
    if ac == "FOREX":
        p = d2.text_input("Pair", value=pair or "EURUSD", key=f"{key}_pair").upper().replace("/", "").replace("=X", "")
        lev = d3.number_input("Leverage akun", 1.0, 2000.0, 100.0, 50.0, key=f"{key}_lev")
        if len(p) == 6 and "USD" not in p:
            quote_rate = st.number_input(f"Kurs {p[3:]}→USD (pair silang)", min_value=0.0, value=0.0, format="%.6f",
                                         key=f"{key}_qr") or None
    _remember(cap_name, cap)
    _remember("risk_pct", risk)
    if not e or not s:
        st.caption("Isi harga masuk dan stop loss untuk menghitung.")
        return
    tg = t or None
    if ac == "IDX":
        res = ps.size_idx(cap, risk, e, s, tg)
    elif ac == "CRYPTO":
        res = ps.size_crypto(cap, risk, e, s, tg, leverage=lev)
    else:
        res = ps.size_forex(cap, risk, p, e, s, tg, leverage=lev, quote_to_account=quote_rate)
    if not res.ok:
        st.warning(res.error)
        return
    cur = res.currency
    money = (lambda v: f"Rp{v:,.0f}") if cur == "Rp" else (lambda v: f"{v:,.2f} {cur}")
    if ac == "IDX":
        size_txt, size_sub = f"{res.lots:,.0f} lot", f"{res.units:,.0f} lembar"
    elif ac == "CRYPTO":
        size_txt, size_sub = f"{res.units:,.6g}", "koin"
    else:
        size_txt, size_sub = f"{res.lots:.2f} lot", "1 lot = 100.000 unit" if not p.startswith("XAU") else "1 lot = 100 oz"
    items = [("Ukuran posisi", size_txt, size_sub, "", "good"),
             ("Nilai posisi", money(res.position_value), "termasuk biaya" if ac != "FOREX" else "nilai kontrak", "", ""),
             ("Rugi bila kena SL", money(res.risk_amount), f"{res.risk_pct:.2f}% modal", "", "crit")]
    if res.margin is not None and (ac == "FOREX" or lev > 1):
        items.append(("Margin terpakai", money(res.margin), f"leverage {lev:g}×", "", ""))
    if res.reward_amount is not None:
        items.append(("Untung bila kena target", money(res.reward_amount),
                      f"rasio {res.rr:.2f} : 1" if res.rr else "", "", "good"))
    st.markdown(_stat_grid(items), unsafe_allow_html=True)
    for n in res.notes:
        st.caption(n)


def page_calculator() -> None:
    page_header("Kalkulator lot", "Hitung ukuran posisi dari modal, risiko per posisi, harga masuk & stop loss",
                eyebrow="Alat")
    purpose("menentukan <b>berapa lot/unit</b> agar kerugian bila kena SL tetap sesuai batas risiko Anda.", "info")
    t1, t2, t3 = st.tabs(["Saham IDX", "Crypto", "Forex & emas"])
    with t1:
        render_lot_calculator("IDX", key="pc_idx")
        st.caption("1 lot = 100 lembar. Biaya beli ±0,15% & jual ±0,25% sudah dihitung. Alokasi maks 25% modal per saham.")
    with t2:
        render_lot_calculator("CRYPTO", key="pc_crypto")
        st.caption("Biaya ±0,1% per sisi. Stop di atas harga masuk = posisi jual (short, hanya futures).")
    with t3:
        render_lot_calculator("FOREX", pair="EURUSD", key="pc_fx")
        st.caption("Akun dalam USD. Pair JPY: 1 pip = 0,01. XAU/USD: 1 pip = 0,01, 1 lot = 100 oz.")
    with st.expander("Cara kerja", icon=":material/help:"):
        st.markdown(
            "1. **Uang risiko** = modal × risiko %. Contoh: Rp100 jt × 1% = Rp1 jt.\n"
            "2. **Rugi per unit** = jarak harga masuk ke stop loss (+ biaya).\n"
            "3. **Ukuran posisi** = uang risiko ÷ rugi per unit, dibulatkan ke bawah (lot saham / 0,01 lot forex).\n\n"
            "Jadi makin jauh stop loss, makin kecil lot-nya — rugi bila kena SL tetap ±1% modal.")


# =============================================================================
# HALAMAN & NAVIGASI
# =============================================================================

# =============================================================================
# ANALISA & BANDINGKAN (kerangka 6 langkah · beberapa saham IDX · watchlist)
# =============================================================================

KIND_COLOR = {"good": "good_text", "warn": "warn", "crit": "crit_text"}
TAG_CLASS = {"good": "qp-badge-good", "crit": "qp-badge-crit", "warn": "qp-badge-warn", "neutral": "qp-badge-neutral"}
STEP_TONE = {"insider": "good", "institution": "info", "catalyst": "warn", "fundamental": "neutral", "redflag": "crit"}
STATUS_BADGE = {"Sinyal kuat": "qp-badge-good", "Butuh konfirmasi": "qp-badge-warn", "Negatif": "qp-badge-crit",
                "Netral": "qp-badge-neutral"}
ANS_ICON = {"good": "✔", "bad": "✘", "neutral": "•", "missing": "?"}
CIRCLED = "①②③④⑤⑥⑦⑧"


@st.cache_data(ttl=3600, show_spinner=False, max_entries=2)
def cached_flow_recent(nonce: int) -> pd.DataFrame:
    """Foreign flow 20 hari terakhir (untuk tag 🌏 asing akumulasi). Kosong bila BEI tidak bisa diakses."""
    try:
        hist, _ = idx_flow.load_flow_history(date.today() - timedelta(days=20))
        return hist
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def foreign_of(ticker: str) -> Optional[Dict[str, Any]]:
    if not ticker.endswith(".JK"):
        return None
    try:
        return idx_flow.foreign_accumulation(cached_flow_recent(st.session_state.nonce), ticker)
    except Exception:  # noqa: BLE001
        return None


def foreign_line(ticker: str) -> List[str]:
    fa = foreign_of(ticker)
    if not fa:
        return []
    icon = {"akumulasi": "🌏", "distribusi": "⚠️"}.get(fa.get("state"), "•")
    lbl = {"akumulasi": "Asing akumulasi · ", "distribusi": "Asing distribusi · "}.get(fa.get("state"), "")
    return [f"{icon} {lbl}{idx_flow.foreign_text(fa)}"]


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=2)
def cached_flow_ytd(year: int, nonce: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Net beli/jual asing semua saham sejak awal tahun (cache disk idx_flow; hanya hari baru diunduh)."""
    bar = st.progress(0.0, text="Memuat aliran dana asing…")

    def _p(done: int, total: int, d: str) -> None:
        bar.progress(done / max(total, 1), text=f"Aliran asing {d} ({done}/{total}) — sekali, lalu tersimpan")

    try:
        start = min(date(year, 1, 1), date.today() - timedelta(days=100))
        return idx_flow.load_flow_history(start, progress=_p)
    except Exception as exc:  # noqa: BLE001 — data opsional
        return pd.DataFrame(columns=["date", "code", "net_value", "value"]), {"error": str(exc)}
    finally:
        bar.empty()


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=16)
def cached_commodity_trend(commodity: str, nonce: int) -> Optional[int]:
    try:
        import macro_sentiment_fetcher as _msf  # lokal: hanya untuk halaman ini
        sig = _msf.fetch_commodity_trend(commodity).signal
        return {"UPTREND": 1, "DOWNTREND": -1, "SIDEWAYS": 0}.get(sig)
    except Exception:  # noqa: BLE001
        return None


def _ytd_pct(ticker: str) -> Optional[float]:
    try:
        df, _ = load_history(ticker, "1d")
        col = "Close" if "Close" in df.columns else "close"
        y = df[df.index >= pd.Timestamp(date.today().year, 1, 1, tz=df.index.tz)][col]
        return float(y.iloc[-1] / y.iloc[0] - 1) * 100 if len(y) > 1 else None
    except Exception:  # noqa: BLE001
        return None


def official_fund(code: str, frow: Dict[str, Any], price: Any) -> Dict[str, Any]:
    """Timpa angka Yahoo dengan laporan resmi BEI yang SUDAH tersimpan (tanpa akses jaringan di sini)."""
    try:
        sts = fin_report.cached_statements(code)
        if not sts:
            return frow
        sm_, tt = fin_report.summary(sts), fin_report.ttm(sts)
    except Exception:  # noqa: BLE001 — kembali ke Yahoo
        return frow
    out = dict(frow)
    for k_out, k_in in (("rev_growth", "rev_yoy"), ("eps_growth", "ni_yoy"), ("roe", "roe_ann")):
        if sm_.get(k_in) is not None:
            out[k_out] = round(sm_[k_in], 1)
    px = float(price) if is_num(price) else None
    if px and tt.get("eps_ttm") and tt["eps_ttm"] > 0 and "USD" not in str(sm_.get("currency", "")).upper():
        out["pe"] = round(px / tt["eps_ttm"], 1)
    if px and tt.get("bvps") and tt["bvps"] > 0 and "USD" not in str(sm_.get("currency", "")).upper():
        out["pbv"] = round(px / tt["bvps"], 2)
    if sm_.get("der") is not None:
        out["der"] = round(sm_["der"], 2)
    out["fin_source"] = f"laporan resmi BEI · {sm_.get('period')}, PER basis {tt.get('basis', '12 bulan terakhir')}"
    if sm_.get("bank"):
        out["fin_extra"] = (f"CASA {_pctx(sm_.get('casa'))}, LDR {_pctx(sm_.get('ldr'))}, NIM ±{_pctx(sm_.get('nim_est'))}, "
                            f"cost of credit {_pctx(sm_.get('coc'), 2)} (info, tidak menambah poin)")
    elif sm_.get("cfo_ni") is not None:
        out["fin_extra"] = (f"Arus kas operasi {sm_['cfo_ni']:.2f}× laba".replace(".", ",")
                            + (f", DER {sm_['der']:.2f}×".replace(".", ",") if sm_.get("der") is not None else "")
                            + " (info, tidak menambah poin)")
    return out


def insider_notes_for(code: str, cats: Any) -> List[Dict[str, Any]]:
    """Catatan manual + transaksi insider yang dibaca otomatis dari PDF laporan kepemilikan BEI (cache per PDF)."""
    manual = list(srp.load_insider_notes(code) or [])
    events = [e for e in (getattr(cats, "events", None) or []) if e.type_key == "INSIDER"]
    if not events:
        return manual
    try:
        with st.spinner(f"Membaca {len(events)} laporan insider {code} dari BEI (sekali, lalu tersimpan)…"):
            auto, _info = insider.auto_notes(events)
    except Exception:  # noqa: BLE001 — catatan otomatis opsional
        auto = []
    return manual + auto


def build_stock_reports(tickers: List[str]) -> Tuple[List[Any], Dict[str, Any]]:
    """Laporan 6 langkah per saham + data bersama (fundamental universe, flow, skor) untuk peta sektor."""
    results = {r.ticker: r for r in analyze_many(tickers, "1d") if r.ok}
    fund_df, _ = cached_fundamentals(tuple(dict.fromkeys(list(LARGE_UNIVERSE.get("IDX", [])) + tickers)),
                                     st.session_state.nonce)
    fund = fund_df.set_index("ticker") if not fund_df.empty else pd.DataFrame()
    flow, flow_info = cached_flow_ytd(date.today().year, st.session_state.nonce)
    live = load_v2_live().get("IDX")
    sec_avg = srp.sector_averages(live.scores, fund_df) if live is not None and not fund_df.empty else {}
    macro, market = macro_now(), market_context("IDX", st.session_state.nonce)
    year_start = pd.Timestamp(date.today().year, 1, 1)
    reports = []
    for t in tickers:
        r = results.get(t)
        if r is None:
            continue
        code = t.replace(".JK", "")
        _v2, sc = _v2_score_for(t, "IDX")
        try:
            cats = ce.get_catalysts(t, 90)
        except Exception:  # noqa: BLE001
            cats = None
        try:
            news = cached_ticker_news(t, st.session_state.nonce)
        except Exception:  # noqa: BLE001
            news = None
        com = IDX_COMMODITY_MAP.get(code)
        frow = official_fund(code, fund.loc[t].to_dict() if t in fund.index else {}, r.snapshot.get("close"))
        # konfluensi = definisi sama dengan Peringkat cepat (katalis 30 hari) → keputusan sama di semua halaman
        reports.append(srp.build_report(
            r, sc, confluence_for(r), frow, fund_df, srp.flow_stats(flow, code, year_start), cats,
            news, market, macro, _ytd_pct(t), commodity=com,
            commodity_trend=cached_commodity_trend(com, st.session_state.nonce) if com else None,
            sector_avg=sec_avg.get(str(frow.get("sector"))), insider_notes=insider_notes_for(code, cats)))
        reports[-1].timing["r"] = r
    return reports, {"fund": fund_df, "flow": flow, "flow_info": flow_info,
                     "failed": [t for t in tickers if t not in results]}


def _step_html(n: int, step: Any) -> str:
    rows = "".join(
        f'<div class="qp-step-q qp-ans-{a.tone}"><span class="qp-step-n">{CIRCLED[k] if k < len(CIRCLED) else "•"}</span>'
        f'<div><b>{esc(a.q)}</b> {esc(a.a)}</div><span class="qp-step-ic">{ANS_ICON.get(a.tone, "•")}</span></div>'
        for k, a in enumerate(step.answers))
    links = " · ".join(f'<a href="{esc(u)}" target="_blank">{esc(lb)} ↗</a>' for lb, u in step.links)
    return (f'<div class="qp-step qp-step-{step.tone}"><div class="qp-step-head">'
            f'<div class="qp-step-num">{n}</div><div class="qp-step-title"><b>{esc(step.title)} — {esc(step.subtitle)}</b>'
            f'<span>{esc(step.why)}</span></div><div class="qp-step-score"><span class="qp-badge '
            f'{STATUS_BADGE.get(step.status, "qp-badge-neutral")}">{esc(step.status)}</span>'
            + (f'<b>{step.score}</b><small>/100 · {step.weight} poin</small></div></div>' if getattr(step, "available", True)
               else f'<b>—</b><small>tidak dinilai · {step.weight} poin dibagi</small></div></div>')
            + f'<div class="qp-step-body">{rows}'
            + (f'<div class="qp-step-note">{esc(step.note)}</div>' if step.note else "")
            + (f'<div class="qp-step-links">{links}</div>' if links else "") + '</div></div>')


def _risk_table_html(risks: List[Any]) -> str:
    lv = {"besar": ("qp-badge-crit", "Besar"), "minor": ("qp-badge-warn", "Minor"),
          "aman": ("qp-badge-good", "Aman"), "—": ("qp-badge-neutral", "Cek manual")}
    rows = "".join(f'<tr><td><b>{esc(k.category)}</b></td><td>{esc(k.check)}</td><td>{esc(k.finding)}</td>'
                   f'<td><span class="qp-badge {lv.get(k.level, lv["—"])[0]}">{lv.get(k.level, lv["—"])[1]}</span></td></tr>'
                   for k in risks)
    return (f'<table class="qp-risk-table"><thead><tr><th>Kategori</th><th>Yang dicek</th><th>Temuan</th>'
            f'<th>Level</th></tr></thead><tbody>{rows}</tbody></table>')


def render_insider_form(rep: Any) -> None:
    notes = srp.load_insider_notes(rep.code)
    with st.expander(f"Catat transaksi insider {rep.code} ({len(notes)} tercatat)", icon=":material/edit_note:"):
        st.caption("Laporan kepemilikan BEI kini dibaca otomatis. Catat di sini hanya untuk transaksi yang tidak "
                   "terbaca atau dari sumber lain — skor Insider memakai keduanya. Tersimpan di .qp_cache/insider_notes.json.")
        with st.form(f"ins_{rep.code}", clear_on_submit=True, border=False):
            c = st.columns([1.1, 1.6, 1.4, 0.9])
            when = c[0].date_input("Tanggal", value=date.today(), max_value=date.today(), format="DD/MM/YYYY")
            who = c[1].text_input("Nama", placeholder="mis. Djony Bunarto")
            role = c[2].selectbox("Jabatan", srp.ROLES)
            side = c[3].selectbox("Arah", ["beli", "jual"])
            d = st.columns(3)
            shares = d[0].number_input("Jumlah lembar", min_value=0.0, step=1000.0, format="%.0f")
            price = d[1].number_input("Harga transaksi (Rp)", min_value=0.0, step=5.0, format="%.0f")
            pct = d[2].number_input("% tambahan dari kepemilikan sebelumnya", min_value=0.0, step=1.0,
                                    help="Opsional. Mis. punya 100 rb lembar lalu beli 20 rb = 20%. Isi 0 bila "
                                         "tidak tahu.")
            if st.form_submit_button("Simpan transaksi", icon=":material/save:"):
                if shares <= 0 or price <= 0:
                    st.warning("Isi jumlah lembar dan harga.")
                else:
                    srp.add_insider_note(rep.code, when, who, role, side, shares, price, pct or None)
                    st.rerun()
        for k, n in enumerate(notes):
            c1, c2 = st.columns([8, 1], vertical_alignment="center")
            c1.markdown(f"{n['date']} · **{esc(n['who'])}** ({esc(n['role'])}) · {n['side']} "
                        f"{n['shares']:,.0f} lbr @ {srp.rupiah(n['price'])}".replace(",", "."))
            if c2.button("Hapus", key=f"insdel_{rep.code}_{k}", type="tertiary"):
                srp.delete_insider_note(rep.code, k)
                st.rerun()


def render_learn_guide(rep: Any) -> None:
    """Panduan singkat sektor / kategori koin / profil pair untuk aset ini + tombol ke menu Belajar."""
    try:
        g = learn_content.guide_for(rep.asset_class, rep.code, getattr(rep, "sector", "") or "")
    except Exception:  # noqa: BLE001 — panduan opsional
        g = None
    if not g:
        return
    items = "".join(f'<div style="display:grid;grid-template-columns:190px 1fr;gap:12px;padding:6px 0;'
                    f'border-top:1px solid var(--qp-border)"><span style="color:var(--qp-muted)">{esc(n)}</span>'
                    f'<span>{esc(v)}</span></div>' for n, v in g["items"])
    extra = f'<div class="qp-mean" style="color:var(--qp-muted)">{esc(g["extra"])}</div>' if g.get("extra") else ""
    with st.expander(f"Panduan · {g['title']} — yang perlu dicek", icon=":material/school:", expanded=False):
        st.markdown(f'<div class="qp-mean" style="margin:0 0 6px">{esc(g["sub"])}</div>{items}{extra}',
                    unsafe_allow_html=True)
        if PAGES.get("learn") is not None and st.button("Pelajari lengkap di menu Belajar", icon=":material/arrow_forward:",
                                                        key=f"learn_go_{rep.asset_class}_{rep.code}", type="tertiary"):
            wkey, wval = g.get("widget") or (None, None)
            if wkey and wval:
                st.session_state[wkey] = wval
            st.session_state["lc_tab_default"] = g.get("tab")
            st.switch_page(PAGES["learn"])


def _money(v: Optional[float], ccy: str = "") -> str:
    if v is None:
        return "—"
    if "USD" in (ccy or "").upper():
        return f"US${v / 1e6:,.0f} jt".replace(",", ".")
    a = abs(v)
    txt = (f"Rp{v / 1e12:,.2f} T" if a >= 1e12 else f"Rp{v / 1e9:,.0f} M" if a >= 1e9 else f"Rp{v:,.0f}")
    return txt.replace(",", "X").replace(".", ",").replace("X", ".")


def _pctx(v: Optional[float], nd: int = 1, sign: bool = False) -> str:
    if v is None:
        return "—"
    return (f"{v:+.{nd}f}%" if sign else f"{v:.{nd}f}%").replace(".", ",")


def render_fin_panel(rep: Any) -> None:
    """Laporan keuangan resmi kuartalan dari BEI (file XBRL Excel): ringkasan + angka per kuartal + rasio bank."""
    code = rep.code
    stmts = fin_report.cached_statements(code)
    label = (f"Laporan keuangan resmi BEI · {fin_report.summary(stmts).get('period', '')}" if stmts
             else "Laporan keuangan resmi BEI (kuartalan)")
    with st.expander(label, icon=":material/request_quote:", expanded=False):
        c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
        c1.caption("Dari file Excel laporan keuangan di situs BEI (sama dengan PDF resmi). Diambil sekali per laporan "
                   "lalu disimpan; dicek ulang tiap 3 hari untuk laporan baru. Informasi — belum masuk skor.")
        if c2.button("Ambil / perbarui dari BEI" if stmts else "Ambil dari BEI (±30 detik)",
                     key=f"fin_go_{code}", icon=":material/download:", width="stretch"):
            bar = st.progress(0.0, text="Menghubungi BEI…")
            try:
                stmts, info = fin_report.load_statements(
                    code, progress=lambda i, n, t: bar.progress(min(i / max(n, 1), 1.0), text=f"Mengunduh {t}…"))
            finally:
                bar.empty()
            if info.get("errors") and not stmts:
                st.error("Gagal mengambil dari BEI: " + friendly_error(info["errors"][0]))
        if not stmts:
            st.caption("Belum ada data tersimpan untuk saham ini.")
            return
        sm_ = fin_report.summary(stmts)
        ccy = sm_.get("currency", "")
        st.caption(f"{sm_['period']} (s.d. {sm_['end']}, {sm_['months']} bulan) · sektor resmi BEI: "
                   f"{sm_.get('sector') or '—'} · {sm_.get('subsector') or ''}"
                   + (" · laporan dalam USD" if "USD" in ccy.upper() else ""))
        items = [("Laba bersih (YTD)", _money(sm_.get("net_income"), ccy), f"vs tahun lalu {_pctx(sm_.get('ni_yoy'), sign=True)}",
                  "Laba milik entitas induk, kumulatif sejak awal tahun, dibanding periode yang sama tahun lalu",
                  "good" if (sm_.get("ni_yoy") or 0) > 0 else "crit" if (sm_.get("ni_yoy") or 0) < 0 else ""),
                 ("Pendapatan bunga (YTD)" if sm_.get("bank") else "Pendapatan (YTD)", _money(sm_.get("revenue"), ccy),
                  f"vs tahun lalu {_pctx(sm_.get('rev_yoy'), sign=True)}", "", ""),
                 ("ROE disetahunkan", _pctx(sm_.get("roe_ann")), "laba ÷ ekuitas", "Laba YTD disetahunkan ÷ ekuitas", ""),
                 ("Arus kas operasi ÷ laba", f"{sm_['cfo_ni']:.2f}×".replace(".", ",") if sm_.get("cfo_ni") is not None else "—",
                  "≥ 1 = laba jadi kas", "Bank: arus kas operasi ikut naik-turun kredit & simpanan, kurang bermakna", "")]
        if sm_.get("bank"):
            items += [("CASA", _pctx(sm_.get("casa")), "dana murah ÷ DPK", "", ""),
                      ("LDR (konsolidasi)", _pctx(sm_.get("ldr")), "kredit ÷ DPK", "", ""),
                      ("NIM (perkiraan)", _pctx(sm_.get("nim_est"), 2), "bunga bersih ÷ total aset",
                       "Disetahunkan, dibagi rata-rata TOTAL aset. NIM resmi bank dibagi aset produktif → biasanya sedikit lebih tinggi", ""),
                      ("Cost of credit", _pctx(sm_.get("coc"), 2), "pencadangan ÷ kredit", "Beban CKPN disetahunkan ÷ rata-rata kredit", ""),
                      ("CKPN ÷ kredit", _pctx(sm_.get("allow_ratio"), 2), "bantalan cadangan", "", "")]
        else:
            items += [("Margin bersih", _pctx(sm_.get("npm")), f"margin kotor {_pctx(sm_.get('gpm'))}", "", ""),
                      ("DER (utang berbunga)", f"{sm_['der']:.2f}×".replace(".", ",") if sm_.get("der") is not None else "—",
                       f"utang bersih {_money(sm_.get('net_debt'), ccy)}", "Pinjaman bank + obligasi + pinjaman lain ÷ ekuitas", ""),
                      ("Free cash flow (YTD)", _money(sm_.get("fcf"), ccy), "arus kas operasi − capex", "", "")]
        st.markdown(_stat_grid(items), unsafe_allow_html=True)
        qs = [q for q in fin_report.quarterly(stmts) if q.get("net_income") is not None][::-1][-8:]
        if qs:
            t = TOKENS
            yoy = [q.get("net_income_yoy") for q in qs]
            fig = go.Figure(go.Bar(
                x=[q["label"] for q in qs], y=[q["net_income"] for q in qs],
                marker_color=[t["good"] if (v or 0) > 0 else t["crit"] if (v or 0) < 0 else t["text_2"] for v in yoy],
                text=[_pctx(v, sign=True) if v is not None else "" for v in yoy], textposition="outside",
                hovertext=[f"{q['label']}: laba {_money(q['net_income'], ccy)} · vs kuartal sama tahun lalu "
                           f"{_pctx(q.get('net_income_yoy'), sign=True)}" for q in qs], hoverinfo="text"))
            _v2_bar_layout(fig, "Laba bersih per kuartal · label = vs kuartal sama tahun lalu (hijau naik, merah turun)")
            fig.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=30), showlegend=False)
            fig.update_yaxes(showticklabels=False)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        if sm_.get("bank"):
            st.caption("NPL tidak tersedia di file ini — lihat laporan publikasi bank. LDR konsolidasi bisa lebih tinggi "
                       "dari LDR bank saja (anak usaha dibiayai obligasi).")
        render_fin_peers(code, sm_)
        render_holder_value(code, stmts, getattr(rep, "price", None))


def render_fin_peers(code: str, sm_: Dict[str, Any]) -> None:
    """Pembanding sesektor dari laporan resmi BEI yang tersimpan; tombol mengambil yang belum ada."""
    sec = (learn_content.STOCK_SECTOR.get(code) or (None,))[0]
    if not sec:
        return
    peers = [c for c, v in learn_content.STOCK_SECTOR.items() if v[0] == sec and c != code][:7]
    if not peers:
        return
    st.markdown(f"**Pembanding sesektor** · {esc(learn_content.SECTOR_LABEL.get(sec, sec))}")
    missing = [c for c in peers if not fin_report.cached_statements(c)]
    if missing and st.button(f"Ambil data {len(missing)} saham sesektor ({', '.join(missing)}) · ±30 dtk/saham",
                             key=f"fin_peers_{code}", icon=":material/group_add:"):
        bar = st.progress(0.0, text="Mengambil laporan sesektor…")
        for i, c in enumerate(missing, start=1):
            bar.progress((i - 1) / len(missing), text=f"{c} ({i}/{len(missing)})…")
            try:
                fin_report.load_statements(c)
            except Exception:  # noqa: BLE001 — satu emiten gagal, lanjut yang lain
                pass
        bar.empty()
    rows = fin_report.peer_rows([code] + peers)
    if len(rows) < 2:
        st.caption("Belum ada data sesektor tersimpan — tekan tombol di atas.")
        return
    bank = bool(sm_.get("bank"))
    val = research.peer_valuation([r["code"] for r in rows])
    table = []
    for r in rows:
        v = val.get(r["code"], {})
        d = {"Kode": ("▶ " if r["code"] == code else "") + r["code"], "Periode": r.get("period", ""),
             "PER": f"{v['pe']:.1f}×".replace(".", ",") if v.get("pe") else "—",
             "PBV": f"{v['pbv']:.2f}×".replace(".", ",") if v.get("pbv") else "—",
             "Laba YTD vs thn lalu": _pctx(r.get("ni_yoy"), sign=True), "ROE": _pctx(r.get("roe_ann"))}
        if bank:
            d.update({"CASA": _pctx(r.get("casa")), "LDR": _pctx(r.get("ldr")), "NIM ±": _pctx(r.get("nim_est"), 2),
                      "Cost of credit": _pctx(r.get("coc"), 2)})
        else:
            d.update({"Margin bersih": _pctx(r.get("npm")),
                      "DER": f"{r['der']:.2f}×".replace(".", ",") if r.get("der") is not None else "—",
                      "Kas operasi ÷ laba": f"{r['cfo_ni']:.2f}×".replace(".", ",") if r.get("cfo_ni") is not None else "—"})
        table.append(d)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("Periode bisa berbeda antar-emiten bila laporan terbaru belum terbit. ROE & NIM disetahunkan. PER = harga ÷ "
               "laba per saham 12 bulan; PBV = harga ÷ nilai buku per saham (harga dari data tersimpan aplikasi).")


def render_holder_value(code: str, stmts: List[Dict[str, Any]], price: Any) -> None:
    """Nilai untuk pemegang saham: dilusi (dari laporan BEI) & dividen (Yahoo). Info, belum teruji."""
    st.markdown("**Nilai untuk pemegang saham** · riset jangka panjang, belum teruji")
    dil = research.dilution(stmts)
    if dil:
        if dil["flag"]:
            st.warning(f"Jumlah saham naik {dil['pct']:+.1f}% ({dil['from']} → {dil['to']}) — ada dilusi (right issue, "
                       "waran, konversi atau ESOP). Laba per saham pemegang lama ikut terbagi.", icon=":material/call_split:")
        elif dil["buyback"]:
            st.caption(f"Jumlah saham turun {dil['pct']:+.1f}% ({dil['from']} → {dil['to']}) — saham ditarik (buyback).")
        else:
            st.caption(f"Jumlah saham relatif tetap ({dil['pct']:+.1f}% · {dil['from']} → {dil['to']}) — tidak ada dilusi berarti.")
    px = float(price) if is_num(price) else None
    dv = research.dividend_view(code, stmts, px)
    c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
    if c2.button("Perbarui dividen" if dv else "Ambil riwayat dividen", key=f"div_{code}",
                 icon=":material/payments:", width="stretch"):
        try:
            research.fetch_dividends(code)
            dv = research.dividend_view(code, stmts, px)
        except Exception as exc:  # noqa: BLE001
            st.error("Gagal mengambil dividen: " + friendly_error(str(exc)))
    if not dv:
        c1.caption("Riwayat dividen belum diambil (Yahoo Finance, ±2 detik).")
        return
    c1.caption(f"Dividen 12 bulan terakhir Rp{dv['ttm']:,.0f}/saham".replace(",", ".")
               + (f" · yield {_pctx(dv['yield'])}" if dv.get("yield") else "") + f" · sumber {dv['src']}")
    if dv["rows"]:
        st.markdown("Dividen per tahun: " + " · ".join(
            f"**{r['year']}** Rp{r['dps']:,.0f}".replace(",", ".") + (f" ({_pctx(r['payout'], 0)} laba)" if r.get("payout") else "")
            for r in dv["rows"][:5]))
        st.caption("Rasio dividen = dividen yang dibayar di suatu tahun ÷ laba per saham tahun sebelumnya (laporan tahunan "
                   "BEI) — perkiraan, karena dividen interim ikut dihitung di tahun bayarnya.")


def _usd(v: Optional[float]) -> str:
    if v is None:
        return "—"
    a = abs(v)
    txt = (f"US${v / 1e9:,.1f} miliar" if a >= 1e9 else f"US${v / 1e6:,.1f} juta" if a >= 1e6 else f"US${v:,.0f}")
    return txt.replace(",", "X").replace(".", ",").replace("X", ".")


def render_coin_research(rep: Any, expanded: bool = False, title: str = "") -> None:
    """Bedah koin: valuasi vs sekategori, adopsi (fees/revenue), catatan nilai token. Info, belum teruji."""
    base = rep.code
    cat = learn_content.CRYPTO_CATEGORY_OF.get(base)
    peers = [c for c, k in learn_content.CRYPTO_CATEGORY_OF.items() if k == cat and c != base][:8]
    label = f"Bedah koin{' ' + title if title else ''} · riset jangka panjang (belum teruji)"
    box = st.container(border=True) if expanded else st.expander(label, icon=":material/biotech:")
    with box:
        if expanded:
            section(label)
        st.caption("Penyaring risiko & alasan, bukan sinyal beli — pegang crypto > 3 bulan belum terbukti untung "
                   "(Edge Lab). Pertanyaan: produk apa & siapa penggunanya? suplai & unlock? mahal vs sekategori? "
                   "dipakai (fees) atau hanya diperdagangkan? apa yang bisa menggagalkan? apakah sukses proyek "
                   "mengalir ke token?")
        data = research.coin_research(base, peers)
        c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
        if c2.button("Perbarui data" if data else "Ambil data (CoinGecko + DefiLlama)", key=f"coin_res_{base}",
                     icon=":material/download:", width="stretch"):
            with st.spinner("Mengambil valuasi & fees…"):
                data = research.coin_research(base, peers, refresh=True)
        if not data:
            c1.caption("Belum ada data tersimpan untuk koin ini.")
        else:
            c1.caption(f"Data {data['age_h']:.0f} jam lalu" + (" · gagal: " + "; ".join(data["errors"]) if data.get("errors") else ""))
            mk = data.get("markets", {})
            rows = []
            for b in [base] + [p for p in peers if p in mk]:
                m = mk.get(b)
                if not m:
                    continue
                rows.append({"Koin": ("▶ " if b == base else "") + b, "Peringkat": m.get("rank"),
                             "Market cap": _usd(m.get("mcap")), "FDV": _usd(m.get("fdv")),
                             "FDV ÷ MC": f"{m['fdv_mc']:.2f}×".replace(".", ",") if m.get("fdv_mc") else "—",
                             "% suplai beredar": _pctx(m.get("circ_pct")),
                             "Harga 1 tahun": _pctx(m.get("chg_1y"), sign=True)})
            if rows:
                st.markdown(f"**Valuasi vs sekategori** · {esc(cat or 'tanpa kategori')}")
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption("FDV ÷ MC tinggi (> 2×) = banyak token belum beredar → tekanan jual saat unlock.")
            ad = data.get("adoption", {})
            fees, rev = ad.get("dailyFees"), ad.get("dailyRevenue")
            mc = (mk.get(base) or {}).get("mcap")
            if fees or rev:
                items = []
                if fees:
                    items.append(("Fees 30 hari", _usd(fees["30d"]), f"vs 30 hari sebelumnya {_pctx(fees.get('trend'), sign=True)}",
                                  "Biaya yang dibayar pengguna · " + ", ".join(fees.get("entries", [])),
                                  "good" if (fees.get("trend") or 0) > 0 else "crit" if (fees.get("trend") or 0) < -20 else ""))
                if rev:
                    items.append(("Revenue 30 hari", _usd(rev["30d"]), f"vs 30 hari sebelumnya {_pctx(rev.get('trend'), sign=True)}",
                                  "Bagian fees yang diterima protokol / pemegang token", ""))
                    if mc and rev["30d"] > 0:
                        items.append(("MC ÷ revenue setahun", f"{mc / (rev['30d'] * 12):,.0f}×".replace(",", "."),
                                      "mirip PER", "Market cap ÷ (revenue 30 hari × 12). Bandingkan dengan sekategori", ""))
                st.markdown("**Adopsi** · DefiLlama", unsafe_allow_html=False)
                st.markdown(_stat_grid(items), unsafe_allow_html=True)
            else:
                st.caption("Tidak ada data fees/revenue di DefiLlama untuk koin ini (umum untuk memecoin & token tanpa "
                           "produk berbayar) — nilainya bergantung pada permintaan pasar saja.")
        notes = research.load_notes()
        txt = st.text_area("Catatan nilai token (manual)", value=notes.get(base, ""), key=f"coin_note_{base}",
                           placeholder="Mis.: fee dibagi ke staker? buyback & burn? hanya token tata kelola?", height=80)
        if txt != notes.get(base, "") and st.button("Simpan catatan", key=f"coin_note_save_{base}"):
            research.save_note(base, txt)
            st.toast("Catatan disimpan")


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def _cot_gold_cached(nonce: int) -> Dict[str, Any]:
    return gold_cme.fetch_cot_gold()


@st.cache_data(ttl=600, show_spinner=False)
def _gc_price_cached(nonce: int) -> Optional[float]:
    return gold_cme.futures_price()


def render_gold_cme(expanded: bool = False) -> None:
    """Panel emas gaya CME: COT hedge fund (otomatis), basis futures−MT, level opsi tempelan. Info, belum teruji."""
    box = (st.container(border=True) if expanded else
           st.expander("Panel emas · CME (COT, basis, level opsi) — info, belum teruji", icon=":material/workspace_premium:"))
    with box:
        cot = _cot_gold_cached(st.session_state.nonce)
        if cot.get("ok"):
            fmt = lambda v: f"{v:+,.0f}".replace(",", ".") if v is not None else "—"  # noqa: E731
            st.markdown(_stat_grid([
                (f"Net {cot['kind'].split(' (')[0]}", f"{cot['net']:,.0f}".replace(",", "."), f"laporan {cot['date']}",
                 "Posisi beli − jual hedge fund di futures emas COMEX (CFTC, rilis tiap Jumat untuk data Selasa)", ""),
                ("Perubahan 1 minggu", fmt(cot.get("chg_1w")), "kontrak", "", ""),
                ("Perubahan 4 minggu", fmt(cot.get("chg_4w")), cot["reading"], "",
                 "good" if (cot.get("chg_4w") or 0) > 0 else "crit" if (cot.get("chg_4w") or 0) < 0 else "")]),
                unsafe_allow_html=True)
        else:
            st.caption(f"COT tidak bisa diambil: {cot.get('error', '—')}")
        saved = gold_cme.load_levels()
        fut = _gc_price_cached(st.session_state.nonce)
        c1, c2, c3 = st.columns([1.2, 1.2, 1.6], vertical_alignment="bottom")
        c1.metric("Futures emas GC (bulan aktif)", f"{fut:,.1f}".replace(",", "#").replace(".", ",").replace("#", ".")
                  if fut else "—", help="Harga ini juga dipakai chart XAUUSD di aplikasi")
        mt = c2.number_input("Harga XAUUSD di MetaTrader Anda", min_value=0.0, value=float(saved.get("mt_price") or 0.0),
                             step=0.1, format="%.1f", key="gold_mt_price")
        basis = (fut - mt) if fut and mt else None
        c3.markdown(f"**Basis:** {basis:+.1f} poin".replace(".", ",") if basis is not None else
                    "**Basis:** isi harga MT Anda", help="Setiap strike CME dikurangi basis = level di MetaTrader Anda")
        txt = st.text_area("Tempel level opsi dari QuikStrike (satu baris per strike: strike, Call OI, Put OI)",
                           value=saved.get("text", ""), height=110, key="gold_levels_txt",
                           placeholder="3600 554 521\n3650 175 151\n3675 139 162\n3700 300 266")
        e1, e2 = st.columns([2, 1], vertical_alignment="bottom")
        expiry = e1.selectbox("Kedaluwarsa opsi", ["0 DTE (hari ini)", "Mingguan", "Bulanan"], key="gold_exp",
                              index=["0 DTE (hari ini)", "Mingguan", "Bulanan"].index(saved.get("expiry", "0 DTE (hari ini)"))
                              if saved.get("expiry") in ("0 DTE (hari ini)", "Mingguan", "Bulanan") else 0)
        if e2.button("Simpan & gambar di chart", key="gold_save", width="stretch", icon=":material/save:"):
            saved = gold_cme.save_levels(txt, mt or None, expiry)
            st.toast(f"{len(saved['rows'])} strike disimpan")
        rows = gold_cme.parse_levels(txt)
        summ = gold_cme.summarize_levels(rows, fut, basis)
        if summ:
            items = []
            for r in summ["top"]:
                lvl = r["mt"] if r.get("mt") is not None else r["strike"]
                items.append((f"Strike {r['strike']:,.0f}".replace(",", "."),
                              f"{lvl:,.1f}".replace(",", "#").replace(".", ",").replace("#", "."),
                              f"{r['total']:,.0f} kontrak · {r['dom']}".replace(",", "."),
                              f"{'Harga MT (strike − basis)' if r.get('mt') is not None else 'Harga futures (isi harga MT untuk konversi)'}"
                              f" · {r['side']} · Call {r['call']:,.0f} / Put {r['put']:,.0f}", ""))
            st.markdown(_stat_grid(items), unsafe_allow_html=True)
            mp = summ.get("max_pain_mt") if summ.get("max_pain_mt") is not None else summ.get("max_pain")
            mp_txt = (f"Max pain {mp:,.1f}".replace(",", "#").replace(".", ",").replace("#", ".") + " · ") if mp else ""
            st.caption(mp_txt + f"Rasio Put/Call {summ['pcr']:.2f}".replace(".", ",") + " · tersimpan " + str(saved.get("date", "—"))
                       + " · level 4 strike terbesar & max pain digambar di chart XAUUSD (≤ 3 hari).")
        st.caption("Belum teruji: data opsi per strike historis berbayar, jadi klaim 'magnet' / 'atap' tidak bisa dibuktikan. "
                   "Pakai sebagai peta level, bukan sinyal. Uji COT → emas (Des 2026, 1.060 laporan sejak 2006): hedge fund "
                   "menambah beli TIDAK terbukti mendahului emas naik (selisih +0,4% per 20 hari, rentang memuat 0).")


def render_fx_macro(rep: Any) -> None:
    """Rapor ekonomi dua mata uang pair: suku bunga, inflasi, suku bunga riil. Info, belum teruji."""
    pair = str(rep.code)
    base, quote = pair[:3], pair[3:6]
    with st.expander("Rapor ekonomi · riset (belum teruji)", icon=":material/account_balance:"):
        manual = (cbe._read_cache().get("BI") or {}).get("manual") or {}
        cb = _safe_call(cached_cb_snapshot, st.session_state.nonce, str(manual.get("saved", "")))
        rows = research.fx_scorecard([c for c in (base, quote) if c in research.CCY_AREA], cb)
        c1, c2 = st.columns([3, 1.3], vertical_alignment="center")
        age = rows[0].get("cpi_age_h") if rows else None
        if c2.button("Perbarui inflasi" if age is not None else "Ambil inflasi (OECD)", key=f"cpi_{pair}",
                     icon=":material/download:", width="stretch"):
            with st.spinner("Mengambil inflasi…"):
                res = research.fetch_cpi()
            if res.get("errors") and not res.get("cpi"):
                st.error("Gagal: " + "; ".join(f"{k}: {v}" for k, v in res["errors"].items()))
            rows = research.fx_scorecard([c for c in (base, quote) if c in research.CCY_AREA], cb)
            age = 0.0
        if base == "XAU":
            c1.caption("Emas tidak punya suku bunga — yang relevan suku bunga riil USD: naik = biasanya menekan emas.")
        if not rows:
            return
        c1.caption("Suku bunga dari menu Bank sentral; inflasi tahunan dari OECD"
                   + (f" ({age:.0f} jam lalu)" if age is not None else " — belum diambil"))
        items = []
        for r in rows:
            infl = ((_pctx(r.get("cpi")) + f" ({r['cpi_period']}{', lama' if r.get('cpi_stale') else ''}"
                     + (f", {r['cpi_trend']}" if r.get("cpi_trend") else "") + ")") if r.get("cpi") is not None
                    else "inflasi tidak tersedia")
            real = r.get("real")
            items.append((f"{r['ccy']} · {r.get('bank') or 'bank sentral'}",
                          f"riil {_pctx(real, 1, sign=True)}" if real is not None else _pctx(r.get("rate"), 2),
                          f"bunga {_pctx(r.get('rate'), 2)} · inflasi {infl}",
                          "Suku bunga riil = suku bunga kebijakan − inflasi tahunan. Perubahan terakhir: "
                          + (r.get("last_change") or "—"),
                          "good" if (real or 0) > 1 else "crit" if real is not None and real < 0 else ""))
        st.markdown(_stat_grid(items), unsafe_allow_html=True)
        line = research.pair_reading(base, quote, rows)
        if line:
            st.caption(line)


def report_decision(rep: Any) -> Any:
    """Keputusan pusat untuk satu laporan (memakai konfluensi & hasil 1d yang sudah dihitung laporan)."""
    return assess(rep.ticker, rep.asset_class, r=rep.timing.get("r"), conf=rep.timing.get("conf"))


def _pillar_light(step: Any) -> Tuple[str, str, str]:
    """(ikon, kelas badge, keterangan singkat) satu pilar untuk baris konfluensi."""
    if not getattr(step, "available", True):
        return "?", "qp-badge-neutral", "tanpa data"
    sc = step.score
    if step.key == "redflag":
        return (("✅", "qp-badge-good", "aman") if sc >= 75 else ("⚠", "qp-badge-warn", "perhatikan") if sc >= 50
                else ("✖", "qp-badge-crit", "red flag"))
    return (("✅", "qp-badge-good", "mendukung") if sc >= 75 else ("•", "qp-badge-neutral", "netral") if sc >= 50
            else ("✖", "qp-badge-crit", "lemah"))


def _short(text: str, n: int = 110) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def summary_html(rep: Any, d: Any) -> str:
    """Ringkasan terarah: keputusan · lampu konfluensi · 3 pendukung · 3 pelemah · data kosong · langkah."""
    noun = dc.NOUN.get(d.asset_class, "aset")
    color = TOKENS[KIND_COLOR[rep.verdict_kind]]
    # baris lampu: timing (teruji) dulu, lalu pilar 6 langkah
    t_cls = d.badge_class
    t_txt = (f"Q{d.quintile} · {d.pct:.0f}" if d.pct is not None and d.quintile is not None else "belum teruji")
    chips = [f'<span class="qp-badge {t_cls}" title="Skor Kekuatan — satu-satunya yang teruji">Timing · {esc(t_txt)}</span>']
    if d.konf_tier:
        chips.append(f'<span class="qp-badge {"qp-badge-good" if d.konf_tier == "tinggi" else "qp-badge-neutral"}" '
                     f'title="Konfluensi = pemecah seri di antara kandidat">Konfluensi {esc(d.konf_tier)}</span>')
    for key in list(rep.order) + (["redflag"] if "redflag" not in rep.order else []):
        stp = rep.steps.get(key)
        if stp is None:
            continue
        ico, cls, word = _pillar_light(stp)
        name = stp.title.split(" — ")[0]
        chips.append(f'<span class="qp-badge {cls}" title="{esc(word)} · {stp.score}/100">{ico} {esc(name)}</span>')
    # pendukung & pelemah
    pros: List[str] = []
    if d.is_candidate and d.calib and d.calib.get("beat") is not None:
        pros.append(f"Timing teruji Q{d.quintile}: {d.calib['beat']:.0f}% kali di atas median {noun} lain dalam "
                    f"{d.calib.get('horizon', 20)} hari (acak = 50%)")
    cons: List[str] = []
    missing: List[str] = []
    for key in rep.order:
        stp = rep.steps.get(key)
        if stp is None:
            continue
        if not getattr(stp, "available", True):
            missing.append(stp.title.split(" — ")[0])
            continue
        for a_ in stp.answers:
            txt = _short(re.sub(r"\s*\([^)]*\)", "", f"{a_.q.rstrip('?')}: {a_.a}"))
            if a_.tone == "good" and len(pros) < 3:
                pros.append(txt)
            elif a_.tone == "bad" and len(cons) < 3:
                cons.append(txt)
    for rk in sorted(rep.risks, key=lambda r: {"besar": 0, "minor": 1}.get(r.level, 9)):
        if rk.level in ("besar", "minor") and len(cons) < 3:
            cons.append(("⛔ " if rk.level == "besar" else "") + _short(f"{rk.category}: {rk.finding}"))
    if d.quintile == 1:
        cons.insert(0, "Timing teruji: Q1 — kelompok yang historis paling tertinggal")
    lst = lambda items, empty: ("".join(f"<li>{esc(x)}</li>" for x in items[:3])  # noqa: E731
                                or f'<li style="color:var(--qp-muted)">{empty}</li>')
    fit = dc.style_fit(d)
    fit_txt = " · ".join(lbl for lbl, _ in fit[:2]) if fit else ""
    rec = dc.reconcile(d, rep.verdict_kind, rep.grade)
    meta = " · ".join(f"{k} {v}" for k, v in rep.metrics.items() if str(v).strip() not in ("", "—"))[:160]
    return (
        f'<div class="qp-hero" style="margin-bottom:10px">'
        f'<div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:flex-start">'
        f'<div><div class="qp-hero-label">{esc(rep.code)} · {esc(rep.name)}{tip("Keputusan")}</div>'
        f'<div style="margin:8px 0 6px"><span class="qp-badge {d.badge_class}" style="font-size:1.05rem;padding:7px 14px">'
        f'{esc(d.label)}</span></div>'
        f'<div class="qp-mean" style="margin:0">{esc(meta)}</div></div>'
        f'<div style="text-align:right"><div class="qp-hero-label">Alasan{tip("Grade alasan")}</div>'
        f'<div style="font-size:1.6rem;font-weight:700;color:{color}">{esc(rep.grade)}</div>'
        f'<div style="font-size:.78rem;color:var(--qp-muted)">{esc(rep.verdict)}</div></div></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 4px">{"".join(chips)}</div>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin-top:10px">'
        f'<div><div style="font-weight:600;color:var(--qp-good-text)">✔ Mendukung</div>'
        f'<ul style="margin:4px 0 0 18px;padding:0">{lst(pros, "Belum ada alasan kuat")}</ul></div>'
        f'<div><div style="font-weight:600;color:var(--qp-crit-text)">✖ Melemahkan / risiko</div>'
        f'<ul style="margin:4px 0 0 18px;padding:0">{lst(cons, "Tidak ada temuan negatif")}</ul></div></div>'
        + (f'<div class="qp-mean" style="color:var(--qp-muted);margin-top:8px">Tanpa data (cek manual): '
           f'{esc(", ".join(missing))}</div>' if missing else "")
        + f'<div class="qp-mean" style="margin-top:10px;padding-top:8px;border-top:1px solid var(--qp-border)">'
          f'<b>→ Langkah:</b> {esc(d.action)}'
        + (f'<br><b>Cocok untuk:</b> {esc(fit_txt)}' if fit_txt else "")
        + (f'<br><span style="color:var(--qp-muted)">{esc(rec)}</span>' if rec else "")
        + "</div></div>")


def render_stock_report(rep: Any, show_open: bool = True, d: Any = None, show_decision: bool = True) -> None:
    """Ringkasan terarah di atas; rincian 6 langkah, laporan resmi & riset dilipat di bawahnya."""
    d = d or report_decision(rep)
    color = TOKENS[KIND_COLOR[rep.verdict_kind]]
    st.markdown(summary_html(rep, d), unsafe_allow_html=True)
    render_learn_guide(rep)
    if rep.asset_class == "IDX":
        render_fin_panel(rep)
    elif rep.asset_class == "CRYPTO":
        render_coin_research(rep)
    elif rep.asset_class == "FOREX":
        render_fx_macro(rep)
        if str(rep.code).upper().startswith("XAU"):
            render_gold_cme()
    if not st.toggle("Tampilkan rincian 6 langkah (jawaban, sumber, tabel risiko)",
                     key=f"rep_detail_{rep.asset_class}_{rep.code}"):
        _report_actions(rep, show_open)
        return
    for n, key in enumerate(rep.order[:4], start=1):
        st.markdown(_step_html(n, rep.steps[key]), unsafe_allow_html=True)
        if key == "insider":
            render_insider_form(rep)
        if key == "catalyst" and rep.asset_class == "CRYPTO":
            render_unlock_form(rep)
    st.markdown(_step_html(5, rep.steps["redflag"]), unsafe_allow_html=True)
    st.markdown(_risk_table_html(rep.risks), unsafe_allow_html=True)
    bars = "".join(
        f'<div class="qp-wbar"><span>{esc(rep.steps[k].title)}</span><div class="qp-wbar-track">'
        f'<div class="qp-wbar-fill qp-step-{rep.steps[k].tone}" style="width:{rep.steps[k].score}%"></div></div>'
        + (f'<b>{rep.steps[k].points:.0f}/{rep.steps[k].weight}</b></div>' if getattr(rep.steps[k], "available", True)
           else f'<b style="color:var(--qp-muted)">tanpa data</b></div>') for k in rep.order)
    if getattr(rep, "missing", None):
        bars += (f'<div class="qp-step-note">Dinilai dari {rep.coverage}/100 bobot — {esc(", ".join(rep.missing))} '
                 f'tanpa data, bobotnya dibagi proporsional ke faktor lain (bukan dihitung 0).</div>')
    checks = "".join(f'<div>{"✔" if ok else "✘"} {esc(t)}</div>' for t, ok in rep.checks)
    ups = "".join(f"<li>{esc(u)}</li>" for u in rep.upgrades[:5])
    st.markdown(
        f'<div class="qp-step qp-step-good"><div class="qp-step-head"><div class="qp-step-num">6</div>'
        f'<div class="qp-step-title"><b>{esc(rep.score_title)}</b><span>{esc(rep.score_sub)}</span></div>'
        f'<div class="qp-step-score"><b style="color:{color}">{esc(rep.grade)}</b><small> grade</small></div></div>'
        f'<div class="qp-step-body">{bars}<div class="qp-rep-verdict qp-verdict-{rep.verdict_kind}">'
        f'<span class="v" style="color:{color}">{esc(rep.verdict)} · {esc(rep.grade)}</span>'
        f'<div class="qp-checks">{checks}</div><div style="margin-top:6px">{esc(rep.plan)}</div></div>'
        + (f'<div class="qp-step-note"><b>Naik kelas bila:</b><ul>{ups}</ul></div>' if ups else "")
        + '</div></div>', unsafe_allow_html=True)
    _report_actions(rep, show_open)


def _report_actions(rep: Any, show_open: bool) -> None:
    c1, c2 = st.columns(2)
    in_wl = rep.code in srp.load_watchlist()
    if c1.button("Sudah di watchlist" if in_wl else "Simpan ke watchlist", key=f"wl_{rep.asset_class}_{rep.code}",
                 disabled=in_wl, icon=":material/bookmark_add:", width="stretch"):
        srp.add_to_watchlist(rep)
        st.rerun()
    if show_open and c2.button(f"Buka detail {rep.code} (chart & kalkulator lot)", key=f"rep_open_{rep.asset_class}_{rep.code}",
                 icon=":material/open_in_new:", width="stretch"):
        open_detail(rep.ticker, "analysis")


# --- Crypto & Forex ---------------------------------------------------------

def _safe_call(fn: Any, *args: Any) -> Any:
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001 — data opsional
        return None


@st.cache_data(ttl=6 * 3600, show_spinner=False, max_entries=64)
def cached_funding_feats(ticker: str, nonce: int) -> Optional[pd.DataFrame]:
    try:
        import crypto_flow as _cfl  # lokal: hanya untuk laporan crypto
        hist, _src = _cfl.load_funding_history(ticker, since=date.today() - timedelta(days=60))
        return _cfl.funding_features(hist)
    except Exception:  # noqa: BLE001
        return None


def _hist(ticker: str) -> Optional[pd.DataFrame]:
    try:
        return load_history(ticker, "1d")[0]
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=3 * 3600, show_spinner=False, max_entries=64)
def cached_coin_flow(ticker: str, nonce: int, day: str) -> Dict[str, Any]:
    """Akun top / OI / taker Binance (disimpan harian ke .qp_cache/onchain) → ringkasan 7 hari."""
    try:
        hist = co.coin_flow(ticker)
        df = _hist(ticker)
        close = (df["Close"] if "Close" in df.columns else df["close"]) if df is not None else None
        return co.summarize_coin(hist, close)
    except Exception:  # noqa: BLE001
        return {}


@st.cache_data(ttl=3 * 3600, show_spinner=False, max_entries=4)
def cached_market_flow(nonce: int, day: str) -> Dict[str, Any]:
    prem = stable = None
    src = "Coinbase"
    try:
        df = _hist("BTC/USDT")
        usd, src = co.fetch_usd_daily(150)
        prem = co.coinbase_premium(usd, df["Close"] if "Close" in df.columns else df["close"])
    except Exception:  # noqa: BLE001 — bursa AS diblokir → snapshot harian lewat CoinGecko
        try:
            prem, src = co.premium_history(), "Coinbase via CoinGecko"
        except Exception:  # noqa: BLE001
            prem = None
    try:
        stable = co.fetch_stablecoin_supply()
    except Exception:  # noqa: BLE001
        stable = None
    return co.market_flow(prem, stable, src)


@st.cache_data(ttl=12 * 3600, show_spinner=False, max_entries=16)
def cached_supply(bases: Tuple[str, ...], nonce: int) -> Dict[str, Dict[str, Any]]:
    try:
        return co.fetch_supply(list(bases))
    except Exception:  # noqa: BLE001
        return {}


@st.cache_resource(show_spinner=False)
def _snapshot_started(day: str) -> bool:
    """Sekali per hari: simpan akun top/OI/taker koin bawaan di latar belakang (bahan uji Januari 2027)."""
    import threading

    def _run() -> None:
        for t in PRESET_UNIVERSE.get("CRYPTO", []):
            try:
                co.coin_flow(t)
            except Exception:  # noqa: BLE001
                pass
    threading.Thread(target=_run, name="qp-onchain-snapshot", daemon=True).start()
    return True


def build_crypto_reports(tickers: List[str]) -> Tuple[List[Any], Dict[str, Any]]:
    import macro_sentiment_fetcher as _msf
    results = {r.ticker: r for r in analyze_many(tickers, "1d") if r.ok}
    macro = macro_now()
    market = market_context("CRYPTO", st.session_state.nonce)
    btc_df = _hist("BTC/USDT")
    day = date.today().isoformat()
    with st.spinner("Memuat aliran dana & data whale…"):
        mflow = cached_market_flow(st.session_state.nonce, day)
        supply = cached_supply(tuple(sorted({t.split("/")[0] for t in tickers})), st.session_state.nonce)
    lab = {"premium": co.lab_verdict("premium"), "stable": co.lab_verdict("stable")}
    reports = []
    for t in tickers:
        r = results.get(t)
        if r is None:
            continue
        base = t.split("/")[0].upper()
        info = _msf.normalize_ticker(t)
        deriv = _safe_call(_msf.fetch_crypto_derivatives_sentiment, info.exchange_symbol or "")
        _v2, sc = _v2_score_for(t, "CRYPTO")
        news = _safe_call(cached_ticker_news, t, st.session_state.nonce)
        rep = mrp.build_crypto_report(
            r, sc, _hist(t), btc_df, deriv, cached_funding_feats(t, st.session_state.nonce),
            macro.get("btc_dominance"), macro.get("fear_greed"), news, market,
            coin_flow=cached_coin_flow(t, st.session_state.nonce, day), mkt_flow=mflow, lab=lab,
            supply=supply.get(base), unlocks=co.load_unlocks(base))
        rep.timing["conf"] = _safe_call(confluence_for, r)      # dipakai keputusan pusat (assess)
        rep.timing["r"] = r
        reports.append(rep)
    return reports, {"failed": [t for t in tickers if t not in results]}


def render_unlock_form(rep: Any) -> None:
    notes = co.load_unlocks(rep.code)
    with st.expander(f"Catat jadwal unlock {rep.code} ({len(notes)} tercatat)", icon=":material/lock_open:"):
        st.caption("Ambil dari Tokenomist / CryptoRank (tautan di atas). Unlock ≥2% suplai dalam 30 hari = red flag "
                   "besar. Tersimpan di komputer Anda (.qp_cache/unlock_notes.json).")
        with st.form(f"unl_{rep.code}", clear_on_submit=True, border=False):
            c = st.columns([1.2, 1, 2])
            when = c[0].date_input("Tanggal unlock", value=date.today() + timedelta(days=7), format="DD/MM/YYYY")
            pct = c[1].number_input("% dari suplai beredar", min_value=0.0, max_value=100.0, step=0.1)
            note = c[2].text_input("Catatan", placeholder="mis. tim & investor (cliff)")
            if st.form_submit_button("Simpan jadwal", icon=":material/save:"):
                if pct <= 0:
                    st.warning("Isi persentase suplai.")
                else:
                    co.add_unlock(rep.code, when, pct, note)
                    st.rerun()
        for k, n in enumerate(notes):
            c1, c2 = st.columns([8, 1], vertical_alignment="center")
            c1.markdown(f"{n['date']} · **{n['pct']:g}%** suplai" + (f" · {esc(n['note'])}" if n.get("note") else ""))
            if c2.button("Hapus", key=f"unldel_{rep.code}_{k}", type="tertiary"):
                co.delete_unlock(rep.code, k)
                st.rerun()


def _fx_events_24h(radar: Any, ccys: Tuple[str, ...]) -> List[str]:
    out = []
    if radar is None:
        return out
    for i in getattr(radar, "events", []) or []:
        ev = i.event
        if ev.currency in ccys and str(ev.impact).lower().startswith("high") and 0 <= i.hours_to_event <= 24:
            out.append(f"{ev.currency} {ev.title} · {i.hours_to_event:.0f} jam lagi")
    return out


def build_fx_reports(tickers: List[str]) -> Tuple[List[Any], Dict[str, Any]]:
    import macro_sentiment_fetcher as _msf
    results = {r.ticker: r for r in analyze_many(tickers, "1d") if r.ok}
    macro = macro_now()
    manual = (cbe._read_cache().get("BI") or {}).get("manual") or {}
    cb = _safe_call(cached_cb_snapshot, st.session_state.nonce, str(manual.get("saved", "")))
    radar = _safe_call(get_news_radar, False)
    reports = []
    for t in tickers:
        r = results.get(t)
        if r is None:
            continue
        pair = r.display.replace("/", "").replace("=X", "")
        base, quote = pair[:3], pair[3:6]
        retail = _safe_call(_msf.fetch_forex_retail_sentiment, pair)
        cot = _safe_call(_msf.fetch_cot_positioning, base, quote)
        dxy = macro.get("dxy")
        align = _safe_call(_msf.dxy_pair_alignment, base, quote, dxy) if dxy is not None else None
        tech = {}
        for d in (1, -1):
            fs = cf.technical_factors(r, d)
            tech[d] = (sum(1 for f in fs if f.status == 1), sum(1 for f in fs if f.status == -1))
        reports.append(mrp.build_fx_report(r, retail, cot, align, macro.get("risk_status"), cb,
                                           _fx_events_24h(radar, (base, quote)), tech))
    return reports, {"failed": [t for t in tickers if t not in results]}


def build_reports(asset_class: str, tickers: List[str]) -> Tuple[List[Any], Dict[str, Any]]:
    if asset_class == "IDX":
        return build_stock_reports(tickers)
    if asset_class == "CRYPTO":
        return build_crypto_reports(tickers)
    return build_fx_reports(tickers)


ANALYSIS_EXAMPLE = {"IDX": "asii pwon bbri", "CRYPTO": "btc eth sol", "FOREX": "eurusd gbpusd usdjpy xauusd"}
FX_DEFAULT = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "XAUUSD"]


def render_analysis(asset_class: str, default: Optional[List[str]] = None) -> Tuple[List[Any], Dict[str, Any]]:
    """Form 1–6 kode → tabel perbandingan + laporan 6 langkah per aset."""
    key = f"an_{asset_class}"
    with st.form(f"{key}_form", border=False):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        text = c1.text_input("Kode (1–6, pisahkan spasi/koma)", key=f"{key}_text",
                             placeholder=f"contoh: {ANALYSIS_EXAMPLE[asset_class]}",
                             help="Saham IDX tanpa .JK boleh · Crypto cukup kodenya (SOL = SOL/USDT) · Forex 6 huruf, "
                                  "emas: XAUUSD. Kalimat laporan disusun otomatis dari data (bukan AI).")
        go_btn = c2.form_submit_button("Analisa", type="primary", width="stretch", icon=":material/query_stats:")
    if go_btn:
        st.session_state[f"{key}_list"] = parse_tickers(text, asset_class)[:6]
        if text and not st.session_state[f"{key}_list"]:
            st.warning("Kode tidak dikenali untuk pasar ini.")
    tickers = st.session_state.get(f"{key}_list") or list(default or [])
    if not tickers:
        st.markdown('<div class="qp-empty">Ketik kode lalu tekan Analisa. Tiap aset dinilai 6 langkah lalu '
                    'dibandingkan. Atau lihat Peringkat cepat di bawah.</div>', unsafe_allow_html=True)
        return [], {}
    reports, shared = build_reports(asset_class, tickers)
    if shared.get("failed"):
        st.caption("Gagal dimuat: " + ", ".join(t.replace(".JK", "") for t in shared["failed"]))
    if shared.get("flow_info", {}).get("error") and shared.get("flow") is not None and shared["flow"].empty:
        st.caption(f"Aliran asing tidak tersedia: {friendly_error(shared['flow_info']['error'])}")
    decs = {x.code: report_decision(x) for x in reports}
    if len(reports) >= 2:
        # Urutan = keputusan teruji dulu (kandidat → Skor Kekuatan → konfluensi), lalu nilai alasan
        ranked = sorted(reports, key=lambda x: (decs[x.code].sort_key, x.total), reverse=True)
        st.markdown('<div class="qp-summary">Urutan: ' + " · ".join(
            f'<b>{i + 1}. {esc(x.code)}</b> {esc(decs[x.code].label)} · alasan {esc(x.grade)}'
            for i, x in enumerate(ranked)) + '</div>', unsafe_allow_html=True)
        st.dataframe(srp.compare_table(reports), hide_index=True, width="stretch",
                     column_config={"Faktor": st.column_config.TextColumn("Faktor", width=250, pinned=True),
                                    "Unggul": st.column_config.TextColumn("Unggul", width=90)})
    if reports:
        st.caption("Keputusan = Skor Kekuatan (teruji), sama di semua halaman. Grade A–E = kualitas alasan dari "
                   "6 langkah (bobot belum teruji) — untuk memahami & memantau risiko, tidak mengubah keputusan.")
        icon = {"Kandidat": "✅", "Bukan prioritas": "⬜", "Hindari": "⚠️"}
        tabs = st.tabs([f"{icon.get(decs[x.code].status, '◻')} {x.code} · {x.grade}" for x in reports])
        for tab, rep in zip(tabs, reports):
            with tab:
                render_stock_report(rep, d=decs[rep.code])
    return reports, shared


def render_watchlist(asset_class: Optional[str] = None) -> None:
    wl = {k: v for k, v in srp.load_watchlist().items() if asset_class is None or v.get("asset", "IDX") == asset_class}
    if not wl:
        st.caption("Belum ada. Analisa aset lalu tekan “Simpan ke watchlist”.")
        return
    if st.button(f"Perbarui skor {len(wl)} aset", icon=":material/refresh:", key=f"wl_upd_{asset_class}"):
        now = dict(st.session_state.get("wl_now", {}))
        for ac in ("IDX", "CRYPTO", "FOREX"):
            ts = [v["ticker"] for v in wl.values() if v.get("asset", "IDX") == ac]
            if ts:
                for r in build_reports(ac, ts)[0]:
                    now[r.code] = (r.total, r.verdict, r.upgrades[:2], r.timing.get("direction"),
                                   report_decision(r).label)
        st.session_state.wl_now = now
    now = st.session_state.get("wl_now", {})
    rows = []
    for code, v in wl.items():
        cur = now.get(code)
        rows.append({"Kode": code, "Pasar": MARKETS.get(v.get("asset", "IDX"), ("",))[0],
                     "Disimpan": v["added"],
                     "Keputusan kini": (cur[4] if cur and len(cur) > 4 else "tekan Perbarui"),
                     "Alasan awal": dc.grade_of(v.get("score_added")),
                     "Alasan kini": dc.grade_of(cur[0]) if cur else "—",
                     "Analisa kini": cur[1] if cur else "—",
                     "Naik kelas bila": " · ".join(cur[2] if cur else v.get("upgrades", [])[:2])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Keputusan kini": st.column_config.TextColumn(
                                    width=230, help=GLOSSARY["Keputusan"]),
                                "Alasan awal": st.column_config.TextColumn(
                                    width=95, help="Grade alasan (6 langkah) saat disimpan · A terbaik · belum teruji"),
                                "Alasan kini": st.column_config.TextColumn(
                                    width=95, help="Grade alasan (6 langkah) sekarang · A terbaik · belum teruji"),
                                "Naik kelas bila": st.column_config.TextColumn(width=420)})
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    drop = c1.selectbox("Hapus dari watchlist", ["—"] + list(wl), key=f"wl_drop_{asset_class}")
    if c2.button("Hapus", key=f"wl_drop_btn_{asset_class}", disabled=drop == "—", width="stretch"):
        srp.remove_from_watchlist(drop)
        st.session_state.get("wl_now", {}).pop(drop, None)
        st.rerun()


def render_sector_map(shared: Dict[str, Any]) -> None:
    live = load_v2_live().get("IDX")
    if live is None or not live.scores:
        st.caption("Skor Kekuatan Saham IDX belum aktif — peta sektor butuh model yang lolos uji.")
        return
    if not shared and not st.toggle("Tampilkan peta sektor", key="idx_sector",
                                    help="Butuh data fundamental & aliran asing ±100 saham (sekali per hari)."):
        return
    fund_df = shared["fund"] if shared else cached_fundamentals(tuple(LARGE_UNIVERSE.get("IDX", [])),
                                                                 st.session_state.nonce)[0]
    flow = shared["flow"] if shared else cached_flow_ytd(date.today().year, st.session_state.nonce)[0]
    st.dataframe(srp.sector_map(live.scores, fund_df, flow), hide_index=True, width="stretch",
                 column_config={"Rata-rata Skor": st.column_config.ProgressColumn(
                     "Rata-rata Skor", min_value=0, max_value=100, format="%.0f",
                     help="Rata-rata Skor Kekuatan (teruji) saham di sektor ini"),
                     "Teratas": st.column_config.TextColumn("Skor tertinggi", width=220)})
    st.caption("“Diunggulkan/Dihindari model” dari Skor Kekuatan (teruji per saham, bukan per sektor). Kolom asing = "
               "net beli/jual asing 20 hari bursa terakhir — informasi, belum terbukti sebagai sinyal.")


MARKET_PURPOSE = {
    "IDX": "memilih saham besar untuk <b>swing ±20 hari bursa</b> (±1 bulan). Pilih kode dengan Skor Kekuatan Q5 "
           "(teruji walk-forward), masuk di harga pembukaan, SL 1,5×ATR. Bukan untuk investasi tahunan "
           "(→ Investasi / fundamental) atau saham kecil (→ Radar).",
    "CRYPTO": "memilih koin besar untuk <b>swing ±20 hari</b> atau <b>hold ±60 hari</b> (keduanya lolos uji; 60 hari "
              "baru uji pertama). Skor Kekuatan Q5 = kandidat terkuat. Bukan untuk main cepat harian (4 jam gagal uji).",
}


def render_fx_news_top(n: int = 3) -> None:
    """Pair yang arah jam pertamanya paling sering benar (hanya yang terbukti: batas bawah CI95 > 50%)."""
    pairs = (load_pair_tests().get("pairs") or {})
    tag_name = {"JOBS": "tenaga kerja", "RATE": "suku bunga", "CPI": "inflasi", "GDP": "PDB", "PMI": "PMI"}
    ok = [(p, r) for p, r in pairs.items() if (r.get("post") or {}).get("verdict") == "TERBUKTI"]
    ok.sort(key=lambda x: x[1]["post"]["hit"], reverse=True)
    items = []
    for p, r in ok[:n]:
        best = list((r.get("post_by_event") or {}).items())[:2]
        items.append({"name": f"{p[:3]}/{p[3:]}", "big": f"{r['post']['hit']:.0f}%", "big_sub": "arah benar jam pertama",
                      "color": "var(--qp-good-text)",
                      "why": ([f"paling jelas saat data {', '.join(tag_name.get(k, k.lower()) for k, _ in best)}"] if best else [])
                      + [f"{r.get('events', 0)} rilis diuji", "masuk sesudah angka keluar, keluar dalam 1 jam"],
                      "act": ("detail", f"{p}=X" if p != "XAUUSD" else "XAUUSD")})
    render_top_cards(f"{n} pair paling bisa diandalkan saat rilis",
                     "Urut dari persentase arah benar di jam pertama sesudah rilis (hanya yang terbukti). Sebelum rilis "
                     "tetap 50/50.", "ok", items, "fxnews")


def page_fx_news() -> None:
    page_header("Main berita", "Saat angka ekonomi rilis → arah mata uang di jam pertama", eyebrow="Forex & emas")
    purpose("masuk cepat <b>sesudah</b> angka rilis keluar (jam pertama). Teruji: arah benar ±62–72% selama 1 jam, "
            "lalu acak; keyakinan naik bila kejutan besar & beberapa data searah. Sebelum rilis = 50/50 — yang "
            "tampil hanya skenario, jangan menebak.", "ok")
    section("Kondisi pasar")
    render_market_strip("FOREX")
    release_banner_fragment()
    _safe(render_fx_news_top, "Pair teratas")
    render_pair_test_table(["USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD"])
    render_confidence_table()
    if PAGES.get("calendar") is not None:
        st.page_link(PAGES["calendar"], label="Kalender lengkap & bank sentral", icon=":material/event:")


def page_fx_swing() -> None:
    page_header("Swing konteks", "COT · bank sentral · DXY & risiko · retail → arah pair beberapa hari–minggu",
                eyebrow="Forex & emas")
    purpose("membaca <b>latar belakang</b> pair (siapa yang condong beli/jual, arah suku bunga) sebelum ambil posisi "
            "beberapa hari. Belum ada gaya forex yang lolos uji (carry & tren gagal) — pakai sebagai konteks, "
            "porsi kecil.", "no")
    section("Kondisi pasar")
    render_market_strip("FOREX")
    top = st.container()
    section("Analisa & bandingkan", "COT · bank sentral · DXY & risiko · retail · risiko → skor (belum teruji)")
    reports, _shared = render_analysis("FOREX", default=FX_DEFAULT)
    with st.expander("Watchlist Forex", icon=":material/bookmarks:"):
        render_watchlist("FOREX")
    if reports:
        decs = {x.code: report_decision(x) for x in reports}
        ranked = sorted(reports, key=lambda x: (decs[x.code].sort_key, x.total), reverse=True)[:3]
        items = [{"name": x.code, "badge": (f"Grade {x.grade}", "qp-badge-neutral"), "big": f"{x.total:.0f}",
                  "big_sub": "skor 6 langkah", "color": score_color(x.total),
                  "why": [_short(getattr(x, "verdict", "") or "", 90)] if getattr(x, "verdict", "") else [],
                  "act": ("detail", x.ticker)} for x in ranked]
        with top:
            render_top_cards("3 pair dengan konteks terkuat", "Urut dari skor 6 langkah (COT, bank sentral, DXY, retail, "
                             "teknikal). Konteks swing forex belum lolos uji — porsi kecil. Konfirmasi volume tidak dipakai: "
                             "forex tidak punya volume terpusat (angka volume Yahoo kosong/tidak mewakili pasar).", "no", items, "fxswing")


def page_gold() -> None:
    page_header("Panel emas CME", "COT hedge fund (CFTC) · basis futures vs spot · level opsi yang Anda tempel",
                eyebrow="Forex & emas")
    purpose("melihat <b>posisi pemain besar di emas</b> (hedge fund di COMEX) dan level opsi penting sebagai garis di "
            "chart XAUUSD. Info pendukung: uji COT→emas (Des 2026) tidak terbukti sebagai sinyal arah.", "no")
    _safe(lambda: render_gold_cme(expanded=True), "Panel emas")
    st.caption("Analisa lengkap XAUUSD (chart dengan garis level opsi): buka Swing konteks atau Detail aset.")


def page_coin() -> None:
    page_header("Bedah koin", "Valuasi vs sekategori · dipakai (fees) atau hanya diperdagangkan · suplai & unlock",
                eyebrow="Crypto · fundamental")
    purpose("riset <b>jangka panjang</b> satu–beberapa koin: produknya dipakai atau tidak, mahal vs sekategori, risiko "
            "unlock/FDV. Penyaring risiko & alasan, bukan sinyal beli — hold > 3 bulan belum terbukti untung.", "no")
    st.session_state.setdefault("coin_codes", "ETH, SOL")
    raw = st.text_input("Kode koin (pisahkan koma)", key="coin_codes", placeholder="mis. ETH, SOL, LINK")
    codes = []
    for c in re.split(r"[,\s]+", raw.upper()):
        c = c.split("/")[0].replace("-USD", "").replace("USDT", "").strip()
        if c and c not in codes:
            codes.append(c)
    if not codes:
        st.markdown('<div class="qp-empty">Ketik kode koin, mis. <b>ETH</b>.</div>', unsafe_allow_html=True)
        return
    for c in codes[:6]:
        _safe(lambda c=c: render_coin_research(SimpleNamespace(code=c), expanded=len(codes) == 1, title=c), f"Bedah {c}")


def page_market(asset_class: str) -> None:
    title, sub = MARKETS[asset_class]
    page_header(title, sub, eyebrow={"IDX": "Saham IDX · swing", "CRYPTO": "Crypto · swing & hold"}.get(asset_class, "Pasar"))
    purpose(MARKET_PURPOSE[asset_class], "ok")
    section("Kondisi pasar")
    render_market_strip(asset_class)
    _safe(lambda: render_class_picks(asset_class, "Pilihan terkuat hari ini"), "Pilihan terkuat")

    if asset_class == "CRYPTO":
        _snapshot_started(date.today().isoformat())
    section("Analisa & bandingkan", "Kerangka 6 langkah untuk 1–6 kode sekaligus")
    reports, shared = render_analysis(asset_class)
    n_wl = sum(1 for w in (srp.load_watchlist() or {}).values() if w.get("asset", "IDX") == asset_class)
    with st.expander(f"Watchlist {title} ({n_wl})", icon=":material/bookmarks:"):
        render_watchlist(asset_class)
    section("Peringkat cepat", "Saring ±25 aset dengan Skor Kekuatan (teruji), lalu kirim ke Analisa & bandingkan")
    rk = f"rank_open_{asset_class}"
    if not st.session_state.get(rk):
        if st.button("Tampilkan peringkat", key=f"{rk}_btn", icon=":material/leaderboard:"):
            st.session_state[rk] = True
            st.rerun()
    else:
        if st.button("Sembunyikan peringkat", key=f"{rk}_hide", type="tertiary"):
            st.session_state[rk] = False
            st.rerun()
        render_quick_ranking(asset_class)
    if asset_class == "IDX":
        with st.expander("Peta sektor · ke mana model teruji & dana asing condong", icon=":material/grid_view:"):
            render_sector_map(shared if shared.get("fund") is not None else {})


def page_learn() -> None:
    """Bagian Belajar: istilah, rumus, keterkaitan, kalkulator & contoh data asli."""
    learn_page.render(fund_loader=lambda ts: cached_fundamentals(tuple(ts), st.session_state.nonce)[0],
                      universe=list(LARGE_UNIVERSE.get("IDX", [])))


def page_watchlist() -> None:
    page_header("Watchlist", "Semua aset yang Anda pantau — skor awal vs sekarang, dan syarat naik kelas",
                eyebrow="Pasar")
    purpose("memantau aset yang sudah Anda simpan: skor saat disimpan vs sekarang, dan syarat apa yang belum "
            "terpenuhi sebelum layak dibeli.", "info")
    render_watchlist(None)


PAGES: Dict[str, Any] = {}          # diisi main(); dipakai st.switch_page / st.page_link
SETTINGS: Dict[str, bool] = {"enforce": True, "redistribute": False}


def _safe(fn: Any, name: str, *args: Any) -> None:
    try:
        fn(*args)
    except Exception as exc:  # safety net UI: satu bagian gagal, halaman lain tetap jalan
        st.error(f"{name} gagal dimuat: {friendly_error(exc)}")
        with st.expander("Detail teknis"):
            st.code(f"{type(exc).__name__}: {exc}")


def page_overview() -> None:
    page_header("Ringkasan pasar", f"Kondisi global & kandidat teratas · {datetime.now(WITA):%d %b %Y, %H:%M} WITA",
                eyebrow="QuantPulse")
    purpose("titik mulai harian: kondisi global, <b>pilihan terkuat</b> (hanya saringan yang teruji) dan arah tiap "
            "pasar. Pilih menu pasar di samping sesuai tujuan Anda.", "ok")
    try:
        with st.spinner("Memuat data makro global…"):
            snapshot = cached_macro_snapshot(st.session_state.nonce)
        render_command_bar(snapshot)
    except Exception as exc:  # get_macro_snapshot tidak seharusnya raise; safety net UI
        st.error(f"Indikator pasar gagal dimuat: {friendly_error(exc)}")
    release_banner_fragment(key_only=True)
    _safe(render_best_picks, "Pilihan terkuat")
    section("Kondisi tiap pasar", "Ringkasan pilar kondisi pasar · klik untuk analisa lengkap")
    cols = st.columns(3, gap="medium")
    macro = macro_now()
    for col, (ac, key) in zip(cols, (("IDX", "m_idx"), ("CRYPTO", "m_crypto"), ("FOREX", "m_fx"))):
        with col:
            if ac == "FOREX":
                fs = []
                for k, name in (("risk_status", "Suasana risiko"), ("dxy", "DXY")):
                    m = macro.get(k)
                    if m is not None:
                        v = m.signal if k == "risk_status" else (f"{m.value:,.2f}" if is_num(m.value) else "—")
                        fs.append(cf.Factor("Kondisi pasar", name, 0, v, ""))
            else:
                fs = cf.market_factors(ac, "", 1, macro, market_context(ac, st.session_state.nonce))
            plus = sum(1 for f in fs if f.status == 1)
            minus = sum(1 for f in fs if f.status == -1)
            mood = ("Mendukung beli" if plus > minus else "Menekan" if minus > plus else "Netral") if ac != "FOREX" \
                else "Lihat per pair"
            color = {"Mendukung beli": "var(--qp-good-text)", "Menekan": "var(--qp-crit-text)"}.get(mood, "var(--qp-text)")
            lines = "".join(f'<div class="qp-kv"><span>{esc(f.name)}</span><b>{f.icon if f.status in (1, -1) else ""} '
                            f'{esc(f.value)}</b></div>' for f in fs[:4])
            st.markdown(f'<div class="qp-hero" style="margin-bottom:8px"><div class="qp-hero-label">{MARKETS[ac][0]}</div>'
                        f'<div style="font-size:1.25rem;font-weight:700;color:{color};margin-top:6px">{mood}</div>'
                        f'{lines}</div>', unsafe_allow_html=True)
            if PAGES.get(key) is not None:
                st.page_link(PAGES[key], label=f"Analisa {MARKETS[ac][0]}", icon=":material/arrow_forward:")


def page_detail() -> None:
    target = st.session_state.inspect
    page_header(target["ticker"] if target else "Detail aset",
                "Skor, rencana transaksi, chart & berita untuk satu aset", eyebrow="Detail aset")
    purpose("memeriksa <b>satu kode</b> apa pun (saham, crypto, forex) secara lengkap: chart, rencana masuk/SL, "
            "berita. Status uji mengikuti pasarnya.", "info")
    render_search("detail")
    render_deep_dive(current_timeframe(), SETTINGS["enforce"], SETTINGS["redistribute"])


def page_fundamental() -> None:
    page_header("Investasi / fundamental", "Cari saham IDX murah & sehat, lalu pakai Skor Kekuatan untuk timing masuk",
                eyebrow="Saham IDX · investasi")
    purpose("menyaring saham untuk <b>investasi bulanan–tahunan</b>: laba, utang, valuasi (PER/PBV) vs sektor, dividen. "
            "Penyaring kualitas, belum teruji sebagai pemilih untung — timing masuk tetap pakai Skor Kekuatan.", "no")
    _safe(render_fundamental_tab, "Fundamental")


def _radar_send(asset_class: str, tickers: List[str]) -> None:
    """Kirim pilihan radar ke Analisa & bandingkan di halaman pasar."""
    key = {"IDX": "an_IDX_list", "CRYPTO": "an_CRYPTO_list"}[asset_class]
    st.session_state[key] = tickers[:6]
    page = PAGES.get({"IDX": "m_idx", "CRYPTO": "m_crypto"}[asset_class])
    if page is not None:
        st.switch_page(page)


def page_radar_idx() -> None:
    page_radar("IDX")


def page_radar_crypto() -> None:
    page_radar("CRYPTO")


def page_radar(which: str = "IDX") -> None:
    """Radar watchlist: saham kecil IDX atau crypto di luar universe utama. Info untuk riset, bukan rekomendasi beli."""
    if which == "IDX":
        page_header("Radar saham kecil", "Saham IDX di luar 104 saham besar · aksi korporasi, momentum, jauh dari puncak",
                    eyebrow="Saham IDX · watchlist")
        purpose("menemukan <b>kandidat watchlist</b> saham kecil (calon multibagger) dari data BEI untuk Anda riset "
                "lagi — berita, laporan, aksi korporasi. Bukan daftar beli; likuiditas tipis, porsi kecil.", "no")
    else:
        page_header("Radar crypto", "Koin di luar daftar utama · TVL & fees, posisi futures, berita, risiko FDV",
                    eyebrow="Crypto · watchlist")
        purpose("menemukan <b>koin kandidat watchlist</b> yang mulai dipakai (fees naik) atau bergerak, untuk Anda "
                "riset lagi di Bedah koin. Bukan daftar beli; koin kecil sangat volatil.", "no")
    st.caption("Sudah diuji (Edge Lab, Des 2026): saham kecil ≥50% dari puncak TIDAK terbukti naik lebih tinggi — "
               "malah sedikit tertinggal (264 saham, 3 tahun); crypto 'fees naik' juga tidak terbukti (55 koin). Tag lain "
               "masih belum teruji. Uji di saham besar: buyback "
               "cenderung tertinggal, saham Q1 (tren turun) paling tertinggal. Aset kecil: porsi kecil, likuiditas tipis.")
    if which == "IDX":
        with st.expander("Atur saringan", icon=":material/tune:"):
            c1, c2, c3 = st.columns(3)
            pv = c1.number_input("Nilai transaksi min. (Rp miliar/hari)", 0.1, 50.0, radar.IDX_DEFAULT["min_value_bn"], 0.5)
            lo = c2.number_input("Market cap min. (Rp triliun)", 0.01, 10.0, radar.IDX_DEFAULT["mcap_min_t"], 0.05)
            hi = c3.number_input("Market cap maks. (Rp triliun)", 0.5, 50.0, radar.IDX_DEFAULT["mcap_max_t"], 0.5)
        if st.button("Jalankan radar saham kecil (±2–4 menit)", key="radar_idx_go", icon=":material/radar:"):
            bar = st.progress(0.0, text="Mengambil ringkasan perdagangan BEI…")
            small = load_small_live()
            v2 = load_v2_live().get("IDX")
            if small is not None:      # model khusus saham kecil (teruji, SMALLQ) — lebih tepat dari model saham besar
                score_fn = lambda t, df: ({**sc, "src": "small"} if (sc := sm.score_custom(small, t, df)) else None)  # noqa: E731
            else:
                score_fn = (lambda t, df: sm.score_custom(v2, t, df)) if v2 is not None else None
            try:
                radar.run_idx({"min_value_bn": pv, "mcap_min_t": lo, "mcap_max_t": hi}, score_fn=score_fn,
                              progress=lambda i, n, t: bar.progress(i / max(n, 1), text=f"Memeriksa {t} ({i}/{n})…"))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Radar gagal: {friendly_error(exc)}")
            bar.empty()
        res = radar.load("radar_idx")
        if res.get("error"):
            st.error(res["error"])
        elif res.get("rows"):
            st.caption("Saringan (" + str(res.get("date")) + "): " + " → ".join(f"{k} {v}" for k, v in res["funnel"].items()))
            ca_name = {"MNA": "akuisisi/merger", "RIGHTS": "rights issue", "PRIVATE": "private placement",
                       "INSIDER": "laporan kepemilikan", "TENDER": "tender offer", "BUYBACK": "buyback", "UMA": "UMA"}
            items = []
            for r in [x for x in res["rows"] if radar.research_points(x) > 0][:5]:
                why = [t for t in r["tags"]][:3]
                if r.get("vol"):
                    why.append(f"{VOL_ICON[r['vol']['kind']]} {r['vol']['text']}")
                if r.get("backdoor"):
                    why.append("Jejak: " + ", ".join(r["backdoor"]))
                if r.get("news_top"):
                    why.append("Berita: " + _short(r["news_top"][0]["title"], 70))
                items.append({"name": r["code"], "badge": (str(r["name"])[:26], "qp-badge-neutral"),
                              "big": f"{radar.research_points(r)}", "big_sub": "poin riset", "why": why,
                              "act": ("send", "IDX", f"{r['code']}.JK")})
            render_top_cards("5 teratas untuk diriset dulu",
                             "Poin riset = tag positif yang belum gagal uji (⚡ aksi korporasi, 🚪 backdoor, 📰 ramai diberitakan, "
                             "📈 Skor Kekuatan Q5 saham kecil — satu-satunya tag yang TERUJI) − tag ⚠️. Sudah diuji & tidak terbukti → 0 poin: 📉 ≥50% dari puncak, 🌏 asing akumulasi, "
                             "📊/• volume naik. Cara mempercepat riset Anda, <b>bukan daftar beli</b>.",
                             "no", items, "radar_idx")
            for r in [x for x in res["rows"] if radar.research_points(x) > 0][:5]:
                facts = [f"Market cap Rp{r['mcap_t']:.2f} T · transaksi Rp{r['value20_bn']:.1f} M/hari".replace(".", ",")]
                if r.get("dd") is not None:
                    facts.append(f"Jarak dari puncak 3 tahun {r['dd']:+.0f}%")
                if r.get("q"):
                    facts.append(f"Skor Kekuatan Q{r['q']} · {r['pct']:.0f}")
                if r.get("vol"):
                    facts.append(r["vol"]["text"])
                if r.get("news_n") is not None:
                    facts.append(f"{r['news_n']} berita dalam 30 hari")
                if r.get("foreign"):
                    facts.append(idx_flow.foreign_text(r["foreign"]))
                render_evidence(f"{r['code']} · {str(r['name'])[:30]}", r["tags"], facts, r.get("ann") or [],
                                _news_objs(r.get("news_top")) if "news_top" in r else None, idx_links(r["code"]),
                                table=foreign_table(r.get("foreign")))
            if res["rows"] and "backdoor" not in res["rows"][0]:
                st.caption("Hasil ini dari versi radar lama — jalankan ulang agar kolom backdoor & berita terisi.")
            df = pd.DataFrame([{
                "Kode": r["code"], "Nama": str(r["name"])[:28], "Tag": " ".join(r["tags"]) or "—",
                "Market cap (Rp T)": round(r["mcap_t"], 2), "Transaksi 20h (Rp M/hari)": round(r["value20_bn"], 1),
                "Dari puncak 3 thn": f"{r['dd']:+.0f}%" if r.get("dd") is not None else "—",
                "Skor Kekuatan": f"Q{r['q']} · {r['pct']:.0f}" if r.get("q") else "—",
                "Aksi korporasi 90h": ", ".join(ca_name.get(x, x) for x in r["ca"]) or "—",
                "Jejak backdoor 180h": (f"{len(r['backdoor'])}/5 · " + ", ".join(r["backdoor"])) if r.get("backdoor") else "—",
                "Volume 5h": (r["vol"]["text"].split(" · ")[0] if r.get("vol") else "—"),
                "Asing 7h": (f"{r['foreign']['pos']}/7 beli · {r['foreign']['share'] * 100:+.0f}%" if r.get("foreign") else "—"),
                "Berita 30h": r.get("news_n") if r.get("news_n") is not None else "—",
                "Berita terbaru": _short(r["news_top"][0]["title"], 80) if r.get("news_top") else "—"}
                for r in res["rows"]])
            ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                              key="radar_idx_tbl")
            sel = [f"{df.iloc[i]['Kode']}.JK" for i in getattr(getattr(ev, "selection", None), "rows", [])]
            if st.button(f"Analisa yang dipilih ({len(sel)})", disabled=not sel, key="radar_idx_send",
                         icon=":material/fact_check:"):
                _radar_send("IDX", sel)
            st.caption("Pilih baris (maks. 6) lalu tekan Analisa → laporan lengkap: keputusan, laporan BEI, dilusi, dividen, "
                       "berita. Skor Kekuatan memakai model khusus saham kecil bila sudah dilatih (edge_lab SMALLQ, teruji); "
                       "bila belum, dibandingkan dengan 104 saham besar (belum teruji untuk saham kecil).")
        else:
            st.markdown('<div class="qp-empty">Tekan <b>Jalankan radar</b>.</div>', unsafe_allow_html=True)
    if which == "CRYPTO":
        with st.expander("Atur saringan", icon=":material/tune:"):
            c1, c2 = st.columns(2)
            mm = c1.number_input("Market cap min. (US$ juta)", 5.0, 5000.0, radar.CRYPTO_DEFAULT["min_mcap_m"], 10.0)
            tv = c2.number_input("Volume harian min. (% market cap)", 0.1, 50.0, radar.CRYPTO_DEFAULT["min_turnover_pct"], 0.5)
        if st.button("Jalankan radar crypto (±1–2 menit)", key="radar_cr_go", icon=":material/radar:"):
            bar = st.progress(0.0, text="Mengambil CoinGecko, DefiLlama & funding…")
            try:
                radar.run_crypto({"min_mcap_m": mm, "min_turnover_pct": tv},
                                 progress=lambda i, n, t: bar.progress(i / max(n, 1), text=f"Berita & open interest {t} ({i}/{n})…"))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Radar gagal: {friendly_error(exc)}")
            bar.empty()
        res = radar.load("radar_crypto")
        if res.get("error"):
            st.error(res["error"])
        elif res.get("rows"):
            st.caption("Saringan: " + " → ".join(f"{k} {v}" for k, v in res["funnel"].items()))
            items = []
            for r in [x for x in res["rows"] if radar.research_points(x) > 0][:5]:
                why = list(r["tags"])[:3]
                if r.get("vol"):
                    why.append(f"{VOL_ICON[r['vol']['kind']]} {r['vol']['text']}")
                if r.get("fees_30d") and r.get("fees_trend") is not None:
                    why.append(f"fees 30h {_usd(r['fees_30d'])} ({r['fees_trend']:+.0f}%)")
                if r.get("news_top"):
                    why.append("Berita: " + _short(r["news_top"][0]["title"], 70))
                items.append({"name": r["symbol"], "badge": (str(r["name"])[:26], "qp-badge-neutral"),
                              "big": f"{radar.research_points(r)}", "big_sub": "poin riset", "why": why,
                              "act": ("send", "CRYPTO", f"{r['symbol']}/USDT")})
            render_top_cards("5 teratas untuk diriset dulu",
                             "Poin riset = tag positif yang belum gagal uji (📰 ramai diberitakan) − tag ⚠️ (FDV tinggi = unlock masih banyak, long berjejal). 💰 fees naik sudah diuji: "
                             "tidak terbukti → 0 poin, begitu juga 🏦 TVL naik, 🔥 momentum 30h, 📉 jauh dari ATH, 📊 volume naik & 🧨 short berjejal. Lanjutkan di Bedah koin. <b>Bukan daftar beli</b>.", "no", items, "radar_cr")
            df = pd.DataFrame([{
                "Koin": r["symbol"], "Nama": str(r["name"])[:24], "Tag": " ".join(r["tags"]) or "—",
                "Peringkat": r.get("rank"), "Market cap (US$ jt)": round(r["mcap_m"], 0),
                "30 hari": f"{r['chg_30d']:+.0f}%" if r.get("chg_30d") is not None else "—",
                "Dari ATH": f"{r['ath_dd']:+.0f}%" if r.get("ath_dd") is not None else "—",
                "Fees 30h (tren)": (f"{_usd(r['fees_30d'])} ({r['fees_trend']:+.0f}%)" if r.get("fees_30d") and
                                    r.get("fees_trend") is not None else "—"),
                "FDV ÷ MC": f"{r['fdv_mc']:.1f}×".replace(".", ",") if r.get("fdv_mc") else "—",
                "TVL (7h)": (f"{_usd(r['tvl'])} ({r['tvl_chg7']:+.0f}%)" if r.get("tvl") and r.get("tvl_chg7") is not None
                             else (_usd(r["tvl"]) if r.get("tvl") else "—")),
                "Funding / OI 7h": (f"{r['funding'] * 100:+.3f}%".replace(".", ",") if r.get("funding") is not None else "—")
                                   + (f" · OI {r['oi_chg7']:+.0f}%" if r.get("oi_chg7") is not None else ""),
                "Volume 5h": (r["vol"]["text"].split(" · ")[0] if r.get("vol") else "—"),
                "Berita 30h": r.get("news_n") if r.get("news_n") is not None else "—",
                "Berita terbaru": _short(r["news_top"][0]["title"], 70) if r.get("news_top") else "—",
                "Di daftar aplikasi": "✓" if r.get("in_app") else ""} for r in res["rows"]])
            ev = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="multi-row",
                              key="radar_cr_tbl")
            sel = [f"{df.iloc[i]['Koin']}/USDT" for i in getattr(getattr(ev, "selection", None), "rows", [])]
            if st.button(f"Analisa yang dipilih ({len(sel)})", disabled=not sel, key="radar_cr_send",
                         icon=":material/fact_check:"):
                _radar_send("CRYPTO", sel)
            st.caption("Koin di luar daftar aplikasi tetap bisa dianalisa bila diperdagangkan di bursa yang bisa diakses "
                       "(Gate.io). Fees & TVL dari DefiLlama; funding & open interest dari futures Gate.io "
                       "(kosong = tidak ada futures); berita & OI hanya untuk 40 kandidat teratas. Funding ≤ −0,03% per 8 jam "
                       "+ OI naik ≥ 20% = short berjejal (uji 2 periode: tidak konsisten, 0 poin); ≥ +0,05% + OI naik = long berjejal.")
            for r in [x for x in res["rows"] if radar.research_points(x) > 0][:5]:
                facts = [f"Market cap {_usd(r['mcap_m'] * 1e6)} · peringkat #{r.get('rank')}"]
                if r.get("fees_30d"):
                    facts.append(f"Fees 30 hari {_usd(r['fees_30d'])}" + (f" ({r['fees_trend']:+.0f}% vs 30 hari sebelumnya)"
                                                                         if r.get("fees_trend") is not None else ""))
                if r.get("tvl"):
                    facts.append(f"TVL {_usd(r['tvl'])}" + (f" ({r['tvl_chg7']:+.0f}% 7 hari)" if r.get("tvl_chg7") is not None else ""))
                if r.get("funding") is not None:
                    facts.append(f"Funding {r['funding'] * 100:+.3f}% per 8 jam".replace(".", ",")
                                 + (f" · open interest {r['oi_chg7']:+.0f}% 7 hari" if r.get("oi_chg7") is not None else ""))
                if r.get("vol"):
                    facts.append(r["vol"]["text"])
                if r.get("fdv_mc"):
                    facts.append(f"FDV ÷ MC {r['fdv_mc']:.1f}×".replace(".", ","))
                render_evidence(f"{r['symbol']} · {str(r['name'])[:30]}", r["tags"], facts, [],
                                _news_objs(r.get("news_top")) if "news_top" in r else None,
                                crypto_links(r["symbol"], r.get("id"), r.get("llama_slug")))
            if res["rows"] and "funding" not in res["rows"][0]:
                st.caption("Hasil ini dari versi radar lama — jalankan ulang agar kolom katalis crypto terisi.")
        else:
            st.markdown('<div class="qp-empty">Tekan <b>Jalankan radar</b>.</div>', unsafe_allow_html=True)


def page_ipo() -> None:
    page_header("IPO", "Data e-IPO (BEI) · checklist otomatis · statistik riwayat IPO — informasi, belum teruji sebagai sinyal",
                eyebrow="Saham IDX · IPO")
    purpose("menilai <b>saham yang baru/akan IPO</b>: checklist prospektus & riwayat kinerja IPO serupa. "
            "Informasi, belum teruji sebagai sinyal.", "no")
    _safe(render_ipo_tab, "IPO")


def page_news() -> None:
    page_header("Berita", "Tema & saham yang paling ramai diberitakan, plus berita pasar terbaru",
                eyebrow="Alat")
    purpose("mengetahui tema & saham yang sedang ramai diberitakan. Ramai belum tentu naik — untuk konteks.", "info")
    _safe(render_news_trends, "Tren berita")
    _safe(render_market_news, "Berita pasar")


def page_calendar() -> None:
    page_header("Kalender & bank sentral", "Data ekonomi penting → arah mata uang & pair · suku bunga bank sentral",
                eyebrow="Alat")
    purpose("melihat <b>jadwal rilis</b> data ekonomi & suku bunga bank sentral, agar tahu kapan Main berita aktif "
            "dan kapan menghindari posisi baru.", "info")
    _safe(render_news_radar, "Kalender ekonomi")


def render_confluence_lab_result() -> None:
    """Hasil terakhir `python confluence_lab.py IDX|CRYPTO` (.qp_cache/confluence_lab.json)."""
    f = Path(__file__).resolve().parent / ".qp_cache" / "confluence_lab.json"
    section("Konfluensi Lab", "Apakah konfluensi 4 pilar layak jadi sinyal? Jalankan: python confluence_lab.py IDX")
    try:
        store = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        st.caption("Belum ada hasil. Jalankan `python confluence_lab.py IDX` (dan `CRYPTO`) di folder QuantPulse.")
        return
    rows = []
    for ac, r in store.items():
        if r.get("error"):
            continue
        a, b, rr, c = r["A_standalone"], r["B_incremental"], r["R_rule_low_conf"], r["C_market"]
        rows += [
            {"Pasar": ac, "Uji": "A · Mandiri (peringkat)", "Hasil": a.get("verdict"),
             "Angka": f"IC {a.get('mean_ic')} · CI {a.get('ci')} · {a.get('folds_pos')}/5 · Q5−Q1 {a.get('q5_q1')}"},
            {"Pasar": ac, "Uji": "B · Nilai tambah di ✅ Kandidat", "Hasil": b.get("verdict"),
             "Angka": f"tinggi−rendah {b.get('mean')}% · CI {b.get('ci')} · {b.get('folds_pos')}/5"},
            {"Pasar": ac, "Uji": f"R · Lewati kandidat konfluensi < {40}", "Hasil": rr.get("verdict"),
             "Angka": f"{rr.get('mean')}% · CI {rr.get('ci')} · placebo p95 {rr.get('placebo_p95')}"},
            {"Pasar": ac, "Uji": "C · Pilar kondisi pasar (timing)", "Hasil": c.get("verdict"),
             "Angka": f"positif {c.get('pos_mean')}% vs negatif {c.get('neg_mean')}% · CI {c.get('ci')}"},
        ]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Aturan lolos ditetapkan sebelum tes (lihat docstring confluence_lab.py). Bila ada yang BERGUNA/LOLOS, "
                   "diterapkan setelah dikonfirmasi ulang pada pemeliharaan Januari 2027.")


def render_onchain_lab_result() -> None:
    section("Aliran dana crypto Lab", "Coinbase premium & suplai stablecoin vs return BTC/ETH 20 hari · "
            "jalankan: python crypto_onchain.py TEST")
    res = co.load_lab()
    if not res.get("tests"):
        st.caption("Belum ada hasil. Jalankan `python crypto_onchain.py TEST` di folder QuantPulse.")
        return
    rows = [{"Uji": k.replace("premium_z", "Coinbase premium (z)").replace("stable30", "Stablecoin 30 hari"),
             "Hasil": v.get("verdict"), "IC": v.get("ic"), "CI 95%": str(v.get("ci")),
             "Placebo p95": v.get("placebo_p95"), "Per periode": str(v.get("eras")),
             "Tinggi−rendah %": v.get("spread_hi_lo"), "n": v.get("n")} for k, v in res["tests"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    files = sorted((co.STORE_DIR).glob("*.csv")) if co.STORE_DIR.exists() else []
    st.caption(f"Dijalankan {res.get('created', '')[:16]}. Akun top/OI/taker tersimpan harian untuk {len(files)} koin "
               "— diuji pada pemeliharaan Januari 2027.")


def page_research() -> None:
    page_header("Riset", "Latih ulang & uji model — bukan untuk pemakaian harian", eyebrow="Mode riset")
    _safe(render_confluence_lab_result, "Konfluensi Lab")
    _safe(render_onchain_lab_result, "Aliran dana crypto Lab")
    _safe(render_backtest_tab, "Riset", SETTINGS["enforce"], SETTINGS["redistribute"])


def main() -> None:
    inject_css()
    init_state()
    PAGES.update({
        "overview": st.Page(page_overview, title="Ringkasan", icon=":material/space_dashboard:",
                            url_path="ringkasan", default=True),
        "detail": st.Page(page_detail, title="Detail aset", icon=":material/candlestick_chart:", url_path="detail"),
        "fundamental": st.Page(page_fundamental, title="Investasi / fundamental", icon=":material/account_balance:",
                               url_path="fundamental"),
        "ipo": st.Page(page_ipo, title="IPO", icon=":material/rocket_launch:", url_path="ipo"),
        "radar_idx": st.Page(page_radar_idx, title="Radar saham kecil", icon=":material/radar:", url_path="radar-saham"),
        "radar_crypto": st.Page(page_radar_crypto, title="Radar crypto", icon=":material/radar:", url_path="radar-crypto"),
        "coin": st.Page(page_coin, title="Bedah koin", icon=":material/biotech:", url_path="bedah-koin"),
        "fx_news": st.Page(page_fx_news, title="Main berita", icon=":material/bolt:", url_path="forex"),
        "fx_swing": st.Page(page_fx_swing, title="Swing konteks", icon=":material/waves:", url_path="forex-swing"),
        "gold": st.Page(page_gold, title="Panel emas CME", icon=":material/workspace_premium:", url_path="emas"),
        "news": st.Page(page_news, title="Berita", icon=":material/newspaper:", url_path="berita"),
        "calendar": st.Page(page_calendar, title="Kalender & bank sentral", icon=":material/event:",
                            url_path="kalender"),
        "research": st.Page(page_research, title="Lab model", icon=":material/science:", url_path="lab"),
    })
    PAGES.update({
        "m_idx": st.Page(page_idx_market, title="Swing teruji", icon=":material/bolt:", url_path="saham"),
        "m_crypto": st.Page(page_crypto_market, title="Swing & hold 60 hari", icon=":material/bolt:", url_path="crypto"),
        "calc": st.Page(page_calculator, title="Kalkulator lot", icon=":material/calculate:", url_path="kalkulator"),
        "learn": st.Page(page_learn, title="Belajar", icon=":material/school:", url_path="belajar"),
        "watchlist": st.Page(page_watchlist, title="Watchlist", icon=":material/bookmarks:", url_path="watchlist"),
    })
    # alias tautan lama
    PAGES["screener"] = PAGES["compare"] = PAGES["m_idx"]
    PAGES["m_fx"] = PAGES["fx_news"]
    PAGES["radar"] = PAGES["radar_idx"]
    nav = {
        "": [PAGES["overview"], PAGES["watchlist"], PAGES["detail"]],
        "Saham IDX": [PAGES["m_idx"], PAGES["fundamental"], PAGES["radar_idx"], PAGES["ipo"]],
        "Crypto": [PAGES["m_crypto"], PAGES["coin"], PAGES["radar_crypto"]],
        "Forex & emas": [PAGES["fx_news"], PAGES["fx_swing"], PAGES["gold"]],
        "Alat": [PAGES["calc"], PAGES["calendar"], PAGES["news"], PAGES["learn"]],
    }
    if st.session_state.get("research_mode"):
        nav["Lab"] = [PAGES["research"]]
    page = st.navigation(nav, position="sidebar", expanded=True)
    st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "mark.svg"))
    SETTINGS["enforce"], SETTINGS["redistribute"] = render_sidebar()
    page.run()
    st.markdown(
        f'<div class="qp-footer">{APP_NAME} · Data: Yahoo Finance, Binance/Bybit/OKX (ccxt), CoinGecko, '
        'alternative.me, CFTC, Myfxbook, IDX, ForexFactory, Investing.com, bank sentral · Bukan nasihat keuangan.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()