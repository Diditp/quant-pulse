"""
radar.py — Radar watchlist: saham kecil IDX & crypto di luar universe utama (INFO, BELUM teruji)
================================================================================================

Tujuan: daftar pantau cepat hasil saringan data publik untuk Anda riset & saring lagi — BUKAN rekomendasi beli.

Saham kecil IDX
  1. Semua saham dari ringkasan perdagangan BEI (satu permintaan): harga, nilai transaksi, jumlah saham → market cap.
  2. Buang yang tidak layak pantau: nilai transaksi rata-rata 20 hari < Rp1 miliar, harga ≤ Rp50, market cap di luar
     rentang (default Rp100 miliar – Rp5 triliun), saham universe besar (sudah dinilai Skor Kekuatan).
  3. Kandidat teratas (menurut likuiditas) diperkaya: jarak dari harga tertinggi 3 tahun (Yahoo), Skor Kekuatan
     on-demand (dibanding 104 saham besar), aksi korporasi 90 hari dari pengumuman BEI.
  4. Tag: ⚡ aksi korporasi · 🚪 jejak backdoor (≥2 dari 5, pengumuman BEI 180 hari) · 📰 ramai diberitakan
     (≥5 berita 30 hari, Google News) · 📈 momentum (Q4/Q5) · 📉 jauh dari puncak (≥50%) · ⚠️ Q1 / UMA / buyback.
  5. Poin riset = jumlah tag positif − jumlah ⚠️ → 5 teratas tampil sebagai "diriset dulu" (BELUM teruji).

Crypto
  1. CoinGecko 500 teratas: market cap, volume, perubahan 30 hari/1 tahun, jarak dari ATH.
  2. Buang stablecoin, token wrapped/staked/bridged, market cap < US$50 juta, volume ÷ market cap < 1%.
  3. Diperkaya: kategori (daftar aplikasi), fees/revenue DefiLlama + tren 30 hari, FDV ÷ MC.
  4. Tag: 💰 fees naik · 🔥 momentum 30 hari · 📉 jauh dari ATH · ⚠️ FDV tinggi (unlock).
  5. Katalis khas crypto: 🏦 TVL naik (DefiLlama, 7 hari) · 🧨 short berjejal (funding negatif + open interest
     naik, futures Gate.io — Binance/Bybit diblokir ISP di Indonesia) · 📰 ramai diberitakan (Google News 30 hari) ·
     ⚠️ long berjejal (funding tinggi + OI naik → rawan long squeeze). Jadwal unlock token tidak dipakai: DefiLlama
     emissions berbayar (HTTP 402) — risiko unlock diwakili ⚠️ FDV ≥ 2× MC.

Hasil disimpan di .qp_cache/research/radar_idx.json & radar_crypto.json. Uji historis (apakah tag ini benar-benar
mendahului kenaikan) dijadwalkan di Edge Lab berikutnya.
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import backtest_engine as bt
import decision as dc

logger = logging.getLogger("quantpulse.radar")
CACHE = bt.CACHE_DIR / "research"
ProgressFn = Optional[Callable[[int, int, str], None]]

IDX_DEFAULT = {"min_value_bn": 1.0, "min_price": 50.0, "mcap_min_t": 0.1, "mcap_max_t": 5.0, "enrich": 40}
CRYPTO_DEFAULT = {"min_mcap_m": 50.0, "min_turnover_pct": 1.0, "enrich": 40}
STABLE = {"USDT", "USDC", "DAI", "FDUSD", "TUSD", "USDE", "USDS", "PYUSD", "USDD", "BUSD", "FRAX", "USD1", "RLUSD",
          "GUSD", "LUSD", "SUSD", "EURC", "EURS", "XAUT", "PAXG", "USDX", "USDB", "USR", "USD0"}
WRAPPED = re.compile(r"\b(wrapped|staked|bridged|restaked|liquid staked|binance-peg|wormhole)\b|^w(btc|eth|bnb|sol)$|"
                     r"^(st|ws|we|cb|r|m|b|j|lb)?eth$|^steth|^weeth|^reth|^cbbtc|^lbtc|^solvbtc", re.IGNORECASE)


def _save(name: str, data: Dict[str, Any]) -> None:
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        (CACHE / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        logger.warning("radar gagal disimpan: %s", exc)


def load(name: str) -> Dict[str, Any]:
    try:
        return json.loads((CACHE / f"{name}.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _num(v: Any) -> float:
    try:
        return float(str(v).replace(",", "")) if v not in (None, "") else float("nan")
    except ValueError:
        return float("nan")


# =============================================================================
# SAHAM KECIL IDX
# =============================================================================

def idx_snapshot(day: Optional[date] = None) -> pd.DataFrame:
    """Semua saham dari ringkasan perdagangan BEI hari bursa terakhir (mundur maks. 7 hari bila libur)."""
    import catalyst_engine as ce
    import idx_flow
    d = day or idx_flow._last_final_day()
    for _ in range(8):
        raw = ce._get_json(idx_flow.URL.format(d=d.strftime("%Y%m%d")))
        rows = raw.get("data") if isinstance(raw, dict) else raw
        out = []
        for r in rows or []:
            low = {str(k).lower(): v for k, v in r.items()} if isinstance(r, dict) else {}
            code = str(low.get("stockcode") or "").strip().upper()
            if not code:
                continue
            close, shares = _num(low.get("close")), _num(low.get("listedshares"))
            out.append({"code": code, "name": low.get("stockname") or "", "close": close,
                        "value": _num(low.get("value")), "shares": shares,
                        "mcap": close * shares if np.isfinite(close) and np.isfinite(shares) else float("nan"),
                        "remarks": str(low.get("remarks") or "")})
        if out:
            df = pd.DataFrame(out)
            df.attrs["date"] = d.isoformat()
            return df
        d -= timedelta(days=1)
    return pd.DataFrame()


def _flow_hist() -> pd.DataFrame:
    """Histori foreign flow BEI 35 hari (cache disk) — nilai transaksi 20 hari & tag asing akumulasi."""
    import idx_flow
    try:
        hist, _ = idx_flow.load_flow_history(date.today() - timedelta(days=35))
        return hist if hist is not None else pd.DataFrame()
    except Exception as exc:  # noqa: BLE001
        logger.info("foreign flow gagal: %s", exc)
        return pd.DataFrame()


def _avg_value_20d(codes: List[str], hist: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    """Rata-rata nilai transaksi 20 hari dari cache foreign flow BEI (sudah dipakai Skor Kekuatan)."""
    try:
        hist = _flow_hist() if hist is None else hist
        if hist is None or hist.empty:
            return {}
        g = hist[hist["code"].isin(codes)].groupby("code")["value"]
        return g.apply(lambda s: float(s.tail(20).mean())).to_dict()
    except Exception as exc:  # noqa: BLE001
        logger.info("nilai 20 hari gagal: %s", exc)
        return {}


# Jejak backdoor listing di judul pengumuman BEI (180 hari). Urutan umum: pengendali baru → tender offer wajib →
# tambah modal ke pihak baru → RUPSLB ubah bisnis/nama/pengurus → inbreng aset pemilik baru.
BACKDOOR_DAYS = 180
BACKDOOR_MARKS = (
    ("pengendali", "pengendali baru / pengambilalihan",
     r"pengendali(an)? baru|perubahan (pemegang saham )?pengendali|perubahan pengendalian|pengambilalihan|akuisisi saham"),
    ("tender", "tender offer", r"penawaran tender|tender offer"),
    ("modal", "tambah modal (PMTHMETD / rights issue)",
     r"tanpa (memberikan )?hak memesan|pmthmetd|private placement|\bhmetd\b|penawaran umum terbatas|rights? issue"),
    ("bisnis", "ubah kegiatan usaha / nama / pengurus",
     r"kegiatan usaha|perubahan nama|perubahan susunan (anggota )?(direksi|dewan komisaris|pengurus)"),
    ("inbreng", "inbreng / setoran aset",
     r"inbreng|dalam bentuk lain selain uang|setoran (modal )?dalam bentuk (aset|saham)"),
)
_BD = [(k, lbl, re.compile(rx, re.IGNORECASE)) for k, lbl, rx in BACKDOOR_MARKS]
NEWS_DAYS, NEWS_BUSY = 30, 5


NEWS_KEEP = 8
ANN_KEEP = 10


def news_dicts(news: List[Any]) -> List[Dict[str, Any]]:
    """Simpan berita (judul, link, sumber, waktu, tanda penting) agar bisa ditampilkan lengkap tanpa ambil ulang."""
    return [{"title": n.title, "url": n.url, "source": n.source, "published": getattr(n, "published", None),
             "important": bool(getattr(n, "important", False)), "reasons": list(getattr(n, "reasons", []) or [])}
            for n in news[:NEWS_KEEP]]


def relevant_announcements(ann: List[Dict[str, Any]], classify: Callable[[str], Optional[str]]) -> List[Dict[str, Any]]:
    """Pengumuman BEI yang menjadi alasan tag (jejak backdoor / aksi korporasi), terbaru dulu, dengan link."""
    keep_types = {"MNA": "akuisisi/merger", "RIGHTS": "rights issue", "PRIVATE": "private placement",
                  "INSIDER": "kepemilikan", "TENDER": "tender offer", "BUYBACK": "buyback", "UMA": "UMA/suspensi"}
    out = []
    for a in ann:
        title = str(a.get("title") or "")
        marks = backdoor_marks([title])
        k = classify(title)
        if not marks and k not in keep_types:
            continue
        out.append({"date": str(a.get("date", ""))[:10], "title": title[:220], "url": a.get("url"),
                    "label": ", ".join(marks) if marks else keep_types[k]})
    out.sort(key=lambda x: x["date"], reverse=True)
    return out[:ANN_KEEP]


def backdoor_marks(titles: List[str]) -> List[str]:
    """Label jejak backdoor yang muncul di judul-judul pengumuman (urutan BACKDOOR_MARKS)."""
    return [lbl for _k, lbl, rx in _BD if any(rx.search(str(t or "")) for t in titles)]


# Uji Edge Lab 2026-12-07 (SMALLCAP): saham kecil ≥50% dari puncak justru sedikit tertinggal (AR −0,5%/20 hari,
# di atas median 46%, CI memuat 0) → tag tetap tampil sebagai info, tapi TIDAK menambah poin riset.
DD_TAG = "📉 ≥50% dari puncak (uji: tidak terbukti)"
# Uji Edge Lab 2026-12-07 (SMALLQ): Skor Kekuatan dilatih di 204 saham kecil likuid → LOLOS & LAYAK (IC 0,048,
# CI 0,004..0,091, 5/5 periode, Q5 +2,6%/20 hari, net 0,8% +1,8%, di atas median 53,5% vs Q1 46,9%) — uji pertama.
SMALLQ_TAG = "📈 Skor Kekuatan Q5 saham kecil (teruji)"
# TVL & momentum 30 hari & ≥80% di bawah puncak (TVL / CRYPTOMOM, 2026-12-07): tidak terbukti → 0 poin.
TVL_TAG = "🏦 TVL naik (uji: tidak terbukti)"
MOM_TAG = "🔥 momentum 30h (uji: tidak terbukti)"
ATH_TAG = "📉 ≥80% dari ATH (uji: tidak terbukti)"
# Uji Edge Lab 2026-12-07 (CRYPTOFEES): koin dengan fees 30 hari naik ≥ 20% tidak mengalahkan koin lain
# (AR −0,2%/20 hari, di atas median 48,7%, 55 koin, 56 tanggal) → tampil sebagai info, 0 poin.
FEES_TAG = "💰 fees naik (uji: tidak terbukti)"
# Uji Edge Lab 2026-12-07 (SQUEEZE, 71 koin, 2024–2026): funding ≤ −0,03% + OI 7 hari ≥ +20% TIDAK diikuti squeeze —
# justru tertinggal (5 hari AR −1,8%, di atas median 27%; 20 hari AR −5,0%, CI −8,8..−0,9). Konfirmasi arah tertinggal
# di data belum dipakai (SQUEEZE-OOS 2021-12…2023-12, pra-registrasi): TIDAK TERBUKTI — 20 hari malah +3,8% (CI −1,8..10,6).
# Arah tidak konsisten → tag netral permanen (0 poin), bukan ⚠️.
SQUEEZE_TAG = "🧨 short berjejal (uji: tidak terbukti)"
NO_POINT = ("(uji: tidak terbukti)",)


def vol_tags(vc: Optional[Dict[str, Any]]) -> List[str]:
    """Tag volume. Uji VOLCONF (Des 2026): naik + volume ramai / sepi TIDAK terbukti membedakan hasil → 0 poin.
    Turun + volume ramai belum diuji tersendiri → tetap ⚠️ (−1)."""
    if not vc:
        return []
    return {"up_busy": ["📊 naik + volume ramai (uji: tidak terbukti)"],
            "up_thin": ["• naik + volume sepi (uji: tidak terbukti)"],
            "down_busy": ["⚠️ turun + volume ramai (distribusi)"]}.get(vc["state"], [])


def foreign_tags(fa: Optional[Dict[str, Any]]) -> List[str]:
    """🌏 asing akumulasi — uji FOREIGN (Des 2026) TIDAK terbukti (AR +0,25%/20 hari, di atas median 50,3%) → 0 poin.
    ⚠️ asing distribusi belum diuji tersendiri → tetap −1."""
    if not fa or not fa.get("state"):
        return []
    if fa["state"] == "akumulasi":
        return [f"🌏 asing akumulasi {fa['pos']}/7 hari (uji: tidak terbukti)"]
    return [f"⚠️ asing distribusi {fa['neg']}/7 hari"]


def research_points(item: Dict[str, Any]) -> int:
    """Poin riset (BELUM teruji): jumlah tag positif − jumlah tag peringatan. Tag yang gagal uji = 0 poin."""
    tags = [t for t in (item.get("tags") or []) if not any(x in t for x in NO_POINT)]
    return sum(1 for t in tags if not t.startswith("⚠️")) - sum(1 for t in tags if t.startswith("⚠️"))


def run_idx(params: Optional[Dict[str, float]] = None, progress: ProgressFn = None,
            loader: Optional[Callable] = None, score_fn: Optional[Callable] = None,
            catalyst_fn: Optional[Callable] = None, ann_fn: Optional[Callable] = None,
            news_fn: Optional[Callable] = None, flow_fn: Optional[Callable] = None) -> Dict[str, Any]:
    import catalyst_engine as ce
    import market_news
    ann_fn = ann_fn or (lambda code, since: ce.load_announcements(code, since)[0])
    news_fn = news_fn or (lambda t: market_news.get_ticker_news(t, days=NEWS_DAYS, limit=30).items)
    p = {**IDX_DEFAULT, **(params or {})}
    loader = loader or bt.load_history
    snap = idx_snapshot()
    if snap.empty:
        res = {"error": "Ringkasan perdagangan BEI tidak bisa diambil"}
        _save("radar_idx", res)
        return res
    big = {t.replace(".JK", "") for t in bt.LARGE_UNIVERSE["IDX"]}
    funnel = {"semua": int(len(snap))}
    import idx_flow
    flow = (flow_fn or _flow_hist)()
    avg = _avg_value_20d(snap["code"].tolist(), flow)
    snap["value20"] = snap["code"].map(avg).fillna(snap["value"])
    s = snap[~snap["code"].isin(big)]
    funnel["di luar 104 saham besar"] = int(len(s))
    s = s[(s["value20"] >= p["min_value_bn"] * 1e9) & (s["close"] > p["min_price"])]
    funnel[f"likuid (≥ Rp{p['min_value_bn']:g} M/hari) & harga > Rp{p['min_price']:.0f}"] = int(len(s))
    s = s[(s["mcap"] >= p["mcap_min_t"] * 1e12) & (s["mcap"] <= p["mcap_max_t"] * 1e12)]
    funnel[f"market cap Rp{p['mcap_min_t']:g}–{p['mcap_max_t']:g} T"] = int(len(s))
    s = s.sort_values("value20", ascending=False).head(int(p["enrich"]))
    rows = []
    for i, r in enumerate(s.itertuples(), start=1):
        t = f"{r.code}.JK"
        if progress:
            progress(i, len(s), r.code)
        item = {"code": r.code, "name": r.name, "close": r.close, "mcap_t": r.mcap / 1e12, "value20_bn": r.value20 / 1e9,
                "dd": None, "q": None, "pct": None, "ca": [], "tags": []}
        try:
            df, _ = loader(t, "1d")
            c = df["Close"].astype(float).dropna()
            item["vol"] = dc.volume_confirm(df, "IDX")
            if len(c) > 60:
                item["dd"] = (float(c.iloc[-1]) / float(c.tail(750).max()) - 1) * 100
                item["chg_60"] = (float(c.iloc[-1]) / float(c.iloc[-61]) - 1) * 100
            if score_fn:
                sc = score_fn(t, df)
                if sc:
                    item["q"], item["pct"] = sc["quintile"], sc["pct"]
                    item["q_src"] = sc.get("src", "big")
        except Exception as exc:  # noqa: BLE001
            logger.info("%s histori gagal: %s", t, exc)
        keep = ("MNA", "RIGHTS", "PRIVATE", "INSIDER", "TENDER", "BUYBACK", "UMA")
        item["backdoor"], item["news_n"], item["news_top"], item["ann"] = [], None, [], []
        try:
            ann = ann_fn(r.code, date.today() - timedelta(days=BACKDOOR_DAYS)) or []
            item["backdoor"] = backdoor_marks([a.get("title") for a in ann])
            item["ann"] = relevant_announcements(ann, ce.classify_title)
            if catalyst_fn is None:
                cut = (date.today() - timedelta(days=90)).isoformat()
                item["ca"] = sorted({k for a in ann if str(a.get("date", ""))[:10] >= cut
                                     for k in [ce.classify_title(a.get("title"))] if k in keep})
        except Exception as exc:  # noqa: BLE001
            logger.info("%s pengumuman gagal: %s", r.code, exc)
        if catalyst_fn is not None:
            try:
                snap_ca = catalyst_fn(t)
                item["ca"] = sorted({e.type_key for e in snap_ca.events if e.type_key in keep})
            except Exception:  # noqa: BLE001
                pass
        try:
            news = list(news_fn(t) or [])
            item["news_n"] = len(news)
            item["news_top"] = news_dicts(news)
        except Exception as exc:  # noqa: BLE001
            logger.info("%s berita gagal: %s", r.code, exc)
        if set(item["ca"]) - {"BUYBACK", "UMA"}:
            item["tags"].append("⚡ aksi korporasi")
        if len(item["backdoor"]) >= 2:
            item["tags"].append(f"🚪 jejak backdoor {len(item['backdoor'])}/5")
        if (item["news_n"] or 0) >= NEWS_BUSY:
            item["tags"].append("📰 ramai diberitakan")
        if item.get("q_src") == "small":
            if item["q"] == 5:
                item["tags"].append(SMALLQ_TAG)
        elif item["q"] and item["q"] >= 4:
            item["tags"].append("📈 momentum")
        item["tags"] += vol_tags(item.get("vol"))
        item["foreign"] = idx_flow.foreign_accumulation(flow, r.code)
        item["tags"] += foreign_tags(item["foreign"])
        if item["dd"] is not None and item["dd"] <= -50:
            item["tags"].append(DD_TAG)
        if item["q"] == 1:
            item["tags"].append("⚠️ Q1 (tren turun)")
        if "UMA" in item["ca"]:
            item["tags"].append("⚠️ UMA (gerak tidak wajar)")
        if "BUYBACK" in item["ca"]:
            item["tags"].append("⚠️ buyback (uji: cenderung tertinggal)")
        rows.append(item)
    for x in rows:
        x["points"] = research_points(x)
    rows.sort(key=lambda x: (x["points"], len(x.get("backdoor") or []), x.get("pct") or 0), reverse=True)
    res = {"date": snap.attrs.get("date"), "params": p, "funnel": funnel, "rows": rows,
           "computed": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    _save("radar_idx", res)
    return res


# =============================================================================
# CRYPTO
# =============================================================================

CG_MARKETS = "https://api.coingecko.com/api/v3/coins/markets"


LLAMA_PROTOCOLS = "https://api.llama.fi/protocols"
GATE_CONTRACTS = "https://api.gateio.ws/api/v4/futures/usdt/contracts"
GATE_STATS = "https://api.gateio.ws/api/v4/futures/usdt/contract_stats"
GATE_CANDLES = "https://api.gateio.ws/api/v4/spot/candlesticks"
TVL_MIN, TVL_UP = 1e7, 15.0                 # TVL ≥ US$10 jt dan naik ≥ 15% dalam 7 hari
FUND_SHORT, FUND_LONG = -0.0003, 0.0005     # funding per 8 jam: ≤ −0,03% (short membayar) / ≥ +0,05% (long berjejal)
OI_UP = 20.0                                # open interest naik ≥ 20% dalam 7 hari


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fetch_tvl(get: Callable) -> Dict[str, Dict[str, float]]:
    """{gecko_id: {tvl, chg7}} dari DefiLlama /protocols (beberapa protokol satu token dijumlah, perubahan dibobot TVL)."""
    agg: Dict[str, Dict[str, float]] = {}
    for r in get(LLAMA_PROTOCOLS) or []:
        gid, tvl, chg = r.get("gecko_id"), _f(r.get("tvl")), _f(r.get("change_7d"))
        if not gid or not tvl or tvl <= 0:
            continue
        a = agg.setdefault(gid, {"tvl": 0.0, "w": 0.0, "wsum": 0.0})
        a["tvl"] += tvl
        if chg is not None:
            a["w"] += tvl
            a["wsum"] += tvl * chg
    return {g: {"tvl": a["tvl"], "chg7": a["wsum"] / a["w"] if a["w"] else None} for g, a in agg.items()}


def fetch_funding(get: Callable) -> Tuple[Dict[str, float], str]:
    """{BASE: funding per 8 jam} semua perpetual USDT Gate.io (satu panggilan). Gagal → ({}, '')."""
    try:
        out = {}
        for r in get(GATE_CONTRACTS) or []:
            name, rate = str(r.get("name", "")), _f(r.get("funding_rate"))
            if not name.endswith("_USDT") or rate is None or r.get("in_delisting"):
                continue
            interval = _f(r.get("funding_interval")) or 28800
            out[name[:-5]] = rate * 28800 / interval          # samakan ke per 8 jam
        return out, ("Gate.io" if out else "")
    except Exception as exc:  # noqa: BLE001
        logger.info("funding Gate gagal: %s", exc)
        return {}, ""


def oi_change_7d(base: str, get: Callable) -> Optional[float]:
    """Perubahan open interest (US$) 7 hari dari statistik kontrak Gate.io (%). Tidak ada futures → None."""
    try:
        rows = get(GATE_STATS, {"contract": f"{base}_USDT", "interval": "1d", "limit": 8}) or []
        rows = sorted((r for r in rows if isinstance(r, dict)), key=lambda r: r.get("time") or 0)
        v = [x for x in (_f(r.get("open_interest_usd")) for r in rows) if x]
        if len(v) >= 6:
            return (v[-1] / v[0] - 1) * 100
    except Exception:  # noqa: BLE001
        pass
    return None


def gate_daily(base: str, get: Callable, days: int = 40) -> Optional[pd.DataFrame]:
    """Candle harian spot Gate.io (OHLC + volume dalam koin). Tidak ada pair → None."""
    try:
        rows = get(GATE_CANDLES, {"currency_pair": f"{base}_USDT", "interval": "1d", "limit": days}) or []
        # format Gate: [waktu, volume_quote, close, high, low, open, volume_base, selesai]
        recs = [(int(r[0]), float(r[5]), float(r[2]), float(r[6]) if len(r) > 6 else float(r[1])) for r in rows
                if isinstance(r, (list, tuple)) and len(r) >= 6
                and not (len(r) > 7 and str(r[7]).lower() == "false")]       # buang candle hari ini (belum selesai)
        if len(recs) < 26:
            return None
        df = pd.DataFrame(recs, columns=["t", "Open", "Close", "Volume"]).sort_values("t")
        return df.reset_index(drop=True)
    except Exception:  # noqa: BLE001
        return None


def crypto_tags(it: Dict[str, Any]) -> List[str]:
    tags = []
    if it.get("fees_trend") is not None and it["fees_trend"] >= 20 and (it.get("fees_30d") or 0) >= 1e5:
        tags.append(FEES_TAG)
    if (it.get("tvl") or 0) >= TVL_MIN and (it.get("tvl_chg7") or 0) >= TVL_UP:
        tags.append(TVL_TAG)
    fund, oi = it.get("funding"), it.get("oi_chg7")
    if fund is not None and oi is not None and oi >= OI_UP and fund <= FUND_SHORT:
        tags.append(SQUEEZE_TAG)
    if (it.get("news_n") or 0) >= NEWS_BUSY:
        tags.append("📰 ramai diberitakan")
    tags += vol_tags(it.get("vol"))
    if (it.get("chg_30d") or 0) >= 30:
        tags.append(MOM_TAG)
    if (it.get("ath_dd") or 0) <= -80:
        tags.append(ATH_TAG)
    if (it.get("fdv_mc") or 0) >= 2:
        tags.append("⚠️ FDV ≥ 2× MC (unlock)")
    if fund is not None and oi is not None and oi >= OI_UP and fund >= FUND_LONG:
        tags.append("⚠️ long berjejal")
    return tags


def _get(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    import macro_sentiment_fetcher as msf
    return msf._http_get_json(url, url.split("/")[2], params=params, timeout=25)


def run_crypto(params: Optional[Dict[str, float]] = None, progress: ProgressFn = None,
               get: Callable = _get, news_fn: Optional[Callable] = None) -> Dict[str, Any]:
    import learn_content as lc
    import research
    p = {**CRYPTO_DEFAULT, **(params or {})}
    rows: List[Dict[str, Any]] = []
    for page in (1, 2):
        try:
            rows += get(CG_MARKETS, {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250, "page": page,
                                     "price_change_percentage": "30d,1y"}) or []
        except Exception as exc:  # noqa: BLE001
            logger.info("CoinGecko halaman %s gagal: %s", page, exc)
        time.sleep(1.5)
    if not rows:
        res = {"error": "CoinGecko tidak bisa diambil"}
        _save("radar_crypto", res)
        return res
    funnel = {"500 teratas CoinGecko": len(rows)}
    big = {t.split("/")[0] for t in bt.LARGE_UNIVERSE["CRYPTO"]}
    c = [r for r in rows if str(r.get("symbol", "")).upper() not in STABLE
         and not WRAPPED.search(str(r.get("name", ""))) and not WRAPPED.search(str(r.get("symbol", "")))]
    funnel["tanpa stablecoin & token wrapped"] = len(c)
    c = [r for r in c if (r.get("market_cap") or 0) >= p["min_mcap_m"] * 1e6
         and (r.get("total_volume") or 0) / max(r.get("market_cap") or 1, 1) * 100 >= p["min_turnover_pct"]]
    funnel[f"market cap ≥ US${p['min_mcap_m']:g} jt & volume ≥ {p['min_turnover_pct']:g}% MC"] = len(c)
    fees, _ = research.cached("llama_dailyFees")
    if fees is None:
        try:
            fees = research.fetch_llama("dailyFees")
        except Exception:  # noqa: BLE001
            fees = []
    out = []
    for i, r in enumerate(c, start=1):
        sym = str(r.get("symbol", "")).upper()
        if progress and i % 25 == 0:
            progress(i, len(c), sym)
        mc, fdv = r.get("market_cap") or 0, r.get("fully_diluted_valuation") or 0
        f = research.match_llama(fees or [], r.get("name") or sym, r.get("id")) if fees else None
        item = {"symbol": sym, "name": r.get("name"), "rank": r.get("market_cap_rank"), "mcap_m": mc / 1e6,
                "chg_30d": r.get("price_change_percentage_30d_in_currency"),
                "chg_1y": r.get("price_change_percentage_1y_in_currency"), "ath_dd": r.get("ath_change_percentage"),
                "fdv_mc": fdv / mc if fdv and mc else None, "turnover": (r.get("total_volume") or 0) / mc * 100 if mc else None,
                "category": lc.CRYPTO_CATEGORY_OF.get(sym), "in_app": sym in big,
                "fees_30d": f["30d"] if f else None, "fees_trend": f.get("trend") if f else None, "tags": []}
        item["id"] = r.get("id")
        item["llama_slug"] = (f.get("slugs") or [None])[0] if f else None
        out.append(item)
    # Katalis khas crypto: data massal sekali panggil, lalu berita & open interest untuk kandidat teratas.
    ctx_err: List[str] = []
    tvl: Dict[str, Dict[str, float]] = {}
    try:
        tvl = fetch_tvl(get)
    except Exception as exc:  # noqa: BLE001
        ctx_err.append(f"TVL: {type(exc).__name__}")
    fund, fsrc = fetch_funding(get)
    if not fund:
        ctx_err.append("funding: tidak bisa diambil")
    for it in out:
        t = tvl.get(it.get("id") or "") or {}
        it["tvl"], it["tvl_chg7"] = t.get("tvl"), t.get("chg7")
        it["funding"] = fund.get(it["symbol"])
        it["oi_chg7"], it["news_n"], it["news_top"], it["vol"] = None, None, [], None
        it["tags"] = crypto_tags(it)
        it["points"] = research_points(it)
    out.sort(key=lambda x: (x["points"], x.get("fees_trend") or -999), reverse=True)
    if news_fn is None:
        import market_news
        news_fn = lambda sym: market_news.get_ticker_news(f"{sym}/USDT", days=NEWS_DAYS, limit=30).items  # noqa: E731
    top = out[: int(p["enrich"])]
    for i, it in enumerate(top, start=1):
        if progress:
            progress(i, len(top), it["symbol"])
        if it["funding"] is not None:
            it["oi_chg7"] = oi_change_7d(it["symbol"], get)
        px = gate_daily(it["symbol"], get)
        it["vol"] = dc.volume_confirm(px, "CRYPTO") if px is not None else None
        try:
            news = list(news_fn(it["symbol"]) or [])
            it["news_n"] = len(news)
            it["news_top"] = news_dicts(news)
        except Exception as exc:  # noqa: BLE001
            logger.info("%s berita gagal: %s", it["symbol"], exc)
        it["tags"] = crypto_tags(it)
        it["points"] = research_points(it)
    out.sort(key=lambda x: (x["points"], x.get("fees_trend") or -999), reverse=True)
    funnel["katalis crypto"] = (f"TVL {len(tvl)} token · funding {fsrc or '—'} ({len(fund)} pair)"
                                + (f" · gagal: {', '.join(ctx_err)}" if ctx_err else ""))
    res = {"params": p, "funnel": funnel, "rows": out[: int(p["enrich"]) * 3],
           "computed": datetime.now(timezone.utc).isoformat(timespec="minutes")}
    _save("radar_crypto", res)
    return res


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.WARNING)
    cmd = (sys.argv[1] if len(sys.argv) > 1 else "").upper()
    if cmd == "PROBE":
        snap = idx_snapshot()
        print("BEI:", len(snap), "saham", snap.attrs.get("date"), "| kolom contoh:",
              snap.head(3).to_dict("records") if not snap.empty else "—")
        try:
            print("CoinGecko:", len(_get(CG_MARKETS, {"vs_currency": "usd", "per_page": 5, "page": 1})), "baris")
        except Exception as exc:  # noqa: BLE001
            print("CoinGecko gagal:", exc)
        try:
            d = fetch_tvl(_get)
            print(f"TVL DefiLlama: {len(d)} token · contoh {list(d.items())[:2]}")
        except Exception as exc:  # noqa: BLE001
            print(f"TVL DefiLlama gagal: {type(exc).__name__}: {str(exc)[:150]}")
        fd, src = fetch_funding(_get)
        print(f"Funding: {len(fd)} pair dari {src or '—'} · BTC {fd.get('BTC')}")
        print("OI 7 hari ETH:", oi_change_7d("ETH", _get))
        px = gate_daily("ETH", _get)
        print("Candle Gate ETH:", None if px is None else f"{len(px)} hari · terakhir {px.tail(1).to_dict('records')}",
              "→", dc.volume_confirm(px, "CRYPTO") if px is not None else "—")
    elif cmd == "IDX":
        r = run_idx(progress=lambda i, n, t: print(f"\r  {i}/{n} {t}   ", end=""))
        print("\n", r.get("funnel"), len(r.get("rows", [])), "kandidat")
    elif cmd == "CRYPTO":
        r = run_crypto()
        print(r.get("funnel"), len(r.get("rows", [])), "kandidat")
    else:
        print(__doc__)
