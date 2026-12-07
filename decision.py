"""
decision.py — SATU sumber keputusan untuk QuantPulse.

Dipakai oleh tabel Peringkat cepat, Detail aset, laporan Analisa 6 langkah, dan Watchlist sehingga
label & angka tidak bisa berbeda antarhalaman.

Aturan (tetap, dibekukan sampai pemeliharaan Jan 2027):
  * Saham IDX & Crypto: keputusan HANYA dari Skor Kekuatan (satu-satunya yang lolos uji)
      Q4/Q5 → ✅ Kandidat · Q2/Q3 → ⬜ Bukan prioritas · Q1 → ⚠️ Hindari
  * Konfluensi (lolos uji awal) = pemecah seri DI ANTARA ✅ Kandidat: ≥ median kandidat → "tinggi".
    Hanya keterangan; belum mengubah status sampai dikonfirmasi Jan 2027.
  * Analisa 6 langkah = kualitas alasan & daftar risiko (grade A–E, bobot belum teruji). Tidak mengubah status.
  * Forex: belum ada alat teruji → status "Belum teruji".

Modul ini murni (tanpa Streamlit) agar mudah diuji.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

TESTED_CLASSES = ("IDX", "CRYPTO")
NOUN = {"IDX": "saham", "CRYPTO": "koin", "FOREX": "pair"}

KIND_BADGE = {"good": "qp-badge-good", "neutral": "qp-badge-neutral", "crit": "qp-badge-crit",
              "muted": "qp-badge-neutral"}


@dataclass
class Decision:
    asset_class: str
    status: str                       # Kandidat / Bukan prioritas / Hindari / Di luar model / Belum teruji
    kind: str                         # good / neutral / crit / muted
    label: str                        # teks badge, mis. "✅ Kandidat · Q5"
    action: str                       # kalimat tindakan
    quintile: Optional[int] = None
    pct: Optional[float] = None
    rank: Optional[int] = None
    n: Optional[int] = None
    konf: Optional[float] = None
    konf_median: Optional[float] = None
    konf_tier: Optional[str] = None   # "tinggi" / "rendah" (hanya untuk ✅ Kandidat)
    calib: Optional[Dict[str, Any]] = None   # statistik historis kuintil ini
    notes: List[str] = field(default_factory=list)

    @property
    def badge_class(self) -> str:
        return KIND_BADGE.get(self.kind, "qp-badge-neutral")

    @property
    def is_candidate(self) -> bool:
        return self.status == "Kandidat"

    @property
    def sort_key(self) -> tuple:
        """Urutan tampilan: kandidat dulu, lalu Skor Kekuatan, lalu konfluensi."""
        return (1 if self.is_candidate else 0, self.pct if self.pct is not None else -1,
                self.konf if self.konf is not None else -1)


# Gaya pegang yang teruji (Edge Lab · horizon, uji pertama 2026-11-21; konfirmasi Jan 2027).
# Cepat ≤5 hari & pegang 120 hari sudah diuji dan gugur → hanya ditulis sebagai ✖ agar tidak dicoba.
STYLE_FIT = {
    "IDX": {"cand": [("🌊 Swing ±20 hari ✅", "Teruji: Q5 di atas median 56% vs Q1 44%.")],
            "never": [("⚡ Cepat ✖", "≤5 hari: urutan skor benar, tapi biaya transaksi lebih besar dari keunggulannya."),
                      ("🏔️ Pegang 60–120 hari: belum terbukti", "Uji 21 Nov 2026 belum lolos.")]},
    "CRYPTO": {"cand": [("🌊 Swing 20 hari ✅", "Teruji: Q5 di atas median 54% vs Q1 46%."),
                        ("🏔️ Hold menengah 60 hari ✅ uji pertama",
                         "Q5 di atas median 63% vs Q1 41% (uji 21 Nov 2026, model dilatih untuk 60 hari). "
                         "Konfirmasi Jan 2027; rata-rata terangkat beberapa koin yang naik besar — tetap ½ ukuran.")],
               "never": [("⚡ Cepat ✖", "≤5 hari: keunggulan lemah."),
                         ("Pegang >3 bulan ✖", "120 hari: hanya lebih sedikit turunnya, rata-rata tetap rugi.")]},
}


def style_fit(d: "Decision") -> List[tuple]:
    """[(label, keterangan)] gaya pegang untuk kartu Keputusan. Forex: belum ada gaya teruji."""
    if d.asset_class == "FOREX":
        return [("Belum ada gaya teruji — konteks saja", "Carry, tren 12 bulan & arah berita sudah diuji dan gugur.")]
    cfg = STYLE_FIT.get(d.asset_class)
    if not cfg or d.quintile is None:
        return []
    head = cfg["cand"] if d.is_candidate else [("Belum cocok untuk gaya apa pun saat ini",
                                                 "Hanya ✅ Kandidat (Q4/Q5) yang teruji.")]
    return head + cfg["never"]


def _finite(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def konf_median(values: Iterable[Any]) -> Optional[float]:
    """Median konfluensi di antara kandidat (butuh ≥3 nilai agar bermakna)."""
    vals = sorted(v for v in (_finite(x) for x in values) if v is not None)
    if len(vals) < 3:
        return None
    m = len(vals) // 2
    return vals[m] if len(vals) % 2 else (vals[m - 1] + vals[m]) / 2


def quintile_calib(calib: Optional[Dict[str, Any]], q: Optional[int]) -> Optional[Dict[str, Any]]:
    if not calib or q is None:
        return None
    rows = calib.get("by_q") or {}
    row = rows.get(str(q)) or rows.get(q)
    return dict(row, horizon=calib.get("horizon", 20), oos=calib.get("oos"),
                beat_basis=calib.get("beat_basis")) if row else None


def calib_line(c: Optional[Dict[str, Any]], noun: str = "aset") -> str:
    """Kalimat peluang historis (out-of-sample, tanpa SL, sebelum biaya)."""
    if not c:
        return ""
    h = int(c.get("horizon", 20))
    if c.get("beat_basis") != "median":          # kalibrasi lama (vs rata-rata) — minta hitung ulang
        return f"hitung ulang peluang (python score_model.py CALIBRATE) — format lama"
    parts = [f"{c['beat']:.0f}% kali di atas median {noun} lain dalam {h} hari (acak = 50%)"]
    if c.get("up") is not None:
        parts.append(f"naik {c['up']:.0f}% kali")
    if c.get("median") is not None:
        parts.append(f"hasil tengah {c['median']:+.1f}%")
    if c.get("p10") is not None:
        parts.append(f"10% terburuk ≤ {c['p10']:+.1f}%")
    line = "historis " + ", ".join(parts)
    ex, med = c.get("excess"), c.get("median")
    if ex is not None and med is not None and ex > 0 and med < 0:
        line += (f". Keunggulan rata-rata {ex:+.1f}% terutama dari sedikit {noun} yang melonjak, sedangkan hasil "
                 "tengahnya negatif — sebar ke beberapa posisi kecil, jangan satu posisi besar")
    return line


def decide(asset_class: str, sc: Optional[Dict[str, Any]], konf: Any = None, below_ema200: bool = False,
           median: Optional[float] = None, calib: Optional[Dict[str, Any]] = None) -> Decision:
    """Keputusan satu aset. `sc` = Skor Kekuatan {pct, rank, n, quintile}; `calib` = calibration model."""
    k = _finite(konf)
    noun = NOUN.get(asset_class, "aset")
    if asset_class not in TESTED_CLASSES:
        return Decision(asset_class, "Belum teruji", "muted", "◻ Belum teruji",
                        "Belum ada alat teruji untuk pasar ini — Analisa & Konfluensi hanya panduan, lot kecil.",
                        konf=k)
    if not sc:
        return Decision(asset_class, "Di luar model", "muted", "— Di luar model",
                        f"Skor Kekuatan tidak tersedia untuk {noun} ini (histori pendek / data tidak terbaru) — "
                        "tidak ada dasar teruji untuk membeli.", konf=k)
    q = int(sc["quintile"])
    base = dict(quintile=q, pct=_finite(sc.get("pct")), rank=sc.get("rank"), n=sc.get("n"), konf=k,
                konf_median=median, calib=quintile_calib(calib, q))
    if q == 1:
        return Decision(asset_class, "Hindari", "crit", "⚠️ Hindari · Q1", "Hindari — jangan beli.", **base)
    if q <= 3:
        return Decision(asset_class, "Bukan prioritas", "neutral", f"⬜ Bukan prioritas · Q{q}",
                        "Lewati dulu — pilih yang ✅ Kandidat (Q4/Q5). Simpan ke watchlist bila alasannya bagus.",
                        **base)
    d = Decision(asset_class, "Kandidat", "good", f"✅ Kandidat · Q{q}",
                 "Boleh dibeli sesuai Rencana (SL & jual hari ke-20).", **base)
    if k is not None and median is not None:
        d.konf_tier = "tinggi" if k >= median else "rendah"
        d.label += f" · konf. {d.konf_tier}"
        if d.konf_tier == "rendah":
            d.notes.append("Konfluensi di bawah median kandidat lain — bila harus memilih, dahulukan yang tinggi "
                           "(lolos uji awal, konfirmasi Jan 2027).")
    if below_ema200 and asset_class == "IDX":
        d.label += " · <EMA200"
        d.notes.append("Harga di bawah EMA200 — tidak terbukti merugikan, pertimbangkan lot ±½.")
    return d


def reconcile(d: Decision, verdict_kind: Optional[str], grade: Optional[str]) -> str:
    """Satu kalimat yang menyatukan keputusan teruji dengan kualitas alasan (Analisa 6 langkah)."""
    if d.status in ("Belum teruji", "Di luar model") or not verdict_kind:
        return ""
    g = f" (alasan {grade})" if grade else ""
    if d.is_candidate:
        if verdict_kind == "good":
            return f"Timing teruji DAN alasan kuat{g} — kandidat paling lengkap."
        if verdict_kind == "crit":
            return (f"Timing teruji mendukung, tapi alasan lemah{g}. Boleh sesuai aturan; perhatikan daftar "
                    "risiko sebagai sinyal keluar.")
        return f"Timing teruji mendukung; alasan cukup{g} — cek yang membuat naik kelas."
    if d.status == "Hindari":
        return f"Model teruji menilai tertinggal — alasan{g} tidak membatalkan ini."
    if verdict_kind == "good":
        return f"Alasan kuat{g} tapi timing belum (Q{d.quintile}) — simpan ke watchlist, beli saat naik ke Q4/Q5."
    return f"Timing belum (Q{d.quintile}) dan alasan belum kuat{g} — lewati."


GRADE_EDGES = ((75, "A"), (60, "B"), (45, "C"), (30, "D"))


def grade_of(total: Any) -> str:
    v = _finite(total)
    if v is None:
        return "—"
    for edge, g in GRADE_EDGES:
        if v >= edge:
            return g
    return "E"


__all__ = ["Decision", "decide", "konf_median", "quintile_calib", "calib_line", "reconcile", "grade_of",
           "TESTED_CLASSES"]


# =============================================================================
# KONFIRMASI VOLUME (alasan pendukung kartu "terkuat" — BELUM teruji sebagai filter)
# =============================================================================
# HASIL UJI (Edge Lab VOLCONF, Des 2026): di antara kandidat Q5, "naik + volume ramai" TIDAK terbukti lebih baik
# (IDX selisih +1,9%/20 hari, CI −0,14..4,12, 3/5 periode; crypto −9,1%) dan "naik + volume sepi" TIDAK lebih buruk
# (IDX −0,05; crypto +0,63). Karena itu teks di bawah hanya menyebut faktanya (gerak & rasio volume) tanpa menyimpulkan
# "pembeli sungguhan" atau "jebakan", dan semua status bertanda netral.
# Harga naik harus didukung volume: naik dengan volume ramai = ada pembeli sungguhan; naik dengan volume sepi =
# mudah berbalik (jebakan). Aturan tetap (ditulis sebelum dipakai, tidak diubah setelah melihat hasil):
#   gerak 5 hari  = close hari ini ÷ close 5 hari lalu − 1; ambang IDX ±3%, crypto ±5%
#   rasio volume  = rata-rata volume 5 hari ÷ rata-rata 20 hari sebelumnya; ramai ≥ 1,5× · sepi < 0,8×
#   volume naik/turun = jumlah volume hari hijau ÷ hari merah, 10 hari terakhir
VOL_MOVE = {"IDX": 0.03, "CRYPTO": 0.05}
VOL_BUSY, VOL_THIN = 1.5, 0.8


def volume_confirm(df: Any, asset_class: str = "IDX") -> Optional[Dict[str, Any]]:
    """{state, kind, text, ratio, updown, move} atau None bila data volume tidak cukup / kosong."""
    try:
        c = df["Close"].astype(float).to_numpy()
        o = df["Open"].astype(float).to_numpy()
        v = df["Volume"].astype(float).to_numpy()
    except Exception:  # noqa: BLE001
        return None
    if len(c) < 26 or not (v[-25:] > 0).sum() >= 20:
        return None
    prev = v[-25:-5]
    prev = prev[prev > 0]
    if len(prev) < 10 or c[-6] <= 0:
        return None
    ratio = float(v[-5:].mean() / prev.mean())
    move = float(c[-1] / c[-6] - 1)
    up = float(v[-10:][c[-10:] > o[-10:]].sum())
    dn = float(v[-10:][c[-10:] < o[-10:]].sum())
    updown = up / dn if dn > 0 else (float("inf") if up > 0 else None)
    th = VOL_MOVE.get(asset_class, 0.03)
    r_txt = f"{ratio:.1f}×".replace(".", ",")
    pct = f"{move * 100:+.0f}%"
    if move >= th and ratio >= VOL_BUSY:
        state, kind, text = "up_busy", "neutral", f"Naik {pct} dengan volume ramai ({r_txt} rata-rata)"
    elif move >= th and ratio < VOL_THIN:
        state, kind, text = "up_thin", "neutral", f"Naik {pct} dengan volume sepi ({r_txt} rata-rata)"
    elif move >= th:
        state, kind, text = "up_normal", "neutral", f"Naik {pct}, volume biasa ({r_txt})"
    elif move <= -th and ratio >= VOL_BUSY:
        state, kind, text = "down_busy", "neutral", f"Turun {pct} dengan volume ramai ({r_txt} rata-rata)"
    else:
        state, kind, text = "flat", "neutral", f"Harga {pct} 5 hari, volume {r_txt}"
    if updown is not None and updown != float("inf"):
        text += f" · volume hari hijau {updown:.1f}× hari merah".replace(".", ",")
    return {"state": state, "kind": kind, "text": text, "ratio": round(ratio, 2), "move": round(move * 100, 1),
            "updown": None if updown in (None, float("inf")) else round(updown, 2)}
