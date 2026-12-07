"""
learn_page.py — halaman "Belajar": kamus istilah per pasar, alur analisa, peta keterkaitan, kalkulator, contoh data asli.

Materi ada di learn_content.py (data murni). Modul ini hanya tampilan Streamlit.
"""
from __future__ import annotations

import math
import re
from html import escape
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import streamlit as st

import learn_content as lc
from ui_theme import page_header, purpose, section

_CSS = """
<style>
.qp-learn{background:var(--qp-surface);border:1px solid var(--qp-border);border-radius:12px;padding:14px 16px;margin:0 0 10px}
.qp-learn h4{margin:0 0 2px;font-size:1.02rem}
.qp-learn .s{color:var(--qp-text-2);margin:0 0 8px}
.qp-learn .row{display:grid;grid-template-columns:130px 1fr;gap:10px;padding:6px 0;border-top:1px solid var(--qp-border)}
.qp-learn .row b{color:var(--qp-muted);font-weight:600;font-size:.84rem}
.qp-learn .f{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.86rem;color:var(--qp-text)}
.qp-learn .lk{color:var(--qp-text)}
.qp-learn .tr{color:#f5b85a}
.qp-learn .ap{color:var(--qp-muted);font-size:.86rem}
.qp-lv{display:inline-block;font-size:.72rem;font-weight:600;padding:2px 8px;border-radius:999px;margin-left:8px;
 vertical-align:2px}
.qp-lv1{background:var(--qp-good-bg);color:var(--qp-good-text);border:1px solid var(--qp-good-bd)}
.qp-lv2{background:var(--qp-surface-2);color:var(--qp-text-2);border:1px solid var(--qp-border)}
.qp-lv3{background:transparent;color:var(--qp-muted);border:1px dashed var(--qp-border)}
.qp-flow{display:grid;grid-template-columns:34px 1fr;gap:10px;align-items:start;padding:8px 0;border-top:1px solid var(--qp-border)}
.qp-flow .n{width:28px;height:28px;border-radius:50%;background:var(--qp-surface-2);display:flex;align-items:center;
 justify-content:center;font-weight:700;color:var(--qp-accent,#4b8dfa)}
div[role="radiogroup"] label p{color:var(--qp-text-2)!important;opacity:1!important}
@media (max-width:760px){.qp-learn .row{grid-template-columns:1fr}}
</style>"""


def _term_html(t: lc.Term) -> str:
    rows = [("Rumus", t.formula, "f"), ("Cara baca", t.read, ""), ("Keterkaitan", t.links, "lk"),
            ("Jebakan", t.trap, "tr"), ("Di QuantPulse", t.app, "ap")]
    body = "".join(f'<div class="row"><b>{escape(k)}</b><div class="{c}">{escape(v)}</div></div>'
                   for k, v, c in rows if v)
    lv = f'<span class="qp-lv qp-lv{t.level}">{lc.LEVEL_LABEL.get(t.level, "")}</span>'
    return f'<div class="qp-learn"><h4>{escape(t.name)}{lv}</h4><div class="s">{escape(t.short)}</div>{body}</div>'


def _terms(terms: List[lc.Term], query: str = "") -> None:
    q = query.strip()
    pat = re.compile(r"(?<![A-Za-zÀ-ÿ])" + re.escape(q), re.IGNORECASE) if q else None   # awal kata: 'nim' ≠ 'minimum'
    shown = [t for t in terms if pat is None or pat.search(t.name) or pat.search(t.short)] or \
            [t for t in terms if pat is not None and pat.search(" ".join((t.formula, t.read, t.links, t.trap)))]
    if st.session_state.get("lc_core"):
        shown = [t for t in shown if t.level == 1]
    shown = sorted(shown, key=lambda t: t.level)                     # wajib tahu dulu (urutan asli dipertahankan)
    if not shown:
        st.caption("Tidak ada istilah yang cocok" + (" (filter 'Wajib tahu' aktif)." if st.session_state.get("lc_core")
                                                     else "."))
        return
    st.markdown("".join(_term_html(t) for t in shown), unsafe_allow_html=True)


def _sector_lookup() -> None:
    """Cari sektor sebuah saham → tampilkan sektor BEI, bisnisnya, dan apa yang perlu dilihat."""
    codes = sorted(lc.STOCK_SECTOR)
    c1, c2 = st.columns([1.2, 3], vertical_alignment="center")
    code = c1.selectbox("Cari sektor saham", ["—"] + codes, key="lc_code", help="Contoh saham besar. Sektor resmi BEI "
                        "(IDX-IC) bisa dicek di profil emiten idx.co.id.")
    if code == "—":
        c2.caption("Pilih kode (mis. ASII) untuk melihat sektornya & angka yang perlu diperhatikan. Atau pilih sektor di "
                   "bawah.")
        st.session_state["lc_pick_sector"] = st.session_state.get("lc_pick_sector")
        return
    sec, biz = lc.STOCK_SECTOR[code]
    st.session_state["lc_pick_sector"] = sec
    must = [t.name.split(" — ")[0].split(" (")[0] for t in lc.SECTORS.get(sec, []) if t.level == 1] or \
           [t.name.split(" — ")[0] for t in lc.SECTORS.get(sec, [])][:3]
    c2.markdown(f'<div class="qp-learn" style="margin:0"><b>{escape(code)}</b> · sektor '
                f'<b>{escape(lc.SECTOR_PARENT.get(sec, sec))}</b> — {escape(biz)}<div class="s" style="margin:4px 0 0">'
                f'Perhatikan: {escape(", ".join(must))} · plus rasio umum di tab Saham (PER, PBV, ROE, DER, dividen)'
                '</div></div>', unsafe_allow_html=True)


def _coin_lookup() -> None:
    coins = sorted(lc.CRYPTO_CATEGORY_OF)
    c1, c2 = st.columns([1.2, 3], vertical_alignment="center")
    coin = c1.selectbox("Cari kategori koin", ["—"] + coins, key="lc_coin",
                        help="Koin di universe QuantPulse. Kategori = padanan 'sektor' di saham.")
    if coin == "—":
        c2.caption("Pilih koin (mis. SOL, UNI, DOGE) untuk melihat kategorinya & apa yang menggerakkannya.")
        return
    cat = next(t for t in lc.CRYPTO_CATEGORIES if t.key == lc.CRYPTO_CATEGORY_OF[coin])
    c2.markdown(f'<div class="qp-learn" style="margin:0"><b>{escape(coin)}</b> · kategori <b>{escape(cat.name)}</b>'
                f'<div class="s" style="margin:4px 0 0">Perhatikan: {escape(cat.read)}</div></div>', unsafe_allow_html=True)
    st.markdown(_term_html(cat), unsafe_allow_html=True)


def _pair_lookup() -> None:
    c1, c2 = st.columns([1.2, 3], vertical_alignment="center")
    pair = c1.selectbox("Cari pair", ["—"] + lc.PAIRS, key="lc_pair_look",
                        help="Lihat apa yang menggerakkan kedua mata uang dalam pair.")
    if pair == "—":
        c2.caption("Pilih pair (mis. USD/JPY, XAU/USD) untuk melihat bank sentral, data penting & karakter kedua mata uang.")
        return
    base, quote = pair.split("/")
    c2.markdown(f'<div class="qp-learn" style="margin:0"><b>{escape(pair)}</b><div class="s" style="margin:4px 0 0">'
                f'{escape(lc.pair_reading(base, quote))}</div></div>', unsafe_allow_html=True)
    st.markdown("".join(_term_html(lc.CURRENCY_BY_CODE[c]) for c in (base, quote) if c in lc.CURRENCY_BY_CODE),
                unsafe_allow_html=True)


def _workflow(steps: List[Any]) -> None:
    st.markdown('<div class="qp-learn">' + "".join(
        f'<div class="qp-flow"><div class="n">{i}</div><div><b>{escape(a)}</b><div class="s" style="margin:2px 0 0">'
        f'{escape(b)}</div></div></div>' for i, (a, b) in enumerate(steps, start=1)) + '</div>', unsafe_allow_html=True)


def _map(name: str) -> None:
    dot, text = lc.MAPS[name]
    st.markdown(f'<div class="qp-summary">{escape(text)}</div>', unsafe_allow_html=True)
    try:
        st.graphviz_chart(dot, width="stretch")
    except TypeError:                                    # Streamlit lama
        st.graphviz_chart(dot, use_container_width=True)


def _fmt(v: Optional[float], suffix: str = "", nd: int = 1) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:,.{nd}f}{suffix}".replace(",", "X").replace(".", ",").replace("X", ".")


def _calculators() -> None:
    t1, t2, t3, t4 = st.tabs(["Valuasi saham", "Bank", "Crypto", "Forex & emas"])
    with t1:
        c = st.columns(4)
        price = c[0].number_input("Harga (Rp)", 1.0, value=4700.0, step=10.0, key="lc_p")
        eps = c[1].number_input("EPS setahun (Rp)", value=420.0, step=10.0, key="lc_eps")
        bvps = c[2].number_input("Nilai buku/saham (Rp)", value=3000.0, step=10.0, key="lc_bv")
        dps = c[3].number_input("Dividen/saham (Rp)", 0.0, value=250.0, step=5.0, key="lc_dps")
        per = price / eps if eps else None
        pbv = price / bvps if bvps else None
        roe = eps / bvps * 100 if bvps else None
        dy = dps / price * 100
        payout = dps / eps * 100 if eps > 0 else None
        g = roe * (1 - (payout or 0) / 100) if roe is not None else None
        st.markdown(
            f'<div class="qp-learn"><div class="row"><b>PER</b><div>{_fmt(per, "x")} → earnings yield '
            f'{_fmt(100 / per if per else None, "%")}</div></div>'
            f'<div class="row"><b>PBV</b><div>{_fmt(pbv, "x", 2)}</div></div>'
            f'<div class="row"><b>ROE</b><div>{_fmt(roe, "%")} · cek: PER × ROE = {_fmt((per or 0) * (roe or 0) / 100, "x", 2)} '
            f'= PBV ✓</div></div>'
            f'<div class="row"><b>Dividen</b><div>yield {_fmt(dy, "%")} · payout {_fmt(payout, "%")}</div></div>'
            f'<div class="row"><b>Tumbuh sendiri</b><div>≈ ROE × (1 − payout) = {_fmt(g, "%")} per tahun</div></div>'
            '</div>', unsafe_allow_html=True)
        coe = st.slider("Biaya modal (COE) %", 8.0, 16.0, 12.0, 0.5, key="lc_coe")
        if roe is not None and g is not None and coe > g:
            fair = (roe - g) / (coe - g)
            st.caption(f"PBV wajar ≈ (ROE − g) ÷ (COE − g) = ({_fmt(roe)} − {_fmt(g)}) ÷ ({_fmt(coe)} − {_fmt(g)}) = "
                       f"{_fmt(fair, 'x', 2)} → harga wajar ≈ Rp{_fmt(fair * bvps, '', 0)}. Model sederhana, hanya untuk "
                       "memahami hubungan ROE–PBV.")
    with t2:
        c = st.columns(3)
        giro = c[0].number_input("Giro (Rp T)", 0.0, value=300.0, key="lc_giro")
        tab = c[1].number_input("Tabungan (Rp T)", 0.0, value=550.0, key="lc_tab")
        depo = c[2].number_input("Deposito (Rp T)", 0.0, value=250.0, key="lc_depo")
        c = st.columns(4)
        kredit = c[0].number_input("Kredit (Rp T)", 0.0, value=900.0, key="lc_kr")
        npl = c[1].number_input("Kredit kol. 3–5 (Rp T)", 0.0, value=18.0, key="lc_npl")
        ckpn = c[2].number_input("Cadangan CKPN (Rp T)", 0.0, value=40.0, key="lc_ckpn")
        nii = c[3].number_input("Pend. bunga bersih setahun (Rp T)", 0.0, value=70.0, key="lc_nii")
        aset_prod = st.number_input("Aset produktif rata-rata (Rp T)", 1.0, value=1300.0, key="lc_ap")
        dpk = giro + tab + depo
        casa = (giro + tab) / dpk * 100 if dpk else None
        ldr = kredit / dpk * 100 if dpk else None
        nplr = npl / kredit * 100 if kredit else None
        cov = ckpn / npl * 100 if npl else None
        nim = nii / aset_prod * 100
        tone = lambda ok: "color:var(--qp-good-text)" if ok else "color:#f5b85a"  # noqa: E731
        st.markdown(
            f'<div class="qp-learn">'
            f'<div class="row"><b>CASA</b><div style="{tone((casa or 0) >= 70)}">{_fmt(casa, "%")} — '
            f'{"dana murah dominan" if (casa or 0) >= 70 else "banyak dana mahal (deposito)"}</div></div>'
            f'<div class="row"><b>LDR</b><div style="{tone(80 <= (ldr or 0) <= 92)}">{_fmt(ldr, "%")} — '
            f'{"sehat" if 80 <= (ldr or 0) <= 92 else "terlalu tinggi (likuiditas ketat)" if (ldr or 0) > 92 else "dana menganggur"}'
            f'</div></div>'
            f'<div class="row"><b>NPL gross</b><div style="{tone((nplr or 0) < 3)}">{_fmt(nplr, "%", 2)}</div></div>'
            f'<div class="row"><b>Coverage</b><div style="{tone((cov or 0) >= 150)}">{_fmt(cov, "%", 0)}</div></div>'
            f'<div class="row"><b>NIM</b><div>{_fmt(nim, "%", 2)}</div></div>'
            f'<div class="row"><b>Rangkaian</b><div class="lk">CASA {_fmt(casa, "%", 0)} → biaya dana '
            f'{"rendah" if (casa or 0) >= 70 else "tinggi"} → NIM {_fmt(nim, "%", 1)} · NPL {_fmt(nplr, "%", 1)} dengan '
            f'coverage {_fmt(cov, "%", 0)} → {"bantalan cukup, laba relatif aman" if (cov or 0) >= 150 else "pencadangan bisa menekan laba"}'
            f'</div></div></div>', unsafe_allow_html=True)
    with t3:
        c = st.columns(4)
        px = c[0].number_input("Harga ($)", 0.0, value=2.0, step=0.1, key="lc_cp")
        circ = c[1].number_input("Suplai beredar (juta)", 0.0, value=400.0, key="lc_circ")
        maxs = c[2].number_input("Suplai maksimum (juta)", 0.0, value=1000.0, key="lc_max")
        unlock = c[3].number_input("Unlock 30 hari (juta)", 0.0, value=12.0, key="lc_unl")
        c = st.columns(2)
        fr = c[0].number_input("Funding per 8 jam (%)", value=0.03, step=0.005, format="%.3f", key="lc_fr")
        lev = c[1].number_input("Leverage (x)", 1.0, 125.0, value=10.0, step=1.0, key="lc_lev")
        mc, fdv = px * circ, px * maxs
        st.markdown(
            f'<div class="qp-learn">'
            f'<div class="row"><b>Market cap / FDV</b><div>${_fmt(mc, " jt", 0)} / ${_fmt(fdv, " jt", 0)} · MC/FDV '
            f'{_fmt(circ / maxs * 100 if maxs else None, "%", 0)} — '
            f'{"banyak token belum beredar" if maxs and circ / maxs < 0.5 else "sebagian besar sudah beredar"}</div></div>'
            f'<div class="row"><b>Unlock</b><div style="{"color:#f5b85a" if circ and unlock / circ >= 0.02 else ""}">'
            f'{_fmt(unlock / circ * 100 if circ else None, "%", 1)} suplai dalam 30 hari'
            f'{" — risiko besar (≥2%)" if circ and unlock / circ >= 0.02 else ""}</div></div>'
            f'<div class="row"><b>Funding</b><div>≈ {_fmt(fr * 3 * 365, "% per tahun", 0)} dibayar long → '
            f'{"long ramai" if fr >= 0.03 else "short ramai" if fr < 0 else "normal"}</div></div>'
            f'<div class="row"><b>Likuidasi</b><div>±{_fmt(100 / lev, "%", 1)} gerak melawan posisi (sebelum margin '
            f'pemeliharaan) — {"sangat rawan untuk koin yang bergerak 5–10%/hari" if lev >= 5 else "masih longgar"}</div></div>'
            '</div>', unsafe_allow_html=True)
    with t4:
        c = st.columns(4)
        pair = c[0].selectbox("Pair", ["EUR/USD", "GBP/USD", "USD/JPY", "XAU/USD"], key="lc_pair")
        lot = c[1].number_input("Lot", 0.01, value=0.10, step=0.01, key="lc_lot")
        sl = c[2].number_input("Jarak SL (pip / $ untuk emas)", 0.1, value=30.0, key="lc_sl")
        lev = c[3].number_input("Leverage", 1.0, 1000.0, value=100.0, key="lc_flev")
        jpy_rate = st.number_input("Kurs USD/JPY (untuk pair JPY)", 50.0, 300.0, value=150.0, key="lc_jpy")
        if pair == "XAU/USD":
            per_unit, notional, unit = 100 * lot, 100 * lot * 2600, "$1 gerak"
        else:
            pip = 0.01 if "JPY" in pair else 0.0001
            per_unit = pip * 100_000 * lot / (jpy_rate if "JPY" in pair else 1)
            notional, unit = 100_000 * lot * (1 if pair.startswith("USD") else 1.1), "pip"
        st.markdown(
            f'<div class="qp-learn"><div class="row"><b>Nilai per {unit}</b><div>${_fmt(per_unit, "", 2)}</div></div>'
            f'<div class="row"><b>Rugi bila kena SL</b><div>${_fmt(per_unit * sl, "", 2)}</div></div>'
            f'<div class="row"><b>Margin ≈</b><div>${_fmt(notional / lev, "", 0)} (nilai posisi ≈ ${_fmt(notional, "", 0)} ÷ '
            f'{_fmt(lev, "x", 0)})</div></div>'
            '<div class="row"><b>Aturan</b><div class="lk">Pilih lot dari risiko: lot = (1% modal) ÷ (nilai per pip × jarak '
            'SL). Leverage hanya menentukan margin, bukan ukuran yang aman.</div></div></div>', unsafe_allow_html=True)
        st.caption("Perkiraan untuk belajar (harga emas & EUR diasumsikan). Untuk angka pasti pakai menu Kalkulator lot.")


def _example(fund_loader: Optional[Callable[[List[str]], pd.DataFrame]], universe: List[str]) -> None:
    st.caption("Ambil angka asli satu saham (Yahoo Finance) lalu lihat hubungan antar-angkanya.")
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    opts = [t.replace(".JK", "") for t in universe]
    code = c1.selectbox("Saham", opts, index=opts.index("BBRI") if "BBRI" in opts else 0, key="lc_ex")
    if not c2.button("Tampilkan", key="lc_ex_go", icon=":material/query_stats:", width="stretch"):
        return
    if fund_loader is None:
        st.caption("Data fundamental tidak tersedia.")
        return
    try:
        df = fund_loader([f"{code}.JK"])
    except Exception as exc:  # noqa: BLE001
        st.error(f"Gagal mengambil data: {exc}")
        return
    if df is None or df.empty:
        st.caption("Data tidak tersedia untuk saham ini.")
        return
    r = df.iloc[0].to_dict()
    num = lambda k: (float(r[k]) if r.get(k) is not None and pd.notna(r.get(k)) else None)  # noqa: E731
    pe, pbv, roe, roa, der = num("pe"), num("pbv"), num("roe"), num("roa"), num("der")
    dy, npm, eg = num("div_yield"), num("net_margin"), num("eps_growth")
    lines = [("PER", f"{_fmt(pe, 'x')} → setiap Rp100 harga 'membeli' Rp{_fmt(100 / pe if pe else None, '', 1)} laba "
                     "setahun" if pe and pe > 0 else "rugi / tidak tersedia"),
             ("PBV", f"{_fmt(pbv, 'x', 2)}"),
             ("ROE", f"{_fmt(roe, '%')}" + (f" · ROA {_fmt(roa, '%')} → leverage ≈ {_fmt(roe / roa, 'x')} (aset ÷ ekuitas)"
                                             if roe and roa else "")),
             ("Cek PBV = PER × ROE", f"{_fmt(pe, 'x')} × {_fmt(roe, '%')} = {_fmt(pe * roe / 100 if pe and roe else None, 'x', 2)}"
                                     f" vs PBV {_fmt(pbv, 'x', 2)} (beda kecil wajar: periode laba & modal berbeda)"),
             ("Dividen", f"yield {_fmt(dy, '%')}" + (f" · payout ≈ yield × PER = {_fmt(dy * pe, '%', 0)}" if dy and pe else "")),
             ("Margin & tumbuh", f"NPM {_fmt(npm, '%')} · EPS growth {_fmt(eg, '%')}"
              + (f" · PEG ≈ {_fmt(pe / eg, '', 2)}" if pe and eg and eg > 0 else "")),
             ("Utang", f"DER {_fmt(der, 'x', 2)}" if der is not None else "DER tidak dipakai untuk bank/keuangan")]
    if roe and pbv:
        verdict = ("PBV di bawah ROE ÷ 12% — relatif murah untuk tingkat ROE-nya" if pbv <= roe / 12 else
                   "PBV di atas ROE ÷ 12% — pasar sudah menghargai ROE-nya, butuh pertumbuhan untuk naik lagi")
        lines.append(("Kesimpulan belajar", verdict))
    st.markdown(f'<div class="qp-learn"><h4>{escape(code)} · {escape(str(r.get("name") or ""))}</h4>'
                f'<div class="s">{escape(str(r.get("sector") or ""))} · harga Rp{_fmt(num("price"), "", 0)}</div>'
                + "".join(f'<div class="row"><b>{escape(k)}</b><div>{escape(v)}</div></div>' for k, v in lines)
                + '</div>', unsafe_allow_html=True)
    if code in lc.STOCK_SECTOR:
        sec, biz = lc.STOCK_SECTOR[code]
        st.caption(f"Sektor: {lc.SECTOR_PARENT.get(sec, sec)} — {biz}. Angka khusus sektornya ada di tab Sektor → {sec}.")
    if "bank" in str(r.get("sector") or "").lower() or "financial" in str(r.get("sector") or "").lower():
        st.caption("Bank: NIM, CASA, NPL, LDR, CAR tidak tersedia di Yahoo — lihat laporan keuangan bulanan bank di situsnya "
                   "atau Stockbit, lalu masukkan ke Kalkulator → Bank.")


def render(fund_loader: Optional[Callable[[List[str]], pd.DataFrame]] = None,
           universe: Optional[List[str]] = None) -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    page_header("Belajar", "Arti istilah, cara menghitung, dan keterkaitannya untuk menganalisa saham, crypto & forex",
                eyebrow="Alat")
    purpose("memahami istilah, rumus dan cara membaca setiap angka di aplikasi ini.", "info")
    c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
    q = c1.text_input("Cari istilah", placeholder="mis. NIM, ekuitas, right issue, funding, pip…", key="lc_q",
                      label_visibility="collapsed")
    c2.toggle("Hanya 'Wajib tahu'", key="lc_core",
              help="Mulai dari istilah yang paling sering dipakai untuk menganalisa. Matikan untuk melihat semua.")
    if q.strip():
        section("Hasil pencarian")
        _terms([t for ts in lc.ALL_TERMS.values() for t in ts], q)
        return
    names = ["Alur analisa", "Saham", "Sektor", "Crypto", "Forex & emas", "Makro", "Peta keterkaitan", "Kalkulator",
             "Contoh data asli"]
    want = st.session_state.pop("lc_tab_default", None)        # dari tombol "Pelajari" di laporan Analisa
    try:
        tabs = st.tabs(names, default=want if want in names else None)
    except TypeError:                                          # Streamlit tanpa parameter default
        tabs = st.tabs(names)
    with tabs[0]:
        st.caption("Urutan berpikir yang dipakai QuantPulse. Langkah 1 selalu keputusan yang TERUJI; sisanya untuk "
                   "memahami & mengelola risiko.")
        for name, steps in lc.WORKFLOWS.items():
            section(name)
            _workflow(steps)
    with tabs[1]:
        grp = st.radio("Kelompok", list(lc.STOCK_GROUPS), horizontal=True, key="lc_grp", label_visibility="collapsed")
        if grp == "Laporan keuangan":
            _map("Laporan keuangan")
        elif grp == "Valuasi & rasio":
            _map("Valuasi saham")
        _terms(lc.STOCK_GROUPS[grp])
    with tabs[2]:
        _sector_lookup()
        keys = list(lc.SECTORS)
        pick = st.session_state.get("lc_pick_sector")
        sec = st.radio("Sektor", keys, index=keys.index(pick) if pick in keys else 0, horizontal=True,
                       key=f"lc_sec_{pick or 'x'}", label_visibility="collapsed",
                       format_func=lambda k: lc.SECTOR_LABEL.get(k, k))
        if sec == "Bank":
            _map("Bank")
        elif sec == "Batu bara":
            _map("Batu bara & komoditas")
        _terms(lc.SECTORS[sec])
    with tabs[3]:
        _coin_lookup()
        grp = st.radio("Kelompok crypto", list(lc.CRYPTO_GROUPS), horizontal=True, key="lc_cgrp",
                       label_visibility="collapsed")
        if grp == "Derivatif & leverage":
            _map("Crypto derivatif")
        elif grp in ("Tokenomics & fundamental", "On-chain & aliran dana"):
            _map("Crypto suplai & permintaan")
        _terms(lc.CRYPTO_GROUPS[grp])
    with tabs[4]:
        _pair_lookup()
        grp = st.radio("Kelompok forex", list(lc.FOREX_GROUPS), horizontal=True, key="lc_fgrp",
                       label_visibility="collapsed")
        if grp in ("Data & bank sentral", "Sentimen & posisi"):
            _map("Forex & emas")
        elif grp == "Emas":
            _map("Emas")
        elif grp == "Profil mata uang":
            st.markdown('<div class="qp-learn">' + "".join(
                f'<div class="row"><b>{escape(k)}</b><div>{escape(v)}</div></div>' for k, v in lc.PAIR_GROUPS.items())
                + '</div>', unsafe_allow_html=True)
        _terms(lc.FOREX_GROUPS[grp])
    with tabs[5]:
        _terms(lc.MACRO)
    with tabs[6]:
        name = st.radio("Peta", list(lc.MAPS), horizontal=True, key="lc_map", label_visibility="collapsed")
        _map(name)
        st.caption("Panah = 'memengaruhi'. Hubungan sebab-akibat umum untuk belajar — belum tentu teruji sebagai sinyal "
                   "trading.")
    with tabs[7]:
        _calculators()
    with tabs[8]:
        _example(fund_loader, universe or [])
    st.caption("Patokan angka = kisaran umum untuk belajar, bisa berbeda per sektor & waktu. Bukan nasihat keuangan.")


__all__ = ["render"]
