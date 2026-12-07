"""
QuantPulse · ui_theme.py
========================
Design system tunggal untuk dashboard: token warna, skala tipografi & jarak, serta stylesheet
untuk komponen HTML kustom (kelas `qp-*`) dan widget bawaan Streamlit.

Prinsip
-------
1. Tenang: latar grafit netral, SATU warna aksen (biru) untuk elemen interaktif & status aktif.
2. Warna bermakna: hijau = naik / mendukung, merah = turun / risiko, kuning = perhatian.
   Warna status selalu disertai teks atau simbol (▲ ▼ ✓), tidak pernah warna saja.
3. Hierarki dari ukuran & ketebalan huruf, bukan dari huruf kapital, gradien, atau emoji.
4. Angka rata (tabular) agar kolom harga/persen sejajar.
5. Skala jarak 4 · 8 · 12 · 16 · 24 · 32 px; radius 6 (chip/badge) · 10 (kartu) · 12 (panel).

Komponen (kelas CSS)
--------------------
qp-page-head   judul halaman (eyebrow + h1 + keterangan)
qp-section     judul bagian dalam halaman
qp-cards/card  kartu indikator pasar          qp-stats/stat  grid angka (Trade Plan)
qp-hero(-grid) kartu ringkasan Detail aset     qp-pick        kartu kandidat
qp-badge-*     status (good / crit / warn / neutral / day / swing)
qp-chip        label kecil netral              qp-kv          baris label–nilai
qp-mean        kalimat "Artinya:"              qp-empty       keadaan kosong
qp-check/row   checklist teknikal              qp-cl          checklist IPO
qp-warn-*      peringatan risiko               qp-news-*      kartu berita/mata uang
"""

from __future__ import annotations

from html import escape

import streamlit as st

TOKENS = {
    # Permukaan (grafit netral, sedikit dingin)
    "bg": "#0e1014",
    "sidebar": "#111419",
    "surface": "#161a20",
    "surface_2": "#1d222a",
    "border": "#272d36",
    "grid": "#20252d",
    # Teks — kontras ≥ 7:1 (text), ≥ 4.5:1 (text_2/muted) terhadap surface
    "text": "#e7e9ec",
    "text_2": "#b6bcc6",
    "muted": "#8b93a0",
    # Aksen tunggal
    "accent": "#4b8dfa",
    # Status
    "good": "#1f9d63",
    "good_text": "#4fc68e",
    "warn": "#d9a23a",
    "crit": "#d9484e",
    "crit_text": "#f2777b",
    # Seri chart
    "s_sma20": "#5ab4e5",
    "s_sma50": "#d9a23a",
    "s_ema200": "#b28cf0",
    "s_volsma": "#e2b84f",
    "s_rsi": "#9aa3b0",
}


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    """Judul halaman seragam."""
    st.markdown(
        '<div class="qp-page-head">'
        + (f'<div class="qp-eyebrow">{escape(eyebrow)}</div>' if eyebrow else "")
        + f'<h1>{escape(title)}</h1>'
        + (f'<p>{subtitle}</p>' if subtitle else "")
        + "</div>",
        unsafe_allow_html=True,
    )


_PURPOSE_TAG = {"ok": ("TERUJI", "t-ok"), "no": ("BELUM TERUJI", "t-no"), "info": ("INFO", "t-info")}


def purpose(text: str, status: str = "info") -> None:
    """Baris 'Untuk apa' di atas tiap halaman: tujuan + status uji (ok/no/info). `text` boleh berisi <b>."""
    label, cls = _PURPOSE_TAG.get(status, _PURPOSE_TAG["info"])
    st.markdown(f'<div class="qp-purpose"><span class="qp-tag {cls}">{label}</span>'
                f'<div><b>Untuk apa:</b> {text}</div></div>', unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="qp-section"><h3>{escape(title)}</h3>'
                + (f'<span class="qp-section-sub">{sub}</span>' if sub else "") + "</div>",
                unsafe_allow_html=True)


def inject_css() -> None:
    t = TOKENS
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
  --qp-bg:{t['bg']}; --qp-sidebar:{t['sidebar']}; --qp-surface:{t['surface']}; --qp-surface-2:{t['surface_2']};
  --qp-border:{t['border']}; --qp-grid:{t['grid']};
  --qp-text:{t['text']}; --qp-text-2:{t['text_2']}; --qp-muted:{t['muted']}; --qp-accent:{t['accent']};
  --qp-good:{t['good']}; --qp-good-text:{t['good_text']}; --qp-warn:{t['warn']};
  --qp-crit:{t['crit']}; --qp-crit-text:{t['crit_text']};
  --qp-r-sm:6px; --qp-r-md:10px; --qp-r-lg:12px;
  --qp-good-bg:rgba(31,157,99,.12); --qp-good-bd:rgba(31,157,99,.38);
  --qp-crit-bg:rgba(217,72,78,.12); --qp-crit-bd:rgba(217,72,78,.38);
  --qp-warn-bg:rgba(217,162,58,.11); --qp-warn-bd:rgba(217,162,58,.36);
  --qp-accent-bg:rgba(75,141,250,.12); --qp-accent-bd:rgba(75,141,250,.40);
}}

/* ---------- Dasar ---------- */
html, body, .stApp {{ background:var(--qp-bg) !important; color:var(--qp-text);
  font-family:'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }}
.stApp {{ font-size:14.5px; font-variant-numeric:tabular-nums; }}
.block-container {{ max-width:1320px !important; padding:2rem 2.25rem 3rem !important; }}
h1, h2, h3, h4 {{ color:var(--qp-text); letter-spacing:-0.01em; }}
hr {{ border-color:var(--qp-border) !important; }}
a {{ color:var(--qp-accent); }}
[data-testid="stHeader"] {{ background:transparent; }}
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {{ display:none !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color:var(--qp-muted) !important;
  line-height:1.5; }}

/* ---------- Sidebar & navigasi ---------- */
[data-testid="stSidebar"] {{ background:var(--qp-sidebar); border-right:1px solid var(--qp-border); }}
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{ padding-bottom:4px; }}
[data-testid="stSidebarNav"] {{ padding-top:4px; }}
[data-testid="stNavSectionHeader"] {{ color:var(--qp-muted) !important; font-size:11.5px !important;
  font-weight:600 !important; letter-spacing:.06em; text-transform:uppercase; margin-top:14px; }}
[data-testid="stSidebarNavLink"] {{ border-radius:8px; margin:1px 0; padding:6px 10px; }}
[data-testid="stSidebarNavLink"] span {{ color:var(--qp-text-2); font-weight:500; font-size:14px; }}
[data-testid="stSidebarNavLink"]:hover {{ background:var(--qp-surface-2); }}
[data-testid="stSidebarNavLink"][aria-current="page"] {{ background:var(--qp-accent-bg);
  box-shadow: inset 2px 0 0 var(--qp-accent); }}
[data-testid="stSidebarNavLink"][aria-current="page"] span {{ color:var(--qp-text); font-weight:600; }}
[data-testid="stSidebarNavSeparator"] {{ border-color:var(--qp-border); }}
.qp-side-label {{ color:var(--qp-muted); font-size:11.5px; font-weight:600; letter-spacing:.06em;
  text-transform:uppercase; margin:6px 0 2px; }}
.qp-side-meta {{ color:var(--qp-muted); font-size:12px; margin-top:-4px; }}

/* ---------- Judul halaman & bagian ---------- */
.qp-page-head {{ padding-bottom:14px; margin-bottom:18px; border-bottom:1px solid var(--qp-border); }}
.qp-page-head h1 {{ font-size:1.55rem; font-weight:700; margin:0; padding:0; line-height:1.25; }}
.qp-page-head p {{ color:var(--qp-muted); font-size:.92rem; margin:6px 0 0; line-height:1.5; }}
.qp-eyebrow {{ color:var(--qp-accent); font-size:12px; font-weight:600; margin-bottom:4px; }}
.qp-section {{ display:flex; flex-wrap:wrap; align-items:baseline; column-gap:12px; row-gap:2px;
  margin:28px 0 10px; }}
.qp-section h3 {{ font-size:1.05rem; font-weight:650; margin:0; padding:0; white-space:nowrap; }}
.qp-section .qp-section-sub {{ color:var(--qp-muted); font-size:.85rem; }}

/* ---------- Kartu indikator pasar ---------- */
.qp-cards {{ display:grid; grid-template-columns:repeat(6, minmax(0, 1fr)); gap:12px; margin:4px 0 8px; }}
@media (max-width: 1180px) {{ .qp-cards {{ grid-template-columns:repeat(3, minmax(0, 1fr)); }} }}
.qp-card {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-md);
  padding:12px 14px; display:flex; flex-direction:column; gap:4px; min-width:0; }}
.qp-card-label {{ color:var(--qp-muted); font-size:12.5px; font-weight:500; display:flex;
  justify-content:space-between; gap:8px; align-items:center; }}
.qp-card-value {{ font-size:1.4rem; font-weight:650; letter-spacing:-0.01em; line-height:1.2; }}
.qp-card-sub {{ color:var(--qp-muted); font-size:12.5px; line-height:1.4; margin-top:auto; }}
.qp-card-risk {{ border-left-width:3px !important; }}
.qp-delta-up {{ color:var(--qp-good-text); }}
.qp-delta-down {{ color:var(--qp-crit-text); }}
.qp-delta-flat {{ color:var(--qp-muted); }}
.qp-tag {{ font-size:10.5px; padding:1px 6px; border-radius:4px; border:1px solid var(--qp-border);
  color:var(--qp-muted); font-weight:600; }}
.qp-tag-fallback {{ color:var(--qp-warn); border-color:var(--qp-warn-bd); }}
.qp-tag-proxy {{ color:var(--qp-accent); border-color:var(--qp-accent-bd); }}

/* ---------- Badge & chip ---------- */
.qp-badge {{ display:inline-flex; align-items:center; gap:6px; padding:3px 9px; border-radius:var(--qp-r-sm);
  font-weight:600; font-size:12.5px; border:1px solid; white-space:nowrap; line-height:1.5; }}
.qp-badge-good {{ color:var(--qp-good-text); background:var(--qp-good-bg); border-color:var(--qp-good-bd); }}
.qp-badge-crit {{ color:var(--qp-crit-text); background:var(--qp-crit-bg); border-color:var(--qp-crit-bd); }}
.qp-badge-warn {{ color:var(--qp-warn); background:var(--qp-warn-bg); border-color:var(--qp-warn-bd); }}
.qp-badge-neutral {{ color:var(--qp-text-2); background:var(--qp-surface-2); border-color:var(--qp-border); }}
.qp-badge-day {{ color:var(--qp-warn); background:transparent; border-color:var(--qp-warn-bd); }}
.qp-badge-swing {{ color:var(--qp-accent); background:transparent; border-color:var(--qp-accent-bd); }}
.qp-risk-wrap {{ display:flex; flex-direction:column; gap:10px; }}
.qp-risk-badge {{ font-size:1rem; padding:8px 14px; justify-content:center; }}
.qp-chip {{ font-size:12px; color:var(--qp-text-2); border:1px solid var(--qp-border); padding:2px 8px;
  border-radius:var(--qp-r-sm); background:var(--qp-surface); white-space:nowrap; }}

/* ---------- Detail aset ---------- */
.qp-asset-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:4px 0 14px; }}
.qp-asset-name {{ font-size:1.45rem; font-weight:700; margin-right:4px; }}
.qp-hero {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-lg);
  padding:16px 18px; height:100%; }}
.qp-hero-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(270px, 1fr)); gap:12px;
  align-items:stretch; margin:0 0 16px; }}
.qp-hero-grid .qp-hero {{ display:flex; flex-direction:column; }}
.qp-hero-grid .qp-mean {{ margin-top:auto; }}
.qp-hero-label {{ color:var(--qp-muted); font-size:12.5px; font-weight:600; }}
.qp-hero-number {{ font-size:2.6rem; font-weight:700; line-height:1.05; margin:8px 0 2px; letter-spacing:-0.02em; }}
.qp-hero-number small {{ font-size:1rem; color:var(--qp-muted); font-weight:500; }}
.qp-hero-ipo {{ min-height:262px; }}
.qp-bar {{ width:100%; height:6px; background:var(--qp-surface-2); border-radius:3px; overflow:hidden; margin-top:10px; }}
.qp-bar > div {{ height:100%; border-radius:3px; }}
.qp-kv {{ display:flex; justify-content:space-between; gap:12px; align-items:baseline; color:var(--qp-muted);
  font-size:13px; margin-top:10px; }}
.qp-kv b {{ color:var(--qp-text); font-weight:600; text-align:right; }}
.qp-mean {{ margin-top:12px; padding-top:10px; border-top:1px solid var(--qp-border); color:var(--qp-text-2);
  font-size:13.5px; line-height:1.5; }}
.qp-mean b {{ color:var(--qp-text); }}
.qp-reasons {{ margin:10px 0 0; padding-left:18px; color:var(--qp-text-2); font-size:13px; }}
.qp-reasons li {{ margin-bottom:3px; line-height:1.45; }}
.qp-tip {{ display:inline-grid; place-items:center; width:14px; height:14px; margin-left:5px; border-radius:50%;
  border:1px solid var(--qp-muted); color:var(--qp-muted); font-size:9.5px; font-weight:700; cursor:help;
  vertical-align:middle; line-height:1; font-style:normal; }}
.qp-tip:hover {{ color:var(--qp-accent); border-color:var(--qp-accent); }}

/* ---------- Grid angka ---------- */
.qp-stats {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:12px; margin:4px 0 14px; }}
.qp-stat {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-md);
  padding:12px 14px; display:flex; flex-direction:column; gap:4px; min-width:0; }}
.qp-stat-label {{ color:var(--qp-muted); font-size:12.5px; font-weight:500; }}
.qp-stat-value {{ font-size:1.3rem; font-weight:650; color:var(--qp-text); line-height:1.25; overflow-wrap:anywhere; }}
.qp-stat-sub {{ color:var(--qp-muted); font-size:12px; line-height:1.4; }}
.qp-stat-crit {{ box-shadow:inset 3px 0 0 var(--qp-crit); }}
.qp-stat-crit .qp-stat-value {{ color:var(--qp-crit-text); }}
.qp-stat-good {{ box-shadow:inset 3px 0 0 var(--qp-good); }}
.qp-stat-good .qp-stat-value {{ color:var(--qp-good-text); }}
.qp-stat-muted .qp-stat-value {{ color:var(--qp-muted); font-size:1rem; font-weight:500; }}

/* ---------- Kartu kandidat ---------- */
.qp-pick {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-lg);
  padding:14px 16px; min-height:212px; display:flex; flex-direction:column; gap:6px; margin-bottom:8px; }}
.qp-pick-rank {{ color:var(--qp-muted); font-weight:600; font-size:12px; }}
.qp-pick-name {{ font-size:1.15rem; font-weight:700; }}
.qp-pick-row {{ display:flex; flex-wrap:wrap; gap:6px; align-items:center; }}
.qp-pick-score {{ font-size:1.5rem; font-weight:700; margin-top:auto; padding-top:8px; }}
.qp-pick-score small {{ font-size:12.5px; color:var(--qp-muted); font-weight:500; }}

/* ---------- Checklist teknikal ---------- */
.qp-check {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-lg); padding:4px 16px; }}
.qp-check-title {{ font-weight:600; font-size:14px; padding:12px 0 10px; border-bottom:1px solid var(--qp-border);
  display:flex; justify-content:space-between; }}
.qp-check-title span {{ color:var(--qp-muted); font-weight:500; }}
.qp-row {{ display:grid; grid-template-columns:26px minmax(0,1fr) auto; gap:10px; padding:11px 0;
  border-bottom:1px solid var(--qp-grid); align-items:start; }}
.qp-row:last-child {{ border-bottom:none; }}
.qp-icon {{ width:22px; height:22px; border-radius:6px; display:grid; place-items:center; font-weight:700; font-size:12px; }}
.qp-icon-pass {{ background:var(--qp-good-bg); color:var(--qp-good-text); }}
.qp-icon-fail {{ background:var(--qp-crit-bg); color:var(--qp-crit-text); }}
.qp-icon-na {{ background:var(--qp-surface-2); color:var(--qp-muted); }}
.qp-row-label {{ font-weight:600; font-size:13.5px; }}
.qp-row-value {{ color:var(--qp-text-2); font-size:12.5px; margin-top:2px; }}
.qp-row-detail {{ color:var(--qp-muted); font-size:12px; margin-top:3px; line-height:1.45; }}
.qp-row-points {{ text-align:right; font-size:12.5px; min-width:88px; color:var(--qp-text-2); }}
.qp-mini-bar {{ width:88px; height:4px; background:var(--qp-surface-2); border-radius:2px; margin-top:6px; overflow:hidden; }}
.qp-mini-bar > div {{ height:100%; background:var(--qp-accent); }}

/* ---------- Checklist IPO ---------- */
.qp-cl {{ margin:16px 0 12px; background:var(--qp-surface); border:1px solid var(--qp-border);
  border-radius:var(--qp-r-lg); padding:4px 16px; }}
.qp-cl-title {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap;
  font-weight:600; padding:12px 0 10px; border-bottom:1px solid var(--qp-border); }}
.qp-cl-title span {{ font-weight:400; font-size:12.5px; color:var(--qp-muted); }}
.qp-cl-row {{ display:grid; grid-template-columns:24px minmax(0,1fr) minmax(140px,32%); gap:12px;
  padding:11px 0; border-bottom:1px solid var(--qp-grid); align-items:start; }}
.qp-cl-row:last-child {{ border-bottom:none; }}
.qp-cl-icon {{ font-size:14px; line-height:1.4; }}
.qp-cl-label {{ font-weight:600; font-size:13.5px; line-height:1.4; }}
.qp-cl-note {{ color:var(--qp-muted); font-size:12.5px; line-height:1.5; margin-top:3px; }}
.qp-cl-value {{ text-align:right; font-weight:600; font-size:13.5px; line-height:1.4; }}

/* ---------- Berita, peringatan ---------- */
.qp-news-card {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-md);
  padding:12px 14px; height:100%; min-height:146px; }}
.qp-news-head {{ display:flex; justify-content:space-between; align-items:center; gap:8px; }}
.qp-news-ccy {{ font-size:1.15rem; font-weight:700; }}
.qp-news-prob {{ font-size:1.35rem; font-weight:650; margin-top:8px; }}
.qp-news-prob small {{ font-size:12px; color:var(--qp-muted); font-weight:500; }}
.qp-news-meta {{ color:var(--qp-muted); font-size:12.5px; margin-top:6px; line-height:1.5; }}
.qp-news-meta b {{ color:var(--qp-text); font-weight:600; }}
.qp-news-inline {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-md);
  padding:12px 16px; margin:10px 0 4px; display:flex; flex-wrap:wrap; gap:12px; align-items:center;
  color:var(--qp-text-2); font-size:13.5px; }}
.qp-warn {{ border:1px solid var(--qp-border); border-radius:var(--qp-r-md); padding:10px 14px; margin-bottom:8px;
  background:var(--qp-surface); box-shadow:inset 3px 0 0 var(--qp-muted); }}
.qp-warn-title {{ font-weight:600; font-size:13.5px; }}
.qp-warn-msg {{ color:var(--qp-text-2); font-size:13px; margin-top:3px; line-height:1.45; }}
.qp-warn-CRITICAL {{ box-shadow:inset 3px 0 0 var(--qp-crit); }}
.qp-warn-CRITICAL .qp-warn-title {{ color:var(--qp-crit-text); }}
.qp-warn-HIGH {{ box-shadow:inset 3px 0 0 var(--qp-warn); }}
.qp-warn-HIGH .qp-warn-title {{ color:var(--qp-warn); }}
.qp-warn-INFO {{ box-shadow:inset 3px 0 0 var(--qp-accent); }}

/* ---------- Lain-lain ---------- */
.qp-summary {{ color:var(--qp-muted); font-size:13.5px; line-height:1.55; margin:2px 0 10px; }}
.qp-summary b {{ color:var(--qp-text); }}
.qp-purpose {{ display:flex; gap:10px; align-items:flex-start; background:var(--qp-surface); border:1px solid var(--qp-border);
  border-left:3px solid var(--qp-accent); border-radius:var(--qp-r-md); padding:9px 13px; margin:0 0 14px;
  font-size:13.5px; line-height:1.5; color:var(--qp-muted); }}
.qp-purpose b {{ color:var(--qp-text); }}
.qp-tag {{ flex:none; font-size:11px; font-weight:700; letter-spacing:.03em; padding:2px 8px; border-radius:99px;
  margin-top:1px; white-space:nowrap; }}
.qp-tag.t-ok {{ color:var(--qp-good-text); background:var(--qp-good-bg); border:1px solid var(--qp-good-bd); }}
.qp-tag.t-no {{ color:var(--qp-warn); background:var(--qp-warn-bg); border:1px solid var(--qp-warn-bd); }}
.qp-tag.t-info {{ color:var(--qp-accent); background:var(--qp-accent-bg); border:1px solid var(--qp-accent-bd); }}
.qp-top-head {{ display:flex; align-items:center; gap:10px; margin:6px 0 2px; }}
.qp-top-head h3 {{ margin:0; font-size:1.05rem; }}
.qp-pick-why {{ font-size:12.5px; color:var(--qp-muted); line-height:1.45; margin-top:6px; }}
.qp-empty {{ background:var(--qp-surface); border:1px dashed var(--qp-border); border-radius:var(--qp-r-lg);
  padding:28px; text-align:center; color:var(--qp-muted); line-height:1.6; }}
.qp-footer {{ color:var(--qp-muted); font-size:12px; margin-top:40px; padding-top:14px;
  border-top:1px solid var(--qp-border); }}

/* ---------- Widget bawaan ---------- */
[data-testid="stWidgetLabel"] p {{ font-size:13px !important; color:var(--qp-text-2) !important; font-weight:500; }}
.stButton > button, .stFormSubmitButton > button, [data-testid="stPageLink"] a {{ border-radius:8px;
  font-weight:600; }}
.stButton > button[kind="secondary"] {{ background:var(--qp-surface); border-color:var(--qp-border); }}
.stButton > button[kind="secondary"]:hover {{ border-color:var(--qp-accent); color:var(--qp-text); }}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] {{ color:#fff; }}
[data-testid="stTabs"] [role="tablist"] {{ gap:22px; border-bottom:1px solid var(--qp-border); }}
[data-testid="stTab"] p {{ font-size:14px !important; font-weight:600 !important; color:var(--qp-muted); }}
[data-testid="stTab"][aria-selected="true"] p {{ color:var(--qp-text); }}
[data-testid="stDataFrame"] {{ border:1px solid var(--qp-border); border-radius:var(--qp-r-md); margin:4px 0 10px; }}
[data-testid="stExpander"] details {{ background:var(--qp-surface); border:1px solid var(--qp-border);
  border-radius:var(--qp-r-md); }}
[data-testid="stExpander"] summary p {{ font-weight:500; font-size:14px; }}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover {{ background:transparent; color:var(--qp-text); }}
[data-testid="stMetricLabel"] p {{ color:var(--qp-muted) !important; }}
div[data-testid="stForm"] {{ border:none; padding:0; }}
[data-testid="stAlert"] {{ border-radius:var(--qp-r-md); }}


/* ---------- Mode rilis (sekitar jam rilis berita) ---------- */
.qp-rel {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-md);
  padding:12px 16px; margin-bottom:10px; box-shadow:inset 3px 0 0 var(--qp-muted); }}
.qp-rel-pre {{ box-shadow:inset 3px 0 0 var(--qp-warn); }}
.qp-rel-post {{ box-shadow:inset 3px 0 0 var(--qp-accent); }}
.qp-rel-when {{ color:var(--qp-muted); font-size:12px; font-weight:600; margin-bottom:4px; }}
.qp-rel-pre .qp-rel-when {{ color:var(--qp-warn); }}
.qp-rel-post .qp-rel-when {{ color:var(--qp-accent); }}
.qp-rel-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-size:14.5px; }}
.qp-rel-head b {{ margin-right:4px; }}
.qp-rel-note {{ color:var(--qp-text-2); font-size:13px; margin:10px 0 6px; }}
.qp-rel-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:8px 24px; margin-top:8px; }}
.qp-rel-one {{ grid-template-columns:minmax(0, 520px); }}
.qp-rel-sub {{ font-size:12.5px; font-weight:600; color:var(--qp-text); margin-bottom:2px; }}
.qp-rel-row {{ display:grid; grid-template-columns:76px 72px 1fr; gap:8px; font-size:13px; padding:4px 0;
  border-bottom:1px solid var(--qp-grid); align-items:baseline; }}
.qp-rel-row:last-child {{ border-bottom:none; }}
.qp-rel-rowhead {{ color:var(--qp-muted); font-size:11.5px; padding-top:2px; }}
.qp-rel-stat {{ color:var(--qp-muted); text-align:right; }}
.qp-rel-foot {{ color:var(--qp-muted); font-size:12.5px; margin-top:8px; }}
.qp-rel-foot b {{ color:var(--qp-text); }}

/* Laporan analisa saham (Analisa & bandingkan) */
.qp-rep-head {{ display:flex; gap:16px; align-items:center; flex-wrap:wrap; margin-bottom:6px; }}
.qp-rep-grade {{ width:58px; height:58px; border-radius:var(--qp-r-md); display:flex; align-items:center;
  justify-content:center; font-size:30px; font-weight:700; border:1px solid var(--qp-border); flex:none; }}
.qp-rep-title {{ font-size:1.25rem; font-weight:650; color:var(--qp-text); }}
.qp-rep-sub {{ color:var(--qp-muted); font-size:13px; }}
.qp-rep-tags {{ display:flex; gap:6px; flex-wrap:wrap; margin:6px 0 2px; }}
.qp-rep-grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:10px; margin:10px 0; }}
.qp-rep-card {{ background:var(--qp-surface); border:1px solid var(--qp-border); border-radius:var(--qp-r-md);
  padding:11px 14px; }}
.qp-rep-card b {{ display:block; font-size:13.5px; margin-bottom:3px; }}
.qp-rep-card span {{ color:var(--qp-text-2); font-size:13px; line-height:1.45; }}
.qp-rep-good {{ box-shadow:inset 3px 0 0 var(--qp-good); }}
.qp-rep-good b {{ color:var(--qp-good-text); }}
.qp-rep-risk {{ box-shadow:inset 3px 0 0 var(--qp-warn); }}
.qp-rep-risk b {{ color:var(--qp-warn); }}
.qp-rep-info {{ box-shadow:inset 3px 0 0 var(--qp-accent); }}
.qp-rep-info b {{ color:var(--qp-text); }}
.qp-rep-verdict {{ border:1px solid var(--qp-border); border-radius:var(--qp-r-md); padding:12px 16px;
  background:var(--qp-surface); margin-top:4px; font-size:13.5px; color:var(--qp-text-2); line-height:1.55; }}
.qp-rep-verdict .v {{ font-weight:700; font-size:15px; letter-spacing:.02em; }}
@media (max-width: 760px) {{ .qp-rep-grid {{ grid-template-columns:1fr; }} }}
.qp-step {{ border:1px solid var(--qp-border); border-radius:var(--qp-r-lg, 12px); background:var(--qp-surface);
  margin:12px 0; overflow:hidden; --qp-step-c:var(--qp-accent); }}
.qp-step-good {{ --qp-step-c:var(--qp-good); }} .qp-step-warn {{ --qp-step-c:var(--qp-warn); }}
.qp-step-crit {{ --qp-step-c:var(--qp-crit); }} .qp-step-info {{ --qp-step-c:var(--qp-accent); }}
.qp-step-neutral {{ --qp-step-c:var(--qp-muted); }}
.qp-step-head {{ display:flex; gap:14px; align-items:center; padding:12px 16px; border-bottom:1px solid var(--qp-border); }}
.qp-step-num {{ width:38px; height:38px; flex:none; border-radius:9px; display:flex; align-items:center;
  justify-content:center; font-weight:700; font-size:17px; color:var(--qp-step-c);
  background:color-mix(in srgb, var(--qp-step-c) 16%, transparent); }}
.qp-step-title {{ flex:1; min-width:0; }}
.qp-step-title b {{ display:block; color:var(--qp-text); font-size:15px; }}
.qp-step-title span {{ color:var(--qp-muted); font-size:12.5px; }}
.qp-step-score {{ text-align:right; display:flex; align-items:baseline; gap:8px; flex-wrap:wrap; justify-content:flex-end; }}
.qp-step-score b {{ font-size:22px; color:var(--qp-text); }}
.qp-step-score small {{ color:var(--qp-muted); font-size:12px; }}
.qp-step-body {{ padding:10px 16px 14px; }}
.qp-step-q {{ display:flex; gap:10px; align-items:flex-start; padding:8px 12px; margin:6px 0; border-radius:8px;
  background:var(--qp-bg); font-size:13.5px; color:var(--qp-text-2); line-height:1.45; }}
.qp-step-q b {{ color:var(--qp-text); }}
.qp-step-n {{ color:var(--qp-step-c); font-size:16px; line-height:1.2; }}
.qp-step-q > div {{ flex:1; }}
.qp-step-ic {{ font-weight:700; }}
.qp-ans-good .qp-step-ic {{ color:var(--qp-good-text); }} .qp-ans-bad .qp-step-ic {{ color:var(--qp-crit-text); }}
.qp-ans-missing .qp-step-ic {{ color:var(--qp-warn); }} .qp-ans-neutral .qp-step-ic {{ color:var(--qp-muted); }}
.qp-step-note {{ color:var(--qp-muted); font-size:12.5px; margin-top:8px; }}
.qp-step-note ul {{ margin:4px 0 0 18px; padding:0; color:var(--qp-text-2); }}
.qp-step-links {{ font-size:12.5px; margin-top:6px; }}
.qp-step-links a {{ color:var(--qp-accent); text-decoration:none; }}
.qp-risk-table {{ width:100%; border-collapse:collapse; font-size:13px; margin:-4px 0 12px; }}
.qp-risk-table th {{ text-align:left; color:var(--qp-muted); font-weight:600; font-size:11.5px; letter-spacing:.05em;
  text-transform:uppercase; padding:8px 10px; border-bottom:1px solid var(--qp-border); }}
.qp-risk-table td {{ padding:9px 10px; border-bottom:1px solid var(--qp-border); color:var(--qp-text-2); vertical-align:top; }}
.qp-risk-table td b {{ color:var(--qp-text); }}
.qp-wbar {{ display:grid; grid-template-columns:150px 1fr 60px; gap:12px; align-items:center; font-size:13px;
  color:var(--qp-text-2); margin:6px 0; }}
.qp-wbar b {{ text-align:right; font-variant-numeric:tabular-nums; color:var(--qp-text); }}
.qp-wbar-track {{ height:8px; border-radius:4px; background:var(--qp-bg); overflow:hidden; }}
.qp-wbar-fill {{ height:100%; border-radius:4px; background:var(--qp-step-c); }}
.qp-checks {{ margin-top:6px; display:flex; gap:14px; flex-wrap:wrap; font-size:13px; }}
.qp-verdict-good {{ box-shadow:inset 3px 0 0 var(--qp-good); }}
.qp-verdict-warn {{ box-shadow:inset 3px 0 0 var(--qp-warn); }}
.qp-verdict-crit {{ box-shadow:inset 3px 0 0 var(--qp-crit); }}
@media (max-width: 760px) {{ .qp-step-head {{ flex-wrap:wrap; }} .qp-wbar {{ grid-template-columns:100px 1fr 48px; }}
  .qp-risk-table {{ display:block; overflow-x:auto; }} }}
.qp-news-card .qp-kv {{ font-size:12.5px; margin-top:7px; }}
.qp-news-card {{ margin-bottom:10px; height:auto; }}
.qp-news-card .qp-kv b {{ font-weight:600; max-width:68%; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

/* ---------- Layar sempit ---------- */
@media (max-width: 760px) {{
  .block-container {{ padding:3.6rem 1rem 2.5rem !important; }}
  .qp-page-head h1 {{ font-size:1.3rem; }}
  .qp-cards, .qp-stats {{ grid-template-columns:repeat(2, minmax(0, 1fr)); gap:10px; }}
  .qp-card-value {{ font-size:1.2rem; }}
  .qp-stat-value {{ font-size:1.1rem; }}
  .qp-section {{ margin:22px 0 8px; }}
  .qp-section .qp-section-sub {{ flex-basis:100%; }}
  .qp-hero-number {{ font-size:2.2rem; }}
  .qp-pick {{ min-height:0; }}
  .qp-cl-row {{ grid-template-columns:22px minmax(0,1fr); }}
  .qp-cl-value {{ grid-column:2; text-align:left; }}
  .qp-rel-row {{ grid-template-columns:70px 64px 1fr; }}
}}
</style>
""", unsafe_allow_html=True)
