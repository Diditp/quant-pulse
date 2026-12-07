# QuantPulse

Swing screener ±20 hari bursa untuk **Saham IDX & Crypto**, dibangun di atas **Skor Kekuatan** — model peringkat
yang lolos uji out-of-sample — ditambah konteks: fundamental, katalis BEI, berita & tren berita, kalender ekonomi,
bank sentral, dan Forex News Radar. Aplikasi web lokal berbasis Streamlit dengan tema gelap modern yang ramah dibaca.

> Bukan nasihat keuangan. Semua angka historis adalah hasil uji di data lampau dan bisa tidak berulang.

**Isi:** [Mulai cepat](#mulai-cepat) · [Pemakaian harian](#pemakaian-harian) · [Arsitektur](#arsitektur) ·
[Sumber data & cache](#sumber-data--cache) · [Model & pengujian](#model--pengujian) · [Antarmuka](#antarmuka) ·
[Konfigurasi](#konfigurasi) · [CLI](#cli--uji-modul) · [Perawatan](#perawatan) · [Deploy](#deploy) ·
[Pemecahan masalah](#pemecahan-masalah) · [Batasan](#batasan)

---

## Mulai cepat

Kebutuhan: **Python 3.12 – 3.13** (pandas-ta ≥ 0.4 butuh ≥ 3.12; numba 0.61 belum mendukung 3.14), koneksi internet.

```bash
python -m venv venv
venv\Scripts\activate            # Windows   ·   source venv/bin/activate  (macOS/Linux)
pip install -r requirements.txt
python -m streamlit run app.py    # buka http://localhost:8501
```

- Pakai `python -m streamlit` (bukan `streamlit.exe`): lebih aman di Windows yang memakai Smart App Control /
  kebijakan aplikasi kantor.
- Run pertama menganalisis ±42 aset preset dan menghitung Skor Kekuatan ±104 saham IDX + 76 koin (±1–3 menit);
  setelah itu dari cache. Tombol **⟳ Refresh** (kanan atas) membersihkan seluruh cache.
- Cek akses sumber data dari jaringan Anda (sekali saja):
  ```bash
  python idx_client.py
  python market_news.py
  python fundamental_engine.py BBCA.JK
  python cb_engine.py
  ```
- Model Skor Kekuatan tersimpan di `.qp_cache/score_v2.json`. Bila belum ada, latih dulu (lihat [Perawatan](#perawatan)).

## Pemakaian harian

Panduan lengkap ada di dokumen **Panduan Pemakaian QuantPulse**. Ringkasnya — swing, timeframe **1d**, pegang
**20 hari bursa**:

1. Menu **Screener** → *Saham IDX* (atau *Crypto*), sudah urut Skor Kekuatan. Ambil 10 teratas berstatus
   **✅ Kandidat**; lewati **⚠️ Hindari (Q1)**. Saham IDX bertanda `<EMA200` boleh, dengan lot ±½.
2. Coret: maks. 2 per sektor, katalis 🔁 Buyback / ⚠️ UMA, harga 2 lot melebihi jatah per saham.
3. Ambil 3–6 teratas → **langsung beli** di open sesi 1 (crypto setelah 07:00 WIB). Tidak perlu menunggu setup.
4. **Trade Plan** (Deep-Dive): **SL = harga beli − 1,5×ATR (Saham IDX) / 3×ATR (Crypto, ukuran separuh)**, **tanpa take profit**, jual di hari ke-20 atau saat kena SL.
5. Ukuran: rugi bila kena SL ±1% modal per saham (maks. 2%); crypto separuh ukuran saham.

**Satu keputusan di semua halaman** (`decision.py`): status ✅ Kandidat / ⬜ Bukan prioritas / ⚠️ Hindari selalu dari
Skor Kekuatan (data harian 1d) — sama di Peringkat cepat, Detail aset, Analisa & bandingkan, dan Watchlist.
Konfluensi = pemecah seri di antara ✅ Kandidat ("konf. tinggi/rendah" vs median kandidat di Peringkat cepat;
lolos uji awal, konfirmasi Jan 2027). Analisa 6 langkah = **grade alasan A–E** + daftar risiko (bobot belum teruji),
tidak mengubah keputusan. Kartu Keputusan menampilkan **peluang historis** kuintilnya (mis. "historis 58% kali
mengalahkan rata-rata saham lain dalam 20 hari") — hitung sekali dengan `python score_model.py CALIBRATE`
(bobot model tidak berubah; ikut terhitung otomatis saat latih ulang).

Konteks (tidak mengubah skor): menu **Berita**, **Saham IDX → Fundamental** (value investing),
**Live chart** di Detail aset. Forex tidak punya Skor Kekuatan — hanya konteks & rencana klasik *belum teruji*.

---

## Arsitektur

### Lapisan

```mermaid
flowchart TB
  subgraph SRC["Sumber data publik"]
    YF[Yahoo Finance]
    CX[Exchange crypto via ccxt<br/>+ data.binance.vision]
    BEI[BEI / IDX<br/>pengumuman, ringkasan saham]
    GN[Google News RSS]
    FF[ForexFactory calendar]
    CB[Bank sentral & NY Fed<br/>ECB · BoE · BoC · RBA · SNB · BI]
    MS[alternative.me · CoinGecko<br/>CFTC · Myfxbook]
  end
  subgraph DATA["Lapisan data & klien — cache + fallback"]
    TE[technical_engine<br/>OHLCV + indikator]
    MSF[macro_sentiment_fetcher]
    IC[idx_client] --> CAT[catalyst_engine]
    IC --> FL[idx_flow]
    CF[crypto_flow]
    FE[fundamental_engine]
    MN[market_news] --> NT[news_trends]
    FNE[forex_news_engine]
    CBE[cb_engine]
  end
  subgraph MODEL["Model & riset — walk-forward, out-of-sample"]
    SM[score_model<br/>Skor Kekuatan]
    TL[timing_lab · regime_lab · edge_lab]
    BT[backtest_engine · setup_engine · exit_lab]
  end
  APP[app.py<br/>Streamlit UI · 3–4 menu]
  YF --> TE
  YF --> FE
  YF --> CBE
  CX --> TE
  CX --> CF
  BEI --> IC
  GN --> MN
  FF --> FNE
  FF --> CBE
  CB --> CBE
  MS --> MSF
  TE --> SM
  TE --> BT
  FL --> SM
  CF --> SM
  SM --> TL
  TE --> APP
  MSF --> APP
  CAT --> APP
  FE --> APP
  NT --> APP
  FNE --> APP
  CBE --> APP
  SM --> APP
  TL --> APP
  BT --> APP
```

Prinsip desain:

- **Satu-satunya pemilih yang teruji adalah Skor Kekuatan.** Modul lain adalah konteks atau riset; tidak ada yang
  diam-diam mengubah skor. Data baru hanya boleh masuk ke model bila terbukti menaikkan hasil out-of-sample.
- **Tanpa lookahead.** Fitur dihitung dari data s.d. hari *t*; entry di open *t+1*; analisis memakai candle yang
  sudah tutup (`drop_incomplete_bar`). Hanya chart live yang menampilkan candle berjalan.
- **Kriteria lolos ditetapkan sebelum tes.** Universe dan ambang vonis ditulis di kode sebelum hasil dilihat.
- **Gagal dengan anggun.** Fetcher tidak me-raise ke UI: fallback ke cache disk / nilai netral, dengan status
  (`LIVE` · `CACHE` · `FALLBACK` · `UNAVAILABLE`) yang ditampilkan di layar.
- **Modul berdiri sendiri.** Setiap modul punya CLI `python <modul>.py` untuk uji akses tanpa membuka UI.

### Peta modul

| Modul | Lapisan | Tanggung jawab |
|---|---|---|
| `app.py` | UI | Dashboard Streamlit: header, kartu kondisi pasar, 4 tab, Deep-Dive, chart Plotly, cache UI |
| `technical_engine.py` | Data / analisis | OHLCV (yfinance/ccxt), indikator (pandas-ta), S/R pivot, Skor Setup lama, style classifier, Trade Plan, `load_ohlcv_live` |
| `macro_sentiment_fetcher.py` | Data | DXY, USD/IDR, VIX, BTC.D, Fear & Greed, funding/LS ratio, COT, retail sentiment; `ttl_cache`, `normalize_ticker` |
| `score_model.py` | Model | **Skor Kekuatan**: 16 fitur ter-ranking → regresi logistik L2 (numpy), walk-forward, rank IC, `LiveV2` |
| `timing_lab.py` | Riset | Uji timing masuk & stop loss untuk saham Q5 (vs langsung beli / tanpa SL) |
| `ipo_engine.py` | Data | IPO saham IDX: crawl e-IPO (daftar + detail: harga, jumlah saham, % publik, underwriter, jadwal, waran, prospektus) → `.qp_cache/ipo/ipo_db.json`; kinerja sesudah listing dari Yahoo (hari 1, ARA beruntun, hari 5/20); checklist & statistik riwayat per underwriter/ukuran/harga (belum teruji); prospektus ringkas IPO berjalan dibaca otomatis (pypdf): penggunaan dana (utang/modal kerja/ekspansi), laba bersih, PER/PBV pada harga IPO; PDF hasil scan tidak terbaca. Cache PDF `.qp_cache/ipo/pdf/`. CLI `python ipo_engine.py` |
| `regime_lab.py` | Riset | Uji pegang kas saat pasar buruk (indeks < SMA200, turun tajam, rupiah melemah) & hindari/tunda beli menjelang FOMC / RDG BI |
| `backtest_engine.py` | Riset / data | Backtest Skor Setup lama, kalibrasi hit-rate, universe preset/diperluas/besar, `load_history` |
| `setup_engine.py` | Riset | Regime ADX + setup Trend Pullback / Breakout / Range Reversal |
| `exit_lab.py` | Riset | Optimasi aturan exit per setup |
| `catalyst_engine.py` | Data / riset | Katalis Keterbukaan Informasi BEI (10 jenis) + event study |
| `idx_client.py` | Data | Klien BEI bersama: rate limit, cookie warm-up, retry 429, circuit breaker, profil impersonasi |
| `idx_flow.py` | Data | Histori net foreign flow IDX + fitur |
| `crypto_flow.py` | Data | Histori funding rate perpetual (multi-exchange + arsip Binance) + fitur |
| `fundamental_engine.py` | Data | P/E, PBV, ROE, DER, dividen (Yahoo `.info`), konversi lap. USD, preset value |
| `market_news.py` | Data | Berita Google News RSS per kategori & per ticker, penanda ⚠️ kata kunci |
| `news_trends.py` | Analisis | Tren tema/sektor/saham 7 hari vs minggu lalu, nada judul, pemetaan tema → saham |
| `forex_news_engine.py` | Data / analisis | Kalender ekonomi → bias mata uang → arah pair (Forex News Radar) |
| `learn_content.py` · `learn_page.py` | Belajar | Menu **Alat & info → Belajar**: istilah saham (PER, PBV, EPS, ROE, DER, FCF, EV/EBITDA…), per sektor (bank: NIM, CASA, CoF, LDR, NPL, coverage, CoC, BOPO, CAR; batu bara; tambang logam; properti; konsumer; telko), crypto (MC/FDV, unlock, funding, OI, long/short, leverage, BTC.D, stablecoin, TVL), forex & emas (pip/lot, margin, suku bunga, DXY, COT, ritel, rilis data, risk-on/off), makro. Tiap istilah: arti, rumus, cara baca, keterkaitan, jebakan, di QuantPulse. Plus alur analisa, peta keterkaitan (Graphviz), kalkulator (valuasi, bank, crypto, forex) & contoh data asli |
| `fin_report.py` | Data | Laporan keuangan resmi kuartalan dari BEI: daftar laporan (`GetFinancialReport`, periode tw1/tw2/tw3/audit) → file Excel XBRL (sheet 1000000 info & sektor resmi IDX-IC; sheet x2xxxxx neraca, x3xxxxx laba rugi, x5xxxxx arus kas; kunci = label Inggris; satuan dari "Level of rounding") → angka kunci, per kuartal (selisih YTD), ROE disetahunkan, arus kas ÷ laba, DER/FCF, bank: CASA, LDR, NIM perkiraan, cost of credit, CKPN ÷ kredit. Cache `.qp_cache/fin/<KODE>.json`. Panel "Laporan keuangan resmi BEI" di Analisa (angka resmi juga dipakai Langkah 4 Fundamental + tabel pembanding sesektor). `python fin_report.py SHOW BBCA` · `PROBE` |
| `edge_lab.py` | Lab | Konfirmasi horizon pegang Skor Kekuatan (Swing 20 hari vs Hold menengah 60 hari, IDX & Crypto) untuk pemeliharaan Jan 2027. Uji pertama 21 Nov 2026: crypto 60 hari lolos (Q5 di atas median 63% vs Q1 41%), IDX 60 hari belum; 5 hari, 120 hari, laba-naik IDX (PEAD) dan carry/tren forex gugur lalu dihapus. Hasil tampil di Lab & baris "Cocok untuk" di kartu Keputusan. Store `.qp_cache/edge_lab.json` |
| `research.py` | Data | Riset jangka panjang per pasar (info, **belum teruji**, tidak mengubah Keputusan). Saham: dilusi dari jumlah saham di laporan BEI, riwayat & rasio dividen (Yahoo + EPS BEI), PER/PBV di tabel pembanding sesektor. Crypto: panel "Bedah koin" — valuasi vs koin sekategori (CoinGecko), fees & revenue 30 hari (DefiLlama), catatan nilai token. Forex: "Rapor ekonomi" — suku bunga, inflasi (OECD; cadangan ECB), suku bunga riil & selisihnya per pair. Diambil lewat tombol, cache `.qp_cache/research/`. `python research.py PROBE` · `COIN UNI` · `CPI` · `DIV BBCA` |
| `gold_cme.py` | Data | Panel emas gaya CME di laporan XAUUSD (info, **belum teruji**): COT Managed Money emas dari CFTC (otomatis, cadangan Legacy), basis futures GC − harga XAUUSD MetaTrader (diisi manual), level opsi QuikStrike yang ditempel manual → 4 strike terbesar, max pain, rasio Put/Call, dikonversi ke harga MT & digambar di chart XAUUSD (≤ 3 hari). Situs CME tidak diambil otomatis (anti-bot & ketentuan penggunaan). `.qp_cache/research/gold_levels.json` · `python gold_cme.py PROBE` |
| `radar.py` | Riset | **Radar watchlist** (menu Saham IDX → Radar saham kecil & Crypto → Radar crypto; info, belum teruji, bukan rekomendasi beli): saham kecil IDX di luar 104 saham besar (ringkasan perdagangan BEI → likuid ≥ Rp1 M/hari, harga > Rp50, market cap Rp0,1–5 T → jarak dari puncak 3 tahun, Skor Kekuatan on-demand, aksi korporasi 90 hari) dan crypto CoinGecko 500 teratas (tanpa stablecoin/wrapped, market cap ≥ US$50 jt, volume ≥ 1% MC → fees DefiLlama & tren, jarak ATH, FDV÷MC). Pilih baris → Analisa. `python radar.py PROBE | IDX | CRYPTO` |
| `insider_feed.py` | Data | Transaksi insider IDX otomatis: baca PDF "Laporan Kepemilikan" BEI (formulir KSEI AKSes, POJK 4/2024) → nama, jabatan/pengendali, beli/jual/lainnya, repo, jumlah, harga, tanggal, tujuan. Restrukturisasi/hibah/ESOP/repo = bukan transaksi pasar; institusi/kustodian ≥5% = info saja. Cache per PDF `.qp_cache/insider/parsed.json`. `python insider_feed.py PROBE [kode]` (unduh contoh) · `TEST` (uji parser) |
| `decision.py` | Keputusan | **Satu sumber keputusan**: `decide()` (Skor Kekuatan → status, konfluensi → pemecah seri, peluang historis kuintil), `reconcile()` (kalimat keputusan vs grade alasan), `grade_of()`. Dipakai `app.assess()` di semua halaman |
| `confluence.py` | Analisa | Konfluensi 4 pilar per aset (faktor, status, arti, tanda uji) |
| `confluence_lab.py` | Uji | Uji historis konfluensi: A mandiri (IC), B nilai tambah di ✅ Kandidat, R aturan "lewati konfluensi < 40", C pilar pasar · `python confluence_lab.py IDX|CRYPTO` → `.qp_cache/confluence_lab.json` (tampil di menu Lab) |
| `position_sizing.py` | Alat | Kalkulator lot saham IDX / crypto / forex & emas berbasis risiko |
| `stock_report.py` | Riset | Bagian **Analisa & bandingkan** di halaman Saham IDX: kerangka 6 langkah (insider 25 · katalis 25 · institusi/asing 20 · fundamental 20 · risiko 10; **mulai 1 Jan 2027: insider 10 · katalis 25 · institusi/asing 20 · fundamental 30 · risiko 15** karena uji insider 2026 tidak terbukti → nilai 0–100 ditampilkan sebagai **grade alasan A–E**: ≥75 akumulasi, 45–74 watchlist), tabel perbandingan, peta sektor, catatan transaksi insider (`.qp_cache/insider_notes.json`) & watchlist (`.qp_cache/watchlist.json`). Timing tetap dari Skor Kekuatan (teruji); bobot kerangka = penilaian, belum teruji |
| `market_report.py` | Riset | Kerangka 6 langkah untuk **Crypto** (derivatif 25 · aliran dana & whale 20 · katalis 25 · kondisi koin 20 · risiko 10; timing = Skor Kekuatan crypto) dan **Forex swing** (COT 25 · bank sentral 25 · DXY & risiko 20 · retail kontrarian 20 · risiko 10; arah beli/jual dipilih otomatis; belum teruji). Forex juga punya tab **Main cepat** (banner rilis, teruji di jam pertama) |
| `crypto_onchain.py` | Data/Uji | Aliran dana & whale crypto gratis: akun top / open interest / taker Binance futures (disimpan harian ke `.qp_cache/onchain/`), Coinbase premium, suplai stablecoin (DefiLlama), suplai beredar & FDV (CoinGecko), catatan jadwal unlock (`.qp_cache/unlock_notes.json`). `python crypto_onchain.py PROBE` cek sumber · `TEST` uji premium & stablecoin → `.qp_cache/onchain_lab.json` (tampil di Lab) · `SNAPSHOT BTC ETH …` simpan manual |
| `ui_theme.py` | UI | Design system: token warna, tipografi, jarak, CSS komponen `qp-*`, `page_header()` |
| `assets/` | UI | Logo sidebar (`logo.svg`, `mark.svg`) |
| `actuals_feed.py` | Data | Angka **aktual** kalender dari Investing.com (feed ForexFactory tidak memuatnya); dicocokkan per mata uang + jam ±10 menit + nama, disimpan di `.qp_cache/actuals_store.json` |
| `cb_engine.py` | Data / analisis | Suku bunga 9 bank sentral, rapat berikutnya, konsensus, peluang Fed dari ZQ futures |

### Alur Skor Kekuatan

```
load_history (1d, harga ter-adjust)
  → compute_features   16 fitur kausal + target return 20 hari (entry open t+1)
  → build_panel        ranking antar aset per tanggal ke [-0,5; 0,5]
  → walk_forward       latih ulang tiap 63 hari, purge 20 hari
  → evaluasi OOS       rank IC, CI 90%, 5 periode, kuintil Q1–Q5
  → LOLOS?             simpan model (.qp_cache/score_v2.json)
live: live_v2_scores → peringkat hari bursa terakhir → Skor Kekuatan · Peringkat · Status di UI
```

## Sumber data & cache

| Data | Sumber | Cache |
|---|---|---|
| Harga saham IDX, forex, indeks, komoditas | Yahoo Finance (`yfinance`) | memori 2–5 menit; Streamlit 3–15 menit |
| Harga crypto | ccxt: Binance → Bybit → OKX → Gate (exchange yang tak terjangkau dilewati 30 menit) | memori |
| Katalis IDX | BEI Keterbukaan Informasi via `idx_client` | `.qp_cache/idx_ann/` · 6 jam |
| Foreign flow IDX | BEI Ringkasan Saham | `.qp_cache/idx_flow/` (per bulan) |
| Funding rate crypto | Gate / BingX / … + data.binance.vision | `.qp_cache/funding/` |
| Fundamental | Yahoo `.info` | `.qp_cache/fundamentals.json` · harian |
| Berita & tren | Google News RSS (`when:`, `after:/before:`) | memori 15/30 menit + `.qp_cache/news/` |
| Kalender ekonomi | ForexFactory | `.qp_cache/ff_calendar.json` · 30 menit |
| Bank sentral | NY Fed, ECB, BoE, BoC, RBA, SNB, bi.go.id, ZQ futures | `.qp_cache/cb_rates.json` |
| Histori harian (Skor Kekuatan, lab riset) | Yahoo / ccxt | `.qp_cache/hist/` — unduh penuh sekali, lalu hanya ±1 bulan terakhir per aset; penuh lagi bila > 7 hari atau harga lama berubah (dividen/split). Segar 1 jam; **⟳ Refresh** memaksa update. `QP_HIST_CACHE=0` mematikan |
| Model & hasil riset | lokal | `score_v2.json`, `timing_lab.json`, `regime_lab.json`, `edge_lab.json`, `confluence_lab.json`, `catalyst_study.json` |

**Kecepatan buka.** Pembukaan pertama setelah instal / hapus cache ±1–3 menit (unduh histori ±180 aset). Berikutnya:
histori dari cache disk (hanya update kecil), hasil screener dibagi antar-tab browser selama 15 menit, dan menu **Saham IDX** (Fundamental, IPO) & **Berita**
baru dimuat saat dibuka (butuh Streamlit ≥ 1.55; versi lama memuat semua tab).

Folder `.qp_cache/` aman dihapus — kecuali `score_v2.json` (model terlatih) bila tidak ingin melatih ulang.

## Model & pengujian

| Uji | Hasil | Dipakai sebagai |
|---|---|---|
| **Skor Kekuatan IDX** (104 saham, OOS Agu 2023 – Sep 2026) | **LOLOS** — rank IC +0,072 (CI +0,015…+0,129), 5/5 periode, Q5 +0,8% vs rata-rata per 20 hari | Pemilih utama |
| **Skor Kekuatan Crypto** (76 koin) | **LOLOS** — IC +0,086, 5/5; return kemungkinan terlalu tinggi (survivorship) | Pemilih utama, ukuran separuh |
| **Timing Lab IDX** (733 putaran) | Menunggu Pullback/Breakout/dekat support tidak lebih baik → **langsung beli**. SL 1,5×ATR: 5% putaran terburuk −13,8% → −7,8%, biaya ±0,5%/putaran | Trade Plan |
| **Timing Lab Crypto** (732 putaran) | Sama: langsung beli; SL 1,5×ATR −27,3% → −16,2%; SL di bawah low 20 hari merugikan | Trade Plan |
| **Timing Lab Tes 3 · SL vs keunggulan Q5** (22 Okt 2026) | IDX: keunggulan Q5 vs acak +0,98% tanpa SL; 1,5×ATR +0,71% (73%, MENJAGA + MELINDUNGI; 5% terburuk −15,5% → −7,9%) → **1,5×ATR**. Crypto: keunggulan +7,4% tetapi CI memuat 0 (3/5 periode) → cadangan **3×ATR, lot kecil** | Trade Plan (`plan_stop_atr_swing` 1,5 · `plan_stop_atr_crypto` 3,0) |
| **Event study katalis IDX** | Buyback **negatif** (−2,1% vs saham lain, n=176); lainnya tidak signifikan | Aturan coret Buyback |
| Foreign flow / funding rate sebagai fitur | Tidak menambah IC | Tidak dipakai |
| **Skor Setup lama** (SOP teknikal + makro 50/50) | AUC ≈ 0,50 (setara acak) | Hanya Mode Riset & Forex |
| **Regime Lab** (kas saat pasar buruk; hindari/tunda beli menjelang FOMC & RDG BI) | Run pertama 22 Okt 2026: IDX — tidak ada aturan yang lebih baik dari sekadar memperkecil posisi (tanggal RDG BI tidak lengkap); Crypto — "kas bila BTC turun ≥10%/20 hari" sempat LEBIH BAIK (+0,49%), tapi uji ulang 22 Nov 2026 TIDAK BEDA (−1,03%) | Gugur — tidak dipakai |
| **Setup Lab · Pantul Support** (momentum pullback ke atas dari support terdekat) | Run 1 (22 Okt 2026): IDX A0–C TIDAK TERBUKTI (menang ±26%; saham acak −0,87%, Q5 −0,83%/putaran); Crypto (12 koin) A/D2 positif tapi CI memuat 0. EMA200: IDX +0,76% (4/5, tidak terbukti), Crypto ≈ 0 | Ditutup (run 2 juga tidak terbukti) — alat bantu chart saja; `setup_lab.py` diarsipkan |
| **Edge Lab · horizon pegang** (21 Nov 2026) | IDX: 20 hari LOLOS; 5 hari lolos tapi rugi setelah biaya; 60/120 hari belum terbukti. Crypto: 20 hari LOLOS; **60 hari LOLOS** (Q5 di atas median 62,8% vs Q1 40,9%, 5/5); 5 hari lemah; 120 hari hanya "lebih sedikit turun" | Baris "Cocok untuk" di kartu Keputusan; crypto 60 hari = "uji pertama" sampai dikonfirmasi |
| Laba naik setelah laporan BEI (PEAD, 2.521 laporan) · carry/tren forex (153 bulan) | Tidak terbukti / rugi | Dihapus dari kode |
| **Batch Nov 2026** (Edge Lab): insider membeli (115 kejadian), keluar saat skor jatuh ke Q1–Q2, crypto 4 jam | Insider −0,03% vs saham lain/20 hari (tidak terbukti); exit TIDAK BEDA (IDX +0,08, crypto CI memuat 0); crypto 4 jam rugi setelah biaya | Bobot insider di grade alasan turun ke 10 mulai Jan 2027; lainnya tidak dipakai. Uji ulang insider ±Des 2027 (data 2 tahun) |
| **Batch menu Des 2026** (Edge Lab `MENU`) | Radar saham kecil ≥50% dari puncak: AR −0,49%/20 hari, di atas median 46% (264 saham, 37 tanggal) → TIDAK TERBUKTI; COT hedge fund → emas 20 hari: selisih +0,36% (CI −0,37..0,99, paruh pertama negatif) → TIDAK TERBUKTI; fees naik crypto ≥ 20%/30 hari: AR −0,2%/20 hari, di atas median 48,7% (55 koin, 56 tanggal; 47 kandidat tidak di Binance spot) → TIDAK TERBUKTI | Tag 📉 saham kecil & 💰 fees naik tetap tampil tapi 0 poin riset; Panel emas tetap info. Jangan diuji ulang dengan ambang lain |
| **Batch NEXT Des 2026** (Edge Lab `NEXT`) | 🌏 asing akumulasi (5/7 hari, ≥5%): AR +0,25%/20 hari, di atas median 50,3% (346 saham, 26 tanggal, CI95 memuat 0) → TIDAK TERBUKTI; Q5 "naik + volume ramai" vs Q5 lain: IDX +1,9% (CI −0,14..4,12, 3/5 periode) → TIDAK TERBUKTI, crypto −9,1% → TIDAK TERBUKTI; "naik + volume sepi" tidak lebih buruk (IDX −0,05, crypto +0,63) | Baris volume & asing tetap tampil sebagai fakta (tanpa kata "jebakan"/"pembeli sungguhan"), 0 poin riset. Jangan diuji ulang dengan ambang lain |
| **Squeeze crypto Des 2026** (Edge Lab `SQUEEZE`) | Funding ≤ −0,03%/8 jam + OI 7 hari ≥ +20% (71 koin, 2024–2026, 71 sinyal): 5 hari AR −1,82%, di atas median 26,8% (CI −4,7..1,4) → TIDAK TERBUKTI; 20 hari (info) AR −5,0%, CI −8,8..−0,9 (cenderung tertinggal) | Tag menjadi "🧨 short berjejal (uji: tidak terbukti)", 0 poin. Konfirmasi arah tertinggal di 2021-12…2023-12 (`SQUEEZE-OOS`, pra-registrasi): 76 sinyal, 20 hari AR **+3,83%** (CI −1,81..10,57) → TIDAK TERBUKTI. Arah tidak konsisten antar periode → tetap 0 poin, bukan ⚠️ |
| **Rangkaian data forex Des 2026** (`news_lab.py SEQUENCE`) | Rilis searah arah gabungan rilis mata uang yang sama 14 hari sebelumnya vs berlawanan (1.695 reaksi jam pertama, 2024-01 – 2026-11, hampir semua USD): searah 65,9% vs berlawanan 67,3% vs tanpa konteks 65,8% arah benar; selisih −1,4 poin (CI −12,2..9,4) → TIDAK TERBUKTI | Data sebelumnya sudah masuk perkiraan ekonom; keyakinan tetap dari besar kejutan & jumlah data searah di jam yang sama. Hasil tampil di Main berita (info) |
| **Kejutan sebelum rilis Des 2026** (`news_lab.py SURPRISE`) | 4.066 rilis 2008–2026. S1 kejutan bulan lalu → sekarang searah 51,8% (CI 49,8–53,8) → TIDAK TERBUKTI. S2 data pendahulu (ADP→NFP, PPI→CPI, Core PPI→Core CPI) 55,1% (CI 50,0–60,5) → TIDAK TERBUKTI (PPI→CPI sendiri 67%, n 79 — sub-analisis, tidak dipakai). S3 siklus Fed (FRED DFEDTARU/DFEDTAR; NFP, ADP, pengangguran, klaim): dalam 180 hari sesudah Fed naik, data LEBIH LEMAH dari perkiraan hanya 40,1% (n 414) vs 48,0% lainnya → selisih −7,9 (CI −13,1..−2,3) = arah berlawanan dari hipotesis → TIDAK TERBUKTI. Hanya ±2 siklus kenaikan (2015–18, 2022–23) → arah sebaliknya juga belum layak dipakai | Sebelum rilis tetap 50/50; per-event yang "signifikan" (klaim +, PPI/upah berbalik) adalah 12 perbandingan sekaligus → tidak dipakai |
| **Tren pair Des 2026** (`news_lab.py NEXT` → TREND) | Rilis searah tren mata uang 28 hari vs berlawanan tren (1.693 reaksi jam pertama): searah 65,5% vs berlawanan 67,3% arah benar; selisih −1,8 poin (CI −10,3..6,7) → TIDAK TERBUKTI | Tren sebelum rilis tidak mengubah keyakinan; tidak dipakai |
| **"Sell the news" FOMC Des 2026** (`news_lab.py FED`) | 133 keputusan Fed (federalreserve.gov, 2011–2026); 44 dengan yield 2 tahun bergerak ≥ 0,15 poin dalam 20 hari sebelumnya: USD berbalik 47,7% (CI 34,1–61,4) sampai +2 hari, korelasi −0,01 → TIDAK TERBUKTI | Arah USD sesudah FOMC tidak bisa ditebak dari kenaikan/penurunan yang sudah "dihargai"; tidak dipakai |
| **Submenu Des 2026** (Edge Lab `SUBMENU`) | **SMALLQ** Skor Kekuatan dilatih & diuji di 204 saham kecil likuid: LOLOS, IC 0,048 (CI 0,004..0,091), 5/5 periode, Q5 +2,59%/20 hari, net biaya 0,8% +1,79%, di atas median 53,5% vs Q1 46,9% → **LAYAK (uji pertama)**. TVL naik (16 token): AR −0,09%, di atas median 44% → TIDAK TERBUKTI. Momentum crypto ≥ 30%/30 hari (88 koin): AR +0,62%, di atas median 45,5% → TIDAK TERBUKTI; ≥ 80% di bawah puncak (info): 47,9% → tidak terbukti | Model saham kecil disimpan sebagai `IDXS|1d` (jalankan `edge_lab.py SMALLQ` sekali lagi untuk menyimpan) → radar saham kecil memakai tag "📈 Skor Kekuatan Q5 saham kecil (teruji)" +1 poin; konfirmasi ulang Jan 2027. Tag TVL/momentum/ATH crypto → 0 poin. Catatan: universe = saham yang masih tercatat (bias penyintas) |
| Fundamental, berita, tren berita | Tidak bisa diuji (snapshot / tanpa arsip) | Konteks saja |

Metodologi: walk-forward, latih ulang 63 hari, purge = horizon; CI 90% = yang lebih lebar dari block bootstrap
(blok 2×horizon) dan interval-t atas 5 periode; biaya transaksi IDX 0,40% · Crypto 0,20% per posisi.
Uji data acak: Skor Kekuatan salah-lolos ±2,5%; Timing Lab 0 vonis "LEBIH BAIK" palsu dari 120 uji.

- **Skor Kekuatan LOLOS** = IC ≥ 0,03, batas bawah CI > 0, ≥ 4/5 periode positif, Q5 > Q1. Model > 120 hari → peringatan latih ulang.
- **Timing Lab**: LEBIH BAIK = selisih > 0, CI bawah > 0, ≥ 4/5 periode; LEBIH BURUK / MERUGIKAN = CI atas < 0;
  MELINDUNGI (SL) = rata-rata tidak terbukti berubah tetapi 5% putaran terburuk membaik ≥ 1 poin.
- **Timing Lab · Tes 3 (SL vs keunggulan Q5)**: keunggulan = Q5 − semua saham di tanggal yang sama dengan SL yang sama.
  MENJAGA = sisa keunggulan ≥ 50% dari tanpa SL dan CI 90% bawah > 0; MELINDUNGI = 5% putaran terburuk membaik ≥ 1 poin.
  Pilihan SL = ATR paling ketat (1,5× → 2× → 3×) yang MENJAGA + MELINDUNGI; bila tidak ada → 3×ATR dengan lot kecil.
- **Regime Lab**: pembanding = strategi sekarang (Q5, SL 1,5×ATR, jual hari ke-20). Aturan kas/skip baru LEBIH BAIK / MELINDUNGI bila
  juga mengalahkan melewatkan putaran acak (geser melingkar, persentil 95) dengan porsi yang sama. Ambang ditetapkan sebelum tes: IHSG < SMA200,
  IHSG −5% / 20 hari (BTC −10%), USD/IDR +2% / 20 hari, event FOMC/RDG BI dalam 3 hari bursa ke depan.
  Tanggal FOMC dari federalreserve.gov (2022–2026), tanggal RDG BI dari tabel BI-Rate bi.go.id.
- **Setup Lab**: sinyal = low menyentuh support swing terdekat (pivot 3 bar, terkonfirmasi, 60 bar; zona −3%…+2%), candle
  hijau, close > support; volume ≥ 1,5× SMA20. Beli open besok, SL support − 0,5×ATR, jual hari ke-20. LOLOS = lebih baik
  dari aset acak di tanggal yang sama DAN dari strategi Q5 (CI bawah > 0, ≥ 4/5 periode); SETARA STRATEGI = hanya mengalahkan
  acak. Putaran ke-2: F = SL support − 1,5×ATR · G = + pasar sehat (IHSG/BTC > SMA50 & tidak anjlok 20 hari) ·
  H = + support kuat (≥2 sentuhan ±2% atau berimpit SMA50/EMA200). Cek EMA200: Q5 di atas vs di bawah, CI bootstrap dua
  arah (saham × blok tanggal). Uji data acak: 1 LOLOS palsu dari 210 uji.
- **Event study**: entry open hari berikutnya, return vs rata-rata saham lain, CI bootstrap per saham & per bulan, ≥ 30 event.

## Antarmuka

Navigasi di **sidebar kiri** (di HP: tombol » di kiri atas). Tiap menu adalah halaman sendiri — hanya halaman yang
dibuka yang dimuat. Di bawah menu: **Timeframe** (berlaku di semua halaman), **Refresh data**, Panduan singkat, Lanjutan
(Mode Riset, Skor Setup minimum, dll.).

Menu dikelompokkan **per pasar, lalu per tujuan**. Setiap halaman dibuka dengan baris **"Untuk apa:"** plus label
status: **TERUJI** (lolos uji walk-forward / event), **BELUM TERUJI** (info & penyaring), **INFO** (alat).
Halaman pemilih juga punya kartu **"N terkuat"** di atas tabel, berlabel status yang sama: Swing teruji IDX/crypto
(maks. 3, saringan teruji), Main berita (3 pair paling andal saat rilis), Swing konteks forex (3 skor 6 langkah),
Investasi / fundamental (5 lolos filter + Skor Kekuatan), Radar saham kecil & crypto (5 poin riset = tag positif − ⚠️).
Radar saham kecil menambah **🚪 jejak backdoor** (≥2 dari 5 di pengumuman BEI 180 hari: pengendali baru, tender offer,
tambah modal, ubah kegiatan usaha/nama/pengurus, inbreng) dan **📰 ramai diberitakan** (≥5 berita Google News 30 hari).
Radar crypto memakai katalis khas crypto: **🏦 TVL naik** (DefiLlama, ≥ +15% 7 hari, TVL ≥ US$10 jt), **🧨 short
berjejal** (uji Des 2026, dua periode: squeeze tidak terbukti, arah tidak konsisten; 0 poin; funding ≤ −0,03%/8 jam + open interest naik ≥ 20% 7 hari, futures Gate.io — Binance/Bybit diblokir ISP),
**📰 ramai diberitakan** dan **⚠️ long berjejal** (funding ≥ +0,05% + OI naik). Jadwal unlock tidak dipakai (DefiLlama
emissions berbayar); risikonya diwakili ⚠️ FDV ≥ 2× MC.
Cek sumber: `python radar.py PROBE`.
**Konfirmasi volume** (`decision.volume_confirm`; uji VOLCONF Des 2026: TIDAK terbukti, ditampilkan sebagai fakta) tampil di semua kartu terkuat saham &
crypto dan di tabel radar: gerak 5 hari (IDX ±3%, crypto ±5%) vs rasio volume 5 hari ÷ 20 hari sebelumnya —
naik + volume ≥ 1,5× · naik + volume < 0,8× · turun + volume ramai; plus volume hari hijau ÷ hari merah (10 hari). Di radar: naik + volume (ramai/sepi) 0 poin; turun + volume ramai −1 (belum diuji tersendiri). Crypto memakai candle
harian spot Gate.io (candle hari berjalan dibuang). Forex tidak memakai volume (tidak ada volume terpusat).
**Bukti & sumber**: di bawah setiap kartu terkuat ada panel 🔎 berisi arti tiap tanda, angka pendukung, **pengumuman
resmi BEI yang menjadi bukti** (aksi korporasi / jejak backdoor, dengan link), berita (judul, sumber, waktu, link, tanda ⚠️
penting) dan link sumber lain (profil BEI, CoinGecko, DefiLlama, futures Gate.io, Google News). Di kartu pilihan teruji &
fundamental, berita diambil saat toggle "Tampilkan bukti, berita & sumber" dinyalakan. Ringkasan isi artikel tidak dibuat
otomatis (butuh layanan AI).
**🌏 Asing akumulasi** (`idx_flow.foreign_accumulation`; uji FOREIGN Des 2026: TIDAK terbukti → 0 poin): 7 hari bursa terakhir,
asing beli bersih ≥ 5 hari DAN total ≥ 5% nilai transaksi 7 hari (data BEI Ringkasan Saham); kebalikannya ⚠️ asing
distribusi. Gabungan semua akun asing (tidak per broker). Tampil di radar saham kecil (🌏 0 poin, ⚠️ distribusi −1; kolom "Asing 7h"),
kartu Swing teruji IDX & fundamental, panel bukti (tabel harian beli/jual/bersih) dan Detail aset → Katalis. Angka
dikunci untuk uji event di batch berikutnya.

| Menu | Untuk apa | Status |
|---|---|---|
| **Ringkasan** | Titik mulai harian: kondisi global · Mode rilis · **Pilihan terkuat** (hanya saringan teruji) · arah tiap pasar | Teruji |
| **Watchlist** | Skor saat disimpan vs sekarang · syarat naik kelas | Info |
| **Detail aset** | Satu kode apa pun: konfluensi 4 pilar · chart · katalis · rencana & lot | Info |
| **Saham IDX → ⚡ Swing teruji** | Saham besar, swing ±20 hari bursa: Analisa & bandingkan 6 langkah · Skor Kekuatan Q5 · peringkat cepat · peta sektor | Teruji |
| **Saham IDX → 🏦 Investasi / fundamental** | Penyaring value bulanan–tahunan (laba, utang, PER/PBV vs sektor, dividen) | Belum teruji |
| **Saham IDX → 🎯 Radar saham kecil** | Watchlist calon multibagger di luar 104 saham besar — untuk riset lanjut, bukan daftar beli | Belum teruji |
| **Saham IDX → 🚀 IPO** | e-IPO BEI · checklist · riwayat IPO | Belum teruji |
| **Crypto → ⚡ Swing & hold 60 hari** | Koin besar, swing ±20 hari / hold ±60 hari (uji pertama) · Skor Kekuatan | Teruji |
| **Crypto → 🧬 Bedah koin** | Fundamental jangka panjang: valuasi vs sekategori, fees DefiLlama, FDV/unlock (ketik beberapa kode) | Belum teruji |
| **Crypto → 🎯 Radar crypto** | Watchlist koin di luar daftar utama: fees naik, momentum, jauh dari ATH, risiko FDV | Belum teruji |
| **Forex & emas → 📰 Main berita** | Masuk cepat sesudah rilis (jam pertama): banner rilis · uji per pair · tabel keyakinan | Teruji |
| **Forex & emas → 🌊 Swing konteks** | COT · bank sentral · DXY & risiko · retail → 6 langkah per pair | Belum teruji |
| **Forex & emas → 🥇 Panel emas CME** | COT hedge fund emas (CFTC) · basis futures vs MT · level opsi tempelan (digambar di chart XAUUSD) | Belum teruji |
| **Alat** | Kalkulator lot · Kalender & bank sentral · Berita · Belajar | Info |
| **Lab** | Hanya bila "Tampilkan menu Lab" di sidebar aktif: latih ulang & uji model |

**Konfluensi** (`confluence.py`): porsi faktor berarah yang mendukung arah yang dinilai (Saham IDX & Crypto: beli; Forex: arah teknikal terkuat). 75+ "Searah kuat", 60–74 "Cukup searah", 41–59 "Campuran". Alat belajar & pemeriksaan — **belum teruji sebagai sinyal**; untuk memilih tetap pakai Skor Kekuatan.

**Design system** (`ui_theme.py`): latar grafit netral, satu warna aksen biru, hijau/merah hanya untuk naik/turun (selalu
dengan teks/simbol), hierarki dari ukuran huruf (bukan huruf kapital/emoji), angka tabular, jarak 4·8·12·16·24·32 px,
radius 6/10/12 px. Warna widget bawaan di `.streamlit/config.toml` mengikuti token yang sama.

Status (Saham IDX & Crypto): ✅ Kandidat (Q4/Q5) · ⬜ Bukan prioritas (Q2/Q3) · ⚠️ Hindari (Q1); `<EMA200` = keterangan
(IDX, harga di bawah EMA200 → lot lebih kecil). Long saja: Trade Plan IDX/Crypto selalu LONG.

## Konfigurasi

| Variabel lingkungan | Default | Fungsi |
|---|---|---|
| `QP_CACHE_DIR` | `./.qp_cache` | Lokasi cache & model |
| `QP_LOG_LEVEL` | `WARNING` | Level log modul |
| `QP_HTTP_TIMEOUT` | `8` | Timeout HTTP (detik) data makro |
| `QP_IDX_INTERVAL` | `1.2` | Jeda antar request BEI (detik) |
| `QP_IDX_IMPERSONATE` | `chrome` | Profil impersonasi curl_cffi untuk BEI |
| `MYFXBOOK_EMAIL` / `MYFXBOOK_PASSWORD` | — | Opsional: retail sentiment forex live |

Parameter strategi di kode: `EngineConfig.plan_stop_atr_swing = 1.5` dan `swing_hold_days = 20`
(`technical_engine.py`), `DEFAULT_COST_PCT` (`backtest_engine.py`), `LARGE_UNIVERSE` (universe model),
`FOMC_DECISION_DATES` (`cb_engine.py`), `THEMES` / `ALIASES` (`news_trends.py`), `PRESETS` (`fundamental_engine.py`).

## CLI — uji modul

```bash
python technical_engine.py ANTM.JK 1d        # analisis satu aset
python macro_sentiment_fetcher.py            # snapshot makro
python score_model.py IDX100                 # latih & uji Skor Kekuatan IDX (104 saham); koin 76: lewat menu Lab (Universe Besar)
python score_model.py CALIBRATE IDX CRYPTO   # peluang historis per kuintil untuk kartu Keputusan (bobot model tidak berubah)
python edge_lab.py HORIZON IDX CRYPTO         # horizon pegang 20 vs 60 hari (konfirmasi Jan 2027)
python edge_lab.py INSIDER-DATA / INSIDER     # direksi/komisaris membeli → event study (batch Jan 2027)
python edge_lab.py EXIT IDX CRYPTO            # keluar lebih cepat bila skor jatuh ke Q1–Q2 (batch Jan 2027)
python edge_lab.py INTRADAY                   # Skor Kekuatan crypto candle 4 jam, pegang ±1–2 hari (batch Jan 2027)
python edge_lab.py MENU                       # batch menu Des 2026: COT→emas, radar crypto fees naik, radar saham kecil ≥50% dari puncak
python edge_lab.py NEXT                       # batch berikutnya: 🌏 asing akumulasi (CI95) + konfirmasi volume Q5 (IDX & crypto)
python edge_lab.py SQUEEZE                    # 🧨 short squeeze crypto: funding ≤ −0,03% & OI +20% → 5 hari (arsip futures data.binance.vision)
python edge_lab.py SQUEEZE-OOS                # konfirmasi 'short berjejal → tertinggal 20 hari' di 2021-12…2023-12 (data belum dipakai); terbukti → tag ⚠️
python edge_lab.py SUBMENU                    # Skor Kekuatan di saham kecil (SMALLQ) + 🏦 TVL naik (TVL) + 🔥 momentum 30 hari crypto (CRYPTOMOM)
python news_lab.py SEQUENCE                   # rangkaian data: rilis searah data 14 hari sebelumnya (mata uang sama) lebih sering benar di jam pertama?
python news_lab.py NEXT                       # tren pair 4 minggu vs arah rilis (TREND) + 'sell the news' FOMC dari yield 2 tahun FRED (FED)
python news_lab.py SURPRISE                   # kejutan bisa ditebak sebelum rilis? (kejutan bulan lalu, ADP→NFP & PPI→CPI, siklus kenaikan Fed)
python research.py PROBE                     # cek sumber riset (CoinGecko, DefiLlama, OECD, dividen Yahoo)
python gold_cme.py PROBE                     # COT emas (CFTC) & harga futures GC
python confluence_lab.py IDX                 # Konfluensi Lab (atau CRYPTO)
python crypto_onchain.py TEST                # uji Coinbase premium & stablecoin (atau PROBE / SNAPSHOT)
python timing_lab.py IDX                     # Timing Lab (atau CRYPTO)
python regime_lab.py IDX                     # Regime Lab: kondisi pasar & kalender (atau CRYPTO)
python backtest_engine.py IDX 1d             # backtest Skor Setup lama
python catalyst_engine.py BBCA.JK 90         # katalis 90 hari
python catalyst_engine.py STUDY              # event study katalis
python idx_client.py                         # diagnosa akses BEI
python idx_flow.py 10 BBCA                   # foreign flow 10 hari
python crypto_flow.py DIAG                   # exchange funding rate yang bisa diakses
python fundamental_engine.py BBCA.JK ADRO.JK # data fundamental
python market_news.py [BBRI.JK]              # berita pasar / per ticker
python news_trends.py                        # tren tema & saham
python forex_news_engine.py                  # kalender & bias mata uang
python actuals_feed.py                       # cek pencocokan angka aktual (Investing.com)
python news_lab.py RUN / XAU / PAIRS         # uji historis radar berita (Forex & emas) → .qp_cache/news_lab_pairs.json
python news_lab.py CONFIDENCE                # keyakinan sesudah rilis: besar kejutan & data searah → banner rilis
python cb_engine.py                          # bank sentral + peluang Fed
```

## Perawatan

Semua perintah dijalankan dari folder proyek dengan Python venv: `venv\Scripts\python.exe <file>.py …`
(perintah `python` biasa memakai Python sistem → "No module named numpy").

### Aturan main (berlaku sampai ada keputusan pemeliharaan)

- **Aturan beli dibekukan sampai pemeliharaan Januari 2027.** Hasil lab di luar jadwal hanya dicatat, tidak langsung dipakai.
- Ide baru dikumpulkan dan diuji **sekali** per pemeliharaan, **maksimal 2–3 ide**; syarat lolos ditulis sebelum uji.
- Syarat tidak dilonggarkan setelah melihat hasil ("hampir lolos" = tidak lolos).
- Ide yang gugur dihapus dari kode dan dicatat di tabel *Model & pengujian* agar tidak diuji ulang.
- Hasil pertama yang lolos diberi label "uji pertama" sampai lolos lagi di pemeliharaan berikutnya.

### Checklist pemeliharaan Januari 2027

Urutan disarankan (±1–2 jam, sebagian besar menunggu unduhan):

| # | Langkah | Perintah / tempat | Yang dicek & tindakan |
|---|---|---|---|
| 1 | Latih ulang Skor Kekuatan IDX | `score_model.py IDX100` atau menu **Lab model** → Saham IDX · Universe **Besar** → Latih & uji | Harus **LOLOS** (IC ≥ 0,03, CI bawah > 0, ≥ 4/5 periode). Tidak lolos → kolom skor otomatis disembunyikan; jangan mengubah fitur untuk "memaksa" lolos |
| 2 | Latih ulang Skor Kekuatan Crypto | Menu **Lab model** → Crypto · Universe **Besar (76)** | Sama seperti no. 1. Kalibrasi peluang Q1–Q5 ikut tersimpan otomatis |
| 3 | Kalibrasi (hanya bila no. 1–2 dilewati) | `score_model.py CALIBRATE IDX CRYPTO` | Angka "Peluang Q5" di kartu Keputusan diperbarui; bobot model tidak berubah |
| 4 | Timing Lab | `timing_lab.py IDX` lalu `CRYPTO` | Pilihan SL (IDX 1,5×ATR, crypto 3×ATR). Bila berubah → ubah `plan_stop_atr_swing` / `plan_stop_atr_crypto` di `technical_engine.py` |
| 5 | Regime Lab | `regime_lab.py IDX` lalu `CRYPTO` | Saat ini tidak ada aturan kas yang dipakai. Hanya dipakai bila LEBIH BAIK di dua pemeliharaan berturut-turut |
| 6 | Konfluensi Lab | `confluence_lab.py IDX` lalu `CRYPTO` | Bila uji B (pemecah seri) lolos lagi → aturan "di antara ✅ Kandidat, pilih konfluensi ≥ median kandidat" boleh diwajibkan (ubah teks di `decision.py`) |
| 7 | Edge Lab (horizon + batch ide baru) | `edge_lab.py HORIZON IDX CRYPTO`, `INSIDER-DATA` lalu `INSIDER`, `EXIT IDX CRYPTO`, `INTRADAY` | Ide baru: insider membeli (lolos → boleh jadi poin di Langkah Insider), keluar saat skor jatuh (LEBIH BAIK/MELINDUNGI → aturan jual di Rencana), crypto 4 jam (LAYAK → gaya "Cepat" crypto di `STYLE_FIT`). Hasil pertama yang lolos = "uji pertama". Crypto 60 hari masih LAYAK → hapus kata "uji pertama" di `STYLE_FIT` (`decision.py`). Gugur → hapus baris "Hold menengah 60 hari" dari `STYLE_FIT`. IDX 60 hari baru boleh ditambah bila LAYAK di dua pemeliharaan Tambahan Des 2026: `edge_lab.py SMALLQ` (model saham kecil `IDXS`, uji pertama — LAYAK lagi → tetap dipakai & disimpan ulang; gugur → hapus kunci `IDXS\|1d` dari `.qp_cache/score_v2.json`, radar kembali ke model saham besar). |
| 8 | Aliran dana crypto | `crypto_onchain.py TEST` | Coinbase premium (bobot ½ sekarang): lolos → bobot penuh; gugur lagi → info saja. Jangan campur sumber data (kolom `src_gate` / `src_okx`) |
| 9 | Perbarui angka di tampilan | `decision.py` (`STYLE_FIT`), tabel *Model & pengujian* di README, Panduan Pemakaian | Angka peluang (mis. 56% vs 44%) disalin dari hasil terbaru |
| 10 | Jadwal tahun baru | `FOMC_DECISION_DATES` di `cb_engine.py` | Tambahkan tanggal FOMC tahun berikutnya dari federalreserve.gov |

Setelah selesai: ⟳ Refresh atau restart aplikasi, lalu cek satu saham dan satu koin di menu Analisa (kartu Keputusan + "Cocok untuk").

### Rutin

| Kapan | Apa |
|---|---|
| Tiap ±3 bulan (Apr / Jul / Okt / Jan) | Pemeliharaan seperti checklist di atas, minimal langkah 1–3. Model > 120 hari memunculkan peringatan latih ulang |
| Setelah musim laporan (akhir Apr, Agu, Okt, Mar) | Di Analisa saham tekan **Ambil dari BEI** untuk laporan terbaru (Langkah 4 & pembanding sesektor memakai cache `.qp_cache/fin`) |
| Bila suku bunga bank sentral kosong | `cb_engine.py` untuk melihat sumber yang gagal. BI-Rate bisa diisi manual di panel Bank Sentral. RBA punya cadangan halaman cash rate (diperbaiki 22 Nov 2026) |
| Bila akses BEI bermasalah (HTTP 429) | `idx_client.py`; tunggu 2–10 menit |
| Bila tren berita salah tangkap | Sesuaikan `THEMES` / `ALIASES` di `news_trends.py` |
| Setelah update kode | ⟳ Refresh, atau restart `python -m streamlit run app.py` |

### File yang perlu dicadangkan

`.qp_cache/score_v2.json` (model & kalibrasi), `edge_lab.json`, `watchlist.json`, `insider_notes.json`, `research/coin_notes.json`, folder
`onchain/` (data harian whale/OI — tidak bisa diambil ulang) dan `fin/` (laporan BEI — bisa diunduh ulang, ±2 jam).
Sisa isi `.qp_cache` boleh dihapus; akan dibuat ulang.

## Deploy

- **Disarankan:** jalankan di PC sendiri, akses dari HP lewat **Tailscale**
  (`python -m streamlit run app.py --server.address 0.0.0.0`). Jaringan & cache sama dengan yang sudah diuji.
- **Alternatif:** VPS Jakarta/Singapura + Docker + reverse proxy berpassword. Akses BEI/exchange bisa berbeda dari
  jaringan rumah — jalankan semua CLI diagnosa di server.
- Tidak disarankan: Streamlit Community Cloud (IP bersama sering diblokir BEI/exchange; cache tidak persisten).

## Pemecahan masalah

| Gejala | Langkah |
|---|---|
| Katalis `?` / HTTP 429 dari BEI | `python idx_client.py`; tunggu 2–10 menit (breaker); naikkan `QP_IDX_INTERVAL` |
| Kolom Skor Kekuatan hilang | Belum ada model LOLOS → latih (Perawatan); cek `.qp_cache/score_v2.json` |
| Crypto gagal dimuat | `python crypto_flow.py DIAG`; beberapa exchange diblokir ISP — app memakai yang bisa |
| Berita kosong | `python market_news.py`; app menampilkan salinan terakhir bila feed gagal |
| Angka fundamental aneh | Saham IDX → Fundamental → ⟳ Ambil ulang; emiten "Lap. USD" dikonversi kurs — tetap cek laporan resmi |
| Peluang Fed kosong | `python cb_engine.py` (butuh NY Fed + harga ZQ futures) |
| `streamlit.exe` diblokir ("Application Control policy") | Jalankan lewat Python: `python -m streamlit run app.py`. Bila tetap diblokir (laptop kantor), minta IT mengizinkan Python/venv di folder proyek |
| Tampilan lama setelah update | ⟳ Refresh atau restart `python -m streamlit run app.py` |

## Batasan

- Keunggulan Skor Kekuatan **kecil** (±53% peluang mengalahkan pasar per saham); baru terasa bila banyak posisi,
  tersebar, disiplin stop loss, dan rutin.
- Hasilnya relatif terhadap pasar: saat pasar turun, saham Q5 bisa ikut turun.
- Saham IDX dari Yahoo tertunda ±10–15 menit; chart live hanya untuk melihat.
- Fundamental, berita, dan tren berita tidak bisa diuji historis dengan data gratis — konteks, bukan sinyal.
- Hasil crypto kemungkinan terlalu bagus (koin mati tidak ada di data; periode uji cenderung naik).
