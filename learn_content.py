"""
learn_content.py — materi bagian "Belajar" (data murni, tanpa Streamlit).

Tiap istilah: arti sederhana, rumus, cara baca, KETERKAITAN dengan istilah lain, jebakan umum, dan di mana dipakai
di QuantPulse (teruji / belum teruji). Patokan angka = kisaran umum untuk belajar, bukan aturan beli.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Term:
    key: str
    name: str
    short: str                      # arti 1 kalimat
    formula: str = ""
    read: str = ""                  # cara membaca / patokan umum
    links: str = ""                 # keterkaitan dengan istilah lain
    trap: str = ""                  # jebakan umum
    app: str = ""                   # di QuantPulse
    tags: Tuple[str, ...] = field(default_factory=tuple)
    level: int = 2                  # 1 = wajib tahu · 2 = penting · 3 = tambahan


# =============================================================================
# SAHAM — DASAR (berlaku untuk hampir semua emiten)
# =============================================================================
STOCK_BASICS: List[Term] = [
    Term("eps", "EPS — laba per saham", "Bagian laba bersih untuk tiap lembar saham.",
         "EPS = Laba bersih (milik induk, 12 bulan) ÷ Jumlah saham beredar",
         "Yang penting trennya: EPS naik konsisten tiap tahun lebih bernilai daripada EPS besar tapi naik-turun.",
         "EPS adalah 'E' di PER. EPS naik → PER turun pada harga yang sama (saham jadi lebih murah). "
         "EPS = ROE × nilai buku per saham.",
         "Laba sekali (jual aset, selisih kurs) membuat EPS melonjak sesaat. Saham baru (right issue) "
         "menurunkan EPS walau laba sama (dilusi).",
         "Tab Fundamental: kolom EPS growth. Langkah 4 Analisa (Fundamental cepat). Belum teruji sebagai sinyal.",
         ("valuasi",)),
    Term("per", "PER (P/E) — harga dibanding laba", "Berapa tahun laba sekarang 'membayar' harga saham.",
         "PER = Harga saham ÷ EPS  =  Kapitalisasi pasar ÷ Laba bersih",
         "Bandingkan dengan PER sektor & PER historis saham itu sendiri. Bank besar IDX umumnya ±8–15x; "
         "konsumer ±15–25x; batu bara bisa ±4–8x (laba siklikal). PER negatif = rugi.",
         "Kebalikannya = earnings yield (1/PER): PER 10 → 10% per tahun. PBV = PER × ROE. "
         "PEG = PER ÷ pertumbuhan EPS (%) — PER tinggi wajar bila laba tumbuh cepat.",
         "PER rendah belum tentu murah: bisa karena laba puncak siklus (komoditas) atau pasar menduga laba "
         "akan turun ('value trap').",
         "Tab Fundamental (kolom PER, Patokan Value) & Langkah 4 Analisa. IPO: PER pada harga IPO vs rata-rata peer.",
         ("valuasi",)),
    Term("pbv", "PBV (P/B) — harga dibanding nilai buku", "Harga dibanding modal bersih (ekuitas) per saham.",
         "PBV = Harga ÷ BVPS,  BVPS = Ekuitas ÷ Jumlah saham",
         "Penting untuk bank & keuangan (asetnya mudah dinilai). PBV < 1 = dihargai di bawah modalnya — "
         "cek dulu kenapa (ROE rendah? aset bermasalah?).",
         "PBV = PER × ROE. Rumus wajar sederhana: PBV wajar ≈ (ROE − g) ÷ (COE − g), g = pertumbuhan, "
         "COE = biaya modal (±11–13% di IDX). Jadi ROE tinggi pantas PBV tinggi.",
         "PBV kurang berarti untuk perusahaan aset tak berwujud (teknologi, konsumer bermerek).",
         "Tab Fundamental: Patokan Value memakai PBV ≤ ROE ÷ COE. Langkah 4 Analisa.",
         ("valuasi",)),
    Term("roe", "ROE — imbal hasil ekuitas", "Berapa laba yang dihasilkan dari setiap Rp1 modal pemegang saham.",
         "ROE = Laba bersih ÷ Ekuitas rata-rata  ·  DuPont: ROE = NPM × Perputaran aset × (Aset ÷ Ekuitas)",
         "> COE (±12%) = menciptakan nilai. Bank besar ±15–22%. Stabil bertahun-tahun lebih penting daripada "
         "sekali tinggi.",
         "ROE = ROA × leverage (Aset/Ekuitas). ROE tinggi karena utang besar (DER tinggi) lebih berisiko "
         "daripada karena margin tinggi. ROE × (1 − payout) ≈ pertumbuhan yang bisa dibiayai sendiri.",
         "Ekuitas kecil/negatif (rugi menumpuk, buyback besar) membuat ROE tampak sangat tinggi.",
         "Tab Fundamental & Langkah 4 Analisa. Belum teruji.",
         ("profitabilitas",)),
    Term("roa", "ROA — imbal hasil aset", "Laba dari seluruh aset (modal sendiri + utang).",
         "ROA = Laba bersih ÷ Total aset rata-rata",
         "Bank: ±1,5–3,5% sudah baik (aset bank sangat besar). Non-bank: >5% baik.",
         "ROE = ROA × (Aset ÷ Ekuitas). Dua bank ROA sama, yang leverage lebih tinggi ROE-nya lebih tinggi "
         "tapi risikonya juga.", "", "Tab Fundamental (kolom ROA).", ("profitabilitas",)),
    Term("npm", "NPM — margin laba bersih", "Sisa laba dari setiap Rp1 pendapatan.",
         "NPM = Laba bersih ÷ Pendapatan · Gross margin = Laba kotor ÷ Pendapatan · EBITDA margin = EBITDA ÷ Pendapatan",
         "Bandingkan dalam sektor yang sama (ritel tipis ±2–5%, telko/konsumer bermerek lebih tebal).",
         "Komponen pertama DuPont (ROE). Margin naik + pendapatan naik = laba naik lebih cepat (operating leverage).",
         "Margin naik karena pemotongan biaya sekali jalan tidak berkelanjutan.", "Tab Fundamental (net margin).",
         ("profitabilitas",)),
    Term("der", "DER — utang dibanding ekuitas", "Seberapa banyak perusahaan dibiayai utang.",
         "DER = Total utang berbunga ÷ Ekuitas  (net DER: utang − kas)",
         "< 1x umumnya aman untuk non-bank; properti & infrastruktur wajar lebih tinggi. Tidak dipakai untuk bank "
         "(simpanan nasabah = 'utang' bank).",
         "DER ↑ → Aset/Ekuitas ↑ → ROE ↑ saat laba bagus, tapi beban bunga ↑ dan risiko gagal bayar saat suku "
         "bunga naik. Lihat juga interest coverage (EBIT ÷ beban bunga, aman > 3x).",
         "Utang dolar + rupiah melemah = beban melonjak.",
         "Tab Fundamental (DER, non-bank). Langkah 5 risiko (kurs).", ("risiko",)),
    Term("dy", "Dividend yield & payout ratio", "Dividen setahun dibanding harga; porsi laba yang dibagikan.",
         "Dividend yield = DPS ÷ Harga · Payout = DPS ÷ EPS · ⇒ Yield = Payout ÷ PER",
         "Yield 4–8% menarik untuk saham dividen; cek konsistensi 5 tahun & arus kas.",
         "Payout tinggi = sisa laba untuk tumbuh kecil (pertumbuhan ≈ ROE × (1 − payout)). Yield sangat tinggi "
         "sering karena harga sudah jatuh.",
         "Dividen spesial sekali bayar membuat yield tampak tinggi. Harga turun ± sebesar dividen di ex-date.",
         "Tab Fundamental (dividen). Katalis Dividen di BEI (Langkah 3).", ("dividen",)),
    Term("fcf", "Arus kas operasi & FCF", "Uang tunai yang benar-benar masuk, bukan laba di atas kertas.",
         "FCF = Arus kas operasi (CFO) − Belanja modal (capex)",
         "CFO ≥ laba bersih dari tahun ke tahun = kualitas laba baik. FCF positif = bisa bayar dividen/utang "
         "tanpa pinjam.",
         "Laba naik tapi CFO turun → cek piutang & persediaan menumpuk. FCF yield = FCF ÷ kapitalisasi.",
         "Laba bisa dipercantik akuntansi; kas jauh lebih sulit.", "Belum ada di aplikasi — cek laporan arus kas.",
         ("kualitas",)),
    Term("ev", "EV/EBITDA", "Valuasi seluruh perusahaan (termasuk utang) dibanding laba operasi sebelum penyusutan.",
         "EV = Kapitalisasi + Utang − Kas  ·  EV/EBITDA = EV ÷ EBITDA",
         "Cocok untuk padat modal/utang (telko, tambang, infrastruktur). ±4–8x umum di IDX.",
         "Melengkapi PER: dua emiten PER sama, yang utangnya besar EV/EBITDA-nya lebih tinggi (lebih mahal).",
         "EBITDA mengabaikan capex — untuk bisnis yang capex-nya terus besar bisa menyesatkan.",
         "Belum ada di aplikasi.", ("valuasi",)),
    Term("growth", "Pertumbuhan pendapatan & laba (YoY / QoQ)", "Seberapa cepat bisnis membesar.",
         "Growth YoY = (Nilai periode ini ÷ periode sama tahun lalu) − 1",
         "Pakai YoY (bukan QoQ) untuk bisnis musiman (ritel Lebaran, batu bara cuaca).",
         "Pendapatan ↑ & margin stabil → EPS ↑ → PER turun → ruang harga naik. PEG = PER ÷ growth.",
         "Pertumbuhan dari akuisisi ≠ pertumbuhan organik.", "Tab Fundamental (revenue & EPS growth), Langkah 4.",
         ("pertumbuhan",)),
    Term("foreign", "Aliran dana asing (net foreign)", "Selisih beli − jual investor asing di BEI.",
         "Net foreign = Nilai beli asing − Nilai jual asing (harian / 20 hari)",
         "Akumulasi beberapa minggu pada saham big-cap sering searah tren — tapi bukan jaminan.",
         "Asing peka pada USD/IDR & suku bunga AS: rupiah melemah → asing cenderung keluar → IHSG tertekan.",
         "Sebagian transaksi 'asing' adalah dana lokal lewat broker asing.",
         "Langkah 2 Analisa & fitur Skor Kekuatan. Uji: hampir tidak menambah daya prediksi (IC ≈ 0).",
         ("aliran",)),
    Term("insider", "Transaksi insider", "Direksi, komisaris, pengendali atau pemegang ≥5% membeli/menjual sahamnya.",
         "Wajib dilaporkan ke OJK (formulir KSEI, tampil di Keterbukaan Informasi BEI) beberapa hari kerja setelah transaksi",
         "Beberapa orang dalam membeli bersamaan dengan uang pribadi = sinyal keyakinan. Jual bisa banyak alasan "
         "(pajak, kebutuhan pribadi).",
         "Beli insider + harga di bawah harga beli mereka + katalis = thesis lebih kuat.",
         "Restrukturisasi grup, hibah, ESOP, repo bukan beli/jual pasar.",
         "Langkah 1 Analisa — dibaca otomatis dari PDF BEI. Uji 2026 (115 pembelian direksi/komisaris): saham "
         "yang dibeli insider TIDAK bergerak lebih baik dari saham lain dalam 20–60 hari → info, bukan sinyal.",
         ("aliran",)),
]

# =============================================================================
# SAHAM — LAPORAN KEUANGAN (membaca laba rugi, neraca, arus kas)
# =============================================================================
FIN_STATEMENTS: List[Term] = [
    Term("revenue", "Pendapatan (revenue / penjualan)", "Total uang dari menjual produk/jasa sebelum dikurangi biaya.",
         "Pendapatan = Volume terjual × Harga jual rata-rata",
         "Lihat pertumbuhan YoY dan sumbernya: volume naik (sehat) atau hanya harga naik (bisa sementara).",
         "Baris paling atas laba rugi: Pendapatan → laba kotor → laba operasi → laba bersih. Pendapatan naik tapi "
         "laba turun = biaya naik lebih cepat (margin tertekan).",
         "Bank tidak punya 'penjualan' — pakai pendapatan bunga bersih (NII) + pendapatan non-bunga.",
         "Tab Fundamental (revenue growth), Langkah 4 Analisa.", ("laporan",), 1),
    Term("gross", "Laba kotor & HPP", "Pendapatan dikurangi biaya langsung membuat produk (bahan, tenaga produksi).",
         "Laba kotor = Pendapatan − HPP (beban pokok) · Gross margin = Laba kotor ÷ Pendapatan",
         "Gross margin stabil/naik = punya daya tawar harga. Turun = bahan baku naik atau perang harga.",
         "Harga komoditas bahan baku & kurs memengaruhi HPP. Gross margin → operating margin → NPM.",
         "", "Belum ada di aplikasi.", ("laporan",), 2),
    Term("ebit", "Laba operasi (EBIT) & EBITDA", "Laba dari bisnis inti sebelum bunga & pajak.",
         "EBIT = Laba kotor − Beban usaha (penjualan, umum & administrasi) · EBITDA = EBIT + Penyusutan & amortisasi",
         "Laba operasi naik = bisnis inti membaik (bukan karena untung sekali).",
         "Laba bersih bisa naik karena hal di luar operasi (selisih kurs, jual aset) — bandingkan dengan EBIT. "
         "EBITDA dipakai untuk EV/EBITDA & kemampuan bayar utang (Utang ÷ EBITDA).",
         "", "Belum ada di aplikasi.", ("laporan",), 2),
    Term("netincome", "Laba bersih (milik entitas induk)", "Laba akhir setelah semua biaya, bunga, pajak.",
         "Laba bersih = EBIT − Beban bunga ± Lain-lain − Pajak (− bagian kepentingan nonpengendali)",
         "Pakai laba yang diatribusikan ke pemilik entitas induk — itu yang dihitung di EPS & PER.",
         "Laba bersih ÷ jumlah saham = EPS. Laba ditahan menambah ekuitas tiap tahun.",
         "Laba sekali (one-off) membuat PER tampak murah sesaat — baca catatan laporan.",
         "Dasar PER & ROE (Tab Fundamental). IPO: laba dari prospektus.", ("laporan",), 1),
    Term("assets", "Aset (harta)", "Semua yang dimiliki perusahaan: kas, piutang, persediaan, pabrik, tanah.",
         "Aset = Liabilitas + Ekuitas (persamaan neraca)",
         "Aset lancar (cair < 1 tahun) vs aset tidak lancar. Aset tumbuh lebih cepat dari laba → ROA turun.",
         "ROA = Laba ÷ Aset. Aset dibiayai oleh utang (liabilitas) atau modal (ekuitas).",
         "Goodwill besar dari akuisisi bisa dihapus (impairment) dan memukul laba.", "Tab Fundamental (ROA).",
         ("laporan",), 2),
    Term("liab", "Liabilitas (kewajiban / utang)", "Semua kewajiban: utang bank, obligasi, utang usaha, sewa.",
         "Liabilitas = Aset − Ekuitas · Utang berbunga = pinjaman bank + obligasi (bukan utang dagang)",
         "Yang berisiko adalah utang BERBUNGA dan jatuh tempo dekat.",
         "Utang berbunga ÷ ekuitas = DER. Utang ÷ EBITDA > 3–4x = berat. Suku bunga naik → beban bunga naik.",
         "Utang dalam USD + rupiah melemah = nilai utang membengkak.", "Tab Fundamental (DER).", ("laporan",), 2),
    Term("equity", "Ekuitas (modal bersih)", "Bagian aset milik pemegang saham setelah semua utang dibayar.",
         "Ekuitas = Aset − Liabilitas = Modal disetor + Laba ditahan (+ lain-lain) · BVPS = Ekuitas ÷ Jumlah saham",
         "Ekuitas tumbuh tiap tahun dari laba yang ditahan = tanda perusahaan menciptakan nilai.",
         "Ekuitas adalah penyebut ROE dan dasar PBV. Dividen besar & buyback mengurangi ekuitas (ROE naik). "
         "Rugi berturut-turut menggerus ekuitas → bisa negatif (bahaya).",
         "Ekuitas negatif membuat PBV & ROE tidak bermakna.", "Dasar PBV & ROE (Tab Fundamental).",
         ("laporan",), 1),
    Term("cash", "Kas & utang bersih", "Uang tunai dan setara kas; utang dikurangi kas.",
         "Net debt = Utang berbunga − Kas · Net cash bila kas > utang",
         "Net cash = bantalan kuat (bisa bagi dividen, buyback, ekspansi tanpa pinjam).",
         "Net debt dipakai di EV (Kapitalisasi + net debt). Net cash besar dibanding kapitalisasi = valuasi lebih "
         "murah dari kelihatannya.", "", "Belum ada di aplikasi.", ("laporan",), 2),
    Term("wc", "Modal kerja: piutang, persediaan, utang usaha", "Uang yang 'terikat' untuk menjalankan bisnis harian.",
         "Hari piutang = Piutang ÷ Pendapatan × 365 · Hari persediaan = Persediaan ÷ HPP × 365",
         "Hari piutang/persediaan memanjang = barang sulit laku atau pelanggan telat bayar.",
         "Modal kerja naik → arus kas operasi lebih kecil dari laba. Sering jadi tanda awal masalah.",
         "", "Belum ada di aplikasi.", ("laporan",), 3),
    Term("liquidity", "Rasio lancar & interest coverage", "Kemampuan bayar kewajiban jangka pendek & bunga.",
         "Current ratio = Aset lancar ÷ Liabilitas lancar · Interest coverage = EBIT ÷ Beban bunga",
         "Current ratio > 1,2x dan interest coverage > 3x umumnya aman (non-bank).",
         "Coverage rendah + suku bunga naik = risiko gagal bayar → red flag.", "", "Belum ada di aplikasi.",
         ("risiko",), 2),
    Term("cfo", "Laporan arus kas (operasi, investasi, pendanaan)", "Ke mana uang benar-benar mengalir.",
         "Kas akhir = Kas awal + Arus kas operasi + investasi (capex, akuisisi) + pendanaan (utang, dividen)",
         "Sehat: operasi (+) besar, investasi (−) untuk tumbuh, pendanaan (−) bayar utang/dividen. "
         "Bahaya: operasi (−) terus ditutup utang baru (pendanaan +).",
         "CFO − capex = FCF. Laba naik tapi CFO turun → cek modal kerja.", "", "Belum ada di aplikasi.",
         ("laporan",), 2),
    Term("shares", "Jumlah saham, kapitalisasi & free float", "Ukuran perusahaan di bursa & porsi yang bisa diperdagangkan.",
         "Kapitalisasi pasar = Harga × Jumlah saham · Free float = saham publik (bukan pengendali/afiliasi)",
         "Kapitalisasi besar (big cap) lebih likuid & stabil. Free float kecil = harga mudah digerakkan.",
         "Saham bertambah (right issue, waran, ESOP) → EPS terdilusi. Kapitalisasi ÷ laba = PER.",
         "BEI mensyaratkan free float minimum; emiten yang tidak memenuhi bisa masuk papan pemantauan khusus.",
         "Tab Fundamental (kapitalisasi), IPO (% saham dilepas).", ("pasar",), 1),
]

# =============================================================================
# SAHAM — AKSI KORPORASI (corporate action)
# =============================================================================
CORP_ACTIONS: List[Term] = [
    Term("divdates", "Dividen tunai & jadwalnya", "Pembagian laba dalam bentuk uang.",
         "Cum date (hari terakhir beli agar dapat) → Ex date (harga turun ± sebesar dividen) → Recording → Pembayaran",
         "Beli paling lambat di cum date (penyelesaian T+2). Dividen interim = dibagi sebelum tahun buku selesai.",
         "Dividen = EPS × payout. Saham dividen tinggi sering ramai menjelang cum date lalu turun di ex date "
         "('dividend trap' bila beli hanya untuk dividen).",
         "Pajak dividen umumnya final dan bisa dibebaskan bila diinvestasikan kembali sesuai syarat — cek aturan "
         "terbaru.", "Katalis Dividen (Langkah 3) dari Keterbukaan Informasi BEI.", ("aksi",), 1),
    Term("rups", "RUPS & RUPSLB", "Rapat pemegang saham — tempat keputusan besar disetujui.",
         "RUPS Tahunan: laporan tahunan, dividen, direksi · RUPS Luar Biasa: aksi khusus (right issue, merger, buyback)",
         "Agenda RUPSLB sering jadi katalis awal (rencana right issue, akuisisi, stock split).",
         "Persetujuan RUPS → jadwal aksi korporasi resmi → katalis bertanggal (level 1 di Langkah 3).",
         "", "Katalis RUPS di Langkah 3 Analisa.", ("aksi",), 2),
    Term("split", "Stock split & reverse split", "Memecah (atau menggabung) nilai nominal saham.",
         "Split 1:5 → jumlah saham ×5, harga ÷5 — nilai investasi sama",
         "Tujuannya likuiditas (harga per lot lebih terjangkau). Tidak mengubah nilai perusahaan.",
         "EPS & BVPS ikut dibagi → PER & PBV TIDAK berubah. Reverse split sering dilakukan saham harga sangat rendah.",
         "Euforia split sering mereda setelah tanggal efektif.", "Katalis Split (Langkah 3).", ("aksi",), 2),
    Term("rights", "Right issue (HMETD)", "Saham baru ditawarkan ke pemegang saham lama dengan harga tertentu.",
         "Harga teoritis (TERP) = (Harga × saham lama + Harga tebus × saham baru) ÷ (saham lama + baru)",
         "Tebus = porsi kepemilikan tetap. Tidak tebus = terdilusi (bisa jual haknya selama periode perdagangan HMETD).",
         "Saham bertambah → EPS turun kecuali dana menghasilkan laba. Cek PENGGUNAAN DANA: ekspansi (baik) vs bayar "
         "utang (perusahaan butuh uang).",
         "Harga sering tertekan menjelang & selama right issue.", "Katalis Right issue (Langkah 3).", ("aksi",), 1),
    Term("pp", "Private placement (PMTHMETD)", "Saham baru dijual ke investor tertentu tanpa hak untuk pemegang lama.",
         "Dibatasi maksimal sekitar 10% modal disetor dalam 2 tahun (ketentuan OJK)",
         "Bisa positif bila investor strategis masuk; bisa negatif bila harga jauh di bawah pasar.",
         "Dilusi langsung bagi pemegang lama. Lihat siapa pembelinya dan harganya.", "", "Katalis (Langkah 3).",
         ("aksi",), 2),
    Term("buyback", "Buyback (pembelian kembali saham)", "Perusahaan membeli sahamnya sendiri dari pasar.",
         "Saham beredar ↓ → EPS ↑ & ROE ↑ pada laba yang sama",
         "Sering dibaca 'manajemen yakin sahamnya murah'.",
         "Mengurangi kas & ekuitas. Biasanya diumumkan saat harga sedang tertekan.",
         "Uji QuantPulse (event study, n=176): setelah pengumuman buyback saham IDX rata-rata TERTINGGAL −2,1% — "
         "bukan sinyal beli.", "Katalis Buyback — dicoret dari kandidat; katalis lemah di Langkah 3. TERUJI.",
         ("aksi",), 1),
    Term("tender", "Tender offer & go private", "Penawaran membeli saham publik dengan harga tertentu.",
         "Wajib saat pengambilalihan (perubahan pengendali) atau sukarela untuk go private / delisting",
         "Harga tender biasanya di atas pasar → peluang selisih harga (arbitrase) bila pasti terlaksana.",
         "Pengendali baru → strategi baru. Go private → saham tidak lagi diperdagangkan setelah delisting.",
         "Bila tidak ikut tender dan saham delisting, saham sulit dijual.", "Katalis Tender offer (Langkah 3).",
         ("aksi",), 2),
    Term("mna", "Merger & akuisisi", "Menggabungkan atau membeli perusahaan lain.",
         "Nilai tambah bila laba gabungan > jumlah laba terpisah (sinergi) dan harga beli wajar",
         "Perhatikan cara bayar (kas/utang/saham baru) dan harga beli dibanding laba target.",
         "Dibayar utang → DER ↑. Dibayar saham baru → dilusi. Goodwill besar → risiko impairment.",
         "", "Katalis Akuisisi/merger (Langkah 3).", ("aksi",), 2),
    Term("warrant", "Waran", "Hak membeli saham baru di harga pelaksanaan dalam periode tertentu.",
         "Waran 'in the money' bila harga saham > harga pelaksanaan",
         "Sering dibagikan gratis bersama IPO/right issue; diperdagangkan terpisah.",
         "Saat dieksekusi → saham bertambah (dilusi) tapi perusahaan dapat dana.",
         "Waran kedaluwarsa = nilainya nol.", "IPO (rasio & harga waran).", ("aksi",), 3),
    Term("ipo", "IPO (penawaran umum perdana)", "Perusahaan pertama kali menjual saham ke publik.",
         "Book building (rentang harga) → penawaran → penjatahan → pencatatan",
         "Cek penggunaan dana, laba, valuasi (PER/PBV pada harga IPO vs peer), dan underwriter.",
         "Dana untuk bayar utang ≥ 50% = waspada. Penjatahan pooling e-IPO biasanya kecil.",
         "Kenaikan hari pertama tidak menjamin kinerja 20 hari ke depan.", "Menu IPO (riwayat ARA, per underwriter).",
         ("aksi",), 2),
]

# =============================================================================
# SAHAM — MEKANISME BURSA IDX
# =============================================================================
MARKET_MECH: List[Term] = [
    Term("lot", "Lot, fraksi harga & penyelesaian T+2", "Aturan dasar transaksi di BEI.",
         "1 lot = 100 lembar · Fraksi: < Rp200 = Rp1 · Rp200–<500 = Rp2 · Rp500–<2.000 = Rp5 · Rp2.000–<5.000 = Rp10 · "
         "≥ Rp5.000 = Rp25",
         "Uang/saham berpindah 2 hari bursa setelah transaksi (T+2).",
         "Nilai 1 lot = harga × 100 → menentukan berapa lot yang muat di jatah modal (Kalkulator lot).",
         "", "Kalkulator lot & Rencana (lot dibulatkan ke 100 lembar).", ("bursa",), 1),
    Term("araarb", "ARA & ARB (auto rejection)", "Batas naik/turun harga maksimal dalam sehari.",
         "Batas atas (ARA) bertingkat menurut harga; batas bawah (ARB) ditetapkan BEI dan pernah diubah",
         "Saham yang ARA beruntun sering diikuti gejolak tinggi; saham ARB sulit dijual hari itu.",
         "IPO hari pertama punya batas khusus. Saham papan pemantauan khusus memakai aturan berbeda.",
         "Selalu cek ketentuan BEI terbaru — angkanya bisa berubah.", "Menu IPO (hitungan ARA beruntun).",
         ("bursa",), 2),
    Term("uma", "UMA, suspensi & papan pemantauan khusus", "Peringatan & pembatasan dari bursa.",
         "UMA = gerak harga/volume tidak wajar · Suspensi = perdagangan dihentikan · Papan pemantauan khusus = "
         "lelang berkala (full call auction)",
         "UMA = peringatan, bukan larangan; suspensi bisa membuat dana terkunci.",
         "UMA sering terjadi setelah kenaikan tajam → risiko berbalik.", "",
         "Katalis UMA ⚠️ — dicoret dari kandidat (Langkah 3 & aturan pemakaian).", ("bursa",), 1),
    Term("index", "IHSG & indeks (LQ45, IDX30, IDX80)", "Ukuran pasar keseluruhan & kelompok saham likuid.",
         "IHSG berbobot kapitalisasi → saham besar (bank, telko) paling menggerakkan",
         "IHSG di bawah EMA200 = pasar umum sedang lemah (kartu Kondisi pasar).",
         "Asing keluar & rupiah melemah → IHSG tertekan. Saham masuk indeks → dibeli dana indeks.",
         "IHSG bisa naik hanya karena 1–2 saham raksasa.", "Kartu Kondisi pasar (tren & momentum IHSG).",
         ("bursa",), 2),
]

# =============================================================================
# SAHAM — PER SEKTOR
# =============================================================================
SECTORS: Dict[str, List[Term]] = {
    "Bank": [
        Term("nim", "NIM — margin bunga bersih", "Keuntungan inti bank: selisih bunga kredit vs bunga simpanan.",
             "NIM = (Pendapatan bunga − Beban bunga) ÷ Aset produktif rata-rata",
             "Bank besar IDX ±4–8% (BBRI tinggi karena kredit mikro; BBCA ±5–6%).",
             "CASA ↑ → biaya dana (CoF) ↓ → NIM ↑. Suku bunga BI ↑ → yield kredit ↑ tapi CoF juga ↑ — bank dengan "
             "CASA tinggi lebih diuntungkan.",
             "NIM tinggi karena kredit berisiko tinggi sering diikuti NPL tinggi.",
             "Belum ada di aplikasi — lihat laporan keuangan bulanan bank / Stockbit.", ("bank",)),
        Term("casa", "CASA — dana murah", "Porsi giro + tabungan dalam dana pihak ketiga (DPK).",
             "CASA = (Giro + Tabungan) ÷ DPK  ·  DPK = Giro + Tabungan + Deposito",
             "> 70% sangat baik (BBCA ±80%); deposito = dana mahal.",
             "CASA ↑ → CoF ↓ → NIM ↑ → laba ↑. CASA juga lebih stabil saat suku bunga naik.",
             "CASA bisa turun saat nasabah pindah ke deposito/SBN berbunga tinggi.", "Belum ada di aplikasi.", ("bank",)),
        Term("cof", "CoF — biaya dana", "Rata-rata bunga yang dibayar bank atas dananya.",
             "CoF = Beban bunga ÷ Rata-rata dana berbunga",
             "Makin rendah makin baik; ikut naik-turun dengan BI Rate (dengan jeda).",
             "Ditentukan CASA & BI Rate; menentukan NIM.", "", "Belum ada di aplikasi.", ("bank",)),
        Term("ldr", "LDR — kredit dibanding simpanan", "Seberapa banyak simpanan yang disalurkan jadi kredit.",
             "LDR = Total kredit ÷ DPK",
             "±80–92% umumnya sehat. Terlalu tinggi = likuiditas ketat (harus cari dana mahal); terlalu rendah = "
             "dana menganggur (NIM tertekan).",
             "LDR tinggi + CASA rendah → bank terpaksa menawarkan deposito mahal → CoF ↑ → NIM ↓.",
             "BI kini memakai RIM (memasukkan surat berharga), angka bisa berbeda dari LDR biasa.",
             "Belum ada di aplikasi.", ("bank",)),
        Term("npl", "NPL — kredit bermasalah", "Porsi kredit yang macet / tidak lancar (kolektibilitas 3–5).",
             "NPL gross = Kredit kol. 3–5 ÷ Total kredit  ·  NPL net = (NPL − CKPN untuknya) ÷ Total kredit",
             "Gross < 3% baik; OJK membatasi NPL net maks. 5%. Lihat juga LaR (loan at risk) untuk gambaran awal.",
             "NPL ↑ → bank menambah pencadangan (CKPN) → cost of credit ↑ → laba & ROE ↓. Kredit tumbuh sangat cepat "
             "hari ini sering jadi NPL 1–2 tahun lagi.",
             "Restrukturisasi kredit bisa menyembunyikan NPL sementara.", "Belum ada di aplikasi.", ("bank",)),
        Term("coverage", "Coverage ratio (NPL coverage)", "Seberapa besar cadangan dibanding kredit bermasalah.",
             "Coverage = CKPN (cadangan kerugian) ÷ NPL",
             "> 150% = bantalan tebal (bank besar IDX sering 200–300%).",
             "Coverage tinggi → ruang menurunkan pencadangan nanti → laba bisa naik tanpa bisnis membaik.",
             "", "Belum ada di aplikasi.", ("bank",)),
        Term("coc", "Cost of credit (CoC)", "Biaya pencadangan kredit per tahun.",
             "CoC = Beban CKPN (provisi) ÷ Kredit rata-rata",
             "±1–2% normal; melonjak saat krisis.",
             "NPL ↑ → CoC ↑ → laba ↓. Sering jadi penentu utama naik-turunnya laba bank.", "", "Belum ada.", ("bank",)),
        Term("bopo", "BOPO & CIR — efisiensi", "Biaya operasional dibanding pendapatan operasional.",
             "BOPO = Beban operasional ÷ Pendapatan operasional  ·  CIR = Biaya non-bunga ÷ Pendapatan operasional",
             "Makin rendah makin efisien. Bank besar ±55–75%; > 90% lemah.",
             "Digitalisasi → CIR ↓ → ROE ↑. BOPO naik saat NPL/CKPN naik.", "", "Belum ada.", ("bank",)),
        Term("car", "CAR (KPMM) — kecukupan modal", "Bantalan modal dibanding aset berisiko.",
             "CAR = Modal ÷ Aset tertimbang menurut risiko (ATMR)",
             "Minimum regulasi 8% + buffer (praktiknya ±10–14% sesuai profil risiko). Bank besar IDX ±20–30%.",
             "CAR tinggi = ruang menyalurkan kredit & membagi dividen besar tanpa right issue. CAR mepet → "
             "risiko right issue (dilusi).",
             "CAR terlalu tinggi bisa berarti modal 'malas' → ROE lebih rendah.", "Belum ada.", ("bank",)),
    ],
    "Batu bara": [
        Term("asp", "ASP — harga jual rata-rata", "Harga rata-rata per ton batu bara yang dijual.",
             "ASP = Pendapatan batu bara ÷ Volume penjualan",
             "Mengikuti harga acuan (Newcastle / ICI / HBA) dengan jeda kontrak 1–3 bulan.",
             "Harga batu bara ↓ → ASP ↓ → margin ↓ jauh lebih cepat karena biaya relatif tetap.",
             "", "Langkah 3 Analisa: tren komoditas terkait (Batu bara/Minyak/Emas).", ("komoditas",)),
        Term("cashcost", "Cash cost & stripping ratio", "Biaya tunai per ton; berapa tanah dikupas per ton batu bara.",
             "Margin per ton ≈ ASP − Cash cost (− royalti) · SR = Overburden (bcm) ÷ Batu bara (ton)",
             "SR lebih tinggi = biaya lebih tinggi. Harga solar ↑ → cash cost ↑.",
             "Margin per ton × volume = laba kotor. Royalti progresif membuat laba tidak naik penuh saat harga tinggi.",
             "PER batu bara terlihat sangat murah di puncak harga — laba bisa turun separuh saat harga normal.",
             "Belum ada.", ("komoditas",)),
    ],
    "Tambang logam (nikel, emas, tembaga)": [
        Term("aisc", "Cash cost / AISC & kadar bijih", "Biaya per ton/ons logam; kadar = konsentrasi logam di bijih.",
             "Margin = Harga logam − AISC (all-in sustaining cost)",
             "Kadar ↓ → butuh lebih banyak bijih per ton logam → biaya ↑.",
             "Harga LME / emas dunia & USD/IDR → pendapatan. Hilirisasi (smelter) mengubah margin & capex.",
             "Capex smelter besar menekan FCF bertahun-tahun.", "Langkah 3 (tren emas). Belum teruji.", ("komoditas",)),
    ],
    "Properti": [
        Term("marketing", "Marketing sales (prapenjualan)", "Nilai penjualan unit yang sudah dipesan.",
             "Capaian = Marketing sales YTD ÷ Target tahunan",
             "Indikator terdepan: diakui jadi pendapatan 1–3 tahun kemudian saat serah terima.",
             "Suku bunga KPR ↓ → marketing sales ↑ → pendapatan masa depan ↑. Landbank besar = bahan baku "
             "pertumbuhan.",
             "Valuasi properti sering dibandingkan dengan RNAV (nilai aset bersih) — diskon besar umum di IDX.",
             "Belum ada.", ("properti",)),
    ],
    "Konsumer & ritel": [
        Term("sssg", "SSSG & margin kotor", "Pertumbuhan penjualan toko yang sama; daya tawar harga.",
             "SSSG = Penjualan toko lama periode ini ÷ periode sama tahun lalu − 1",
             "SSSG positif = permintaan nyata, bukan karena buka toko baru.",
             "Harga bahan baku (CPO, gandum, susu) ↑ → margin kotor ↓ kecuali bisa naikkan harga. Rupiah melemah → "
             "bahan baku impor mahal.",
             "", "Langkah 5 risiko: sektor sensitif impor saat rupiah melemah.", ("konsumer",)),
    ],
    "Telekomunikasi": [
        Term("arpu", "ARPU & EBITDA margin", "Pendapatan rata-rata per pelanggan; margin operasi.",
             "ARPU = Pendapatan ÷ Rata-rata pelanggan",
             "Persaingan harga ↓ → ARPU ↓. EBITDA margin ±45–55% umum.",
             "Capex jaringan besar → nilai pakai EV/EBITDA & FCF, bukan hanya PER.", "", "Belum ada.", ("telko",)),
    ],
}


# -----------------------------------------------------------------------------
# SEKTOR TAMBAHAN — mengikuti klasifikasi sektor BEI (IDX-IC)
# -----------------------------------------------------------------------------
SECTOR_MORE: Dict[str, List[Term]] = {
    "Multifinance & asuransi": [
        Term("npf", "NPF & biaya dana (multifinance)", "Kredit macet perusahaan pembiayaan (mobil, motor, alat berat).",
             "NPF = Pembiayaan bermasalah ÷ Total piutang pembiayaan · Spread = Yield pembiayaan − Biaya dana",
             "NPF < 3% sehat. Dana dari pinjaman bank/obligasi → sangat peka suku bunga.",
             "Penjualan kendaraan ↑ → pembiayaan baru ↑. Suku bunga ↑ → biaya dana ↑ → spread ↓. Daya beli turun → NPF ↑.",
             "", "Belum ada.", ("keuangan",), 1),
        Term("combined", "Combined ratio & hasil investasi (asuransi)", "Untung dari menanggung risiko + dari investasi premi.",
             "Combined ratio = (Klaim + Biaya) ÷ Premi neto · < 100% = untung dari underwriting",
             "Asuransi umum: combined ratio stabil < 95% baik. Asuransi jiwa: perhatikan hasil investasi & produk unit link.",
             "Pasar saham/obligasi turun → hasil investasi turun → laba asuransi tertekan.", "", "Belum ada.",
             ("keuangan",), 2),
    ],
    "Minyak & gas": [
        Term("oilgas", "Lifting, harga minyak & cash cost per BOE", "Volume produksi & margin perusahaan migas hulu.",
             "Margin ≈ (Harga realisasi − Cash cost per BOE) × Lifting · BOE = barrel setara minyak",
             "Harga Brent/ICP naik → laba hulu naik. Produksi lapangan tua menurun alami (decline rate).",
             "Distribusi/hilir (BBM, gas pipa) lebih ditentukan volume & margin tetap daripada harga minyak.",
             "Harga gas sering diatur pemerintah (harga gas tertentu) — tidak ikut harga dunia penuh.",
             "Langkah 3 (tren minyak). Belum teruji.", ("komoditas",), 1),
    ],
    "Semen & bahan bangunan": [
        Term("cement", "Volume, utilisasi & biaya energi (semen)", "Penjualan semen, kapasitas terpakai, dan ongkos produksi.",
             "Utilisasi = Volume produksi ÷ Kapasitas terpasang",
             "Utilisasi industri rendah (kelebihan pasokan) → perang harga. Biaya terbesar: batu bara & listrik.",
             "Belanja infrastruktur & properti ↑ → volume ↑. Batu bara ↑ → margin semen ↓ (kebalikan emiten batu bara).",
             "", "Belum ada.", ("bahan baku",), 1),
        Term("petchem", "Spread produk petrokimia & kertas", "Selisih harga produk dibanding bahan bakunya.",
             "Spread = Harga produk (mis. polietilena) − Harga bahan baku (nafta) · Pulp & kertas: harga pulp dunia",
             "Laba sangat siklikal mengikuti spread global, bukan hanya volume.",
             "Harga minyak ↑ → bahan baku (nafta) ↑ → spread bisa menyempit.", "PER saat puncak spread menyesatkan.",
             "Belum ada.", ("bahan baku",), 3),
    ],
    "Konglomerat & otomotif (mis. ASII)": [
        Term("sotp", "SOTP & diskon holding", "Menilai grup usaha dengan menjumlahkan nilai tiap anak usaha.",
             "Nilai wajar = Σ (nilai anak usaha × % kepemilikan) − utang bersih induk · Diskon holding = 1 − Kapitalisasi ÷ SOTP",
             "Konglomerat di IDX biasa diperdagangkan dengan diskon ±20–40% dari SOTP.",
             "Contoh ASII: laba grup = otomotif (Toyota, Daihatsu, Honda motor) + jasa keuangan (pembiayaan kendaraan, "
             "asuransi) + alat berat & tambang (United Tractors: alat berat, kontraktor, batu bara, emas) + agribisnis "
             "(CPO) + infrastruktur, TI, properti. Tiap segmen punya penggerak sendiri.",
             "Satu segmen kuat bisa tertutup segmen lain yang lemah (mis. batu bara turun saat otomotif naik).",
             "Fundamental & Analisa 6 langkah (ASII). Belum teruji.", ("konglomerat",), 1),
        Term("auto", "Penjualan mobil & motor (pangsa pasar)", "Penggerak utama segmen otomotif.",
             "Data bulanan Gaikindo (mobil) & AISI (motor) · Pangsa pasar = penjualan grup ÷ penjualan nasional",
             "Astra menguasai sekitar separuh pasar mobil dan mayoritas pasar motor Indonesia — tren penjualan nasional "
             "sangat menentukan.",
             "Suku bunga kredit kendaraan ↓ & daya beli ↑ → penjualan ↑ → pembiayaan (multifinance grup) ikut naik. "
             "Masuknya merek baru (mobil listrik Tiongkok) → risiko pangsa pasar turun.",
             "Insentif pajak (PPnBM) membuat penjualan melonjak sementara.", "Belum ada.", ("konglomerat",), 1),
        Term("heavy", "Alat berat & kontraktor tambang", "Penjualan alat berat dan volume pengupasan tanah.",
             "Penjualan unit alat berat · Volume overburden (bcm) · Harga batu bara",
             "Harga batu bara tinggi → penambang membeli alat & menambah produksi → penjualan alat berat ↑.",
             "Sangat terkait siklus batu bara (lihat Energi · Batu bara).", "", "Belum ada.", ("konglomerat",), 2),
    ],
    "Konsumer primer (makanan, rokok, perkebunan)": [
        Term("fmcg", "Volume vs harga & bahan baku (FMCG)", "Pertumbuhan dari jumlah barang terjual atau dari kenaikan harga.",
             "Pertumbuhan penjualan ≈ pertumbuhan volume + kenaikan harga (+ bauran produk)",
             "Volume naik = permintaan sehat; hanya harga naik = bisa menekan volume nanti.",
             "Gandum, CPO, gula, susu & kurs (bahan impor) → margin kotor. Rokok: kenaikan cukai tahunan → harga naik / "
             "volume turun / pindah ke rokok murah.",
             "Konsumer primer defensif — saat ekonomi lemah turunnya lebih kecil, tapi saat pulih naiknya lambat.",
             "Langkah 5 risiko (rupiah melemah, sektor sensitif impor).", ("konsumer",), 1),
        Term("cpo", "Perkebunan sawit: harga CPO, produksi & umur tanaman", "Laba emiten sawit.",
             "Laba ≈ (Harga CPO − Biaya per ton) × Produksi · Produksi dipengaruhi umur pohon, cuaca (El Niño), pupuk",
             "Pohon muda/tua produktivitas rendah; puncak umur ±7–18 tahun.",
             "Harga CPO dunia, kebijakan ekspor & pungutan, mandatori biodiesel (B35/B40) → permintaan domestik.",
             "Dampak kemarau ke produksi muncul 6–24 bulan kemudian.", "Belum ada.", ("konsumer",), 2),
        Term("sssg", "SSSG & margin kotor (ritel bahan pokok)", "Pertumbuhan penjualan toko yang sama; daya tawar harga.",
             "SSSG = Penjualan toko lama periode ini ÷ periode sama tahun lalu − 1",
             "SSSG positif = permintaan nyata, bukan karena buka toko baru.",
             "Harga bahan baku ↑ → margin kotor ↓ kecuali bisa naikkan harga. Rupiah melemah → bahan impor mahal.",
             "", "Langkah 5 risiko: sektor sensitif impor saat rupiah melemah.", ("konsumer",), 2),
    ],
    "Konsumer non-primer (ritel, otomotif ritel, media)": [
        Term("discretionary", "Daya beli, SSSG & persediaan (ritel non-primer)", "Barang yang dibeli bila ada uang lebih.",
             "Hari persediaan = Persediaan ÷ HPP × 365",
             "Sangat peka daya beli, suku bunga & musim (Lebaran, akhir tahun).",
             "Ekonomi melambat → konsumer non-primer turun lebih dulu & lebih dalam. Persediaan menumpuk → diskon → margin ↓.",
             "", "Belum ada.", ("konsumer",), 1),
    ],
    "Kesehatan": [
        Term("hospital", "Rumah sakit: tempat tidur, BOR & pendapatan per pasien", "Kapasitas & pemakaian RS.",
             "BOR = Hari rawat terisi ÷ (Tempat tidur × hari) · ARPOB = Pendapatan rawat inap ÷ hari rawat",
             "BOR naik + porsi pasien non-BPJS naik = margin naik.",
             "Porsi BPJS tinggi → volume tinggi tapi tarif lebih rendah. RS baru butuh 2–3 tahun untuk matang.",
             "", "Belum ada.", ("kesehatan",), 1),
        Term("pharma", "Farmasi: bahan baku impor & kurs", "Margin produsen obat.",
             "Sebagian besar bahan baku obat diimpor (dalam USD)",
             "Rupiah melemah → biaya naik; harga obat sulit dinaikkan cepat.",
             "Defensif seperti konsumer primer, tapi sensitif kurs.", "", "Langkah 5 risiko (kurs).", ("kesehatan",), 2),
    ],
    "Teknologi": [
        Term("gmv", "GMV, take rate & EBITDA terkoreksi", "Ukuran perusahaan platform digital.",
             "GMV = Nilai seluruh transaksi di platform · Take rate = Pendapatan ÷ GMV",
             "Yang penting jalan menuju untung: EBITDA terkoreksi positif lalu laba bersih & arus kas positif.",
             "Take rate ↑ → pendapatan ↑ tanpa GMV naik. Kas ÷ burn rate = berapa lama bisa bertahan tanpa dana baru.",
             "'EBITDA terkoreksi' bisa mengecualikan biaya besar (kompensasi saham). PER/PBV kurang berarti saat masih rugi.",
             "Belum ada.", ("teknologi",), 1),
    ],
    "Infrastruktur (telko, menara, tol, konstruksi, utilitas)": [
        Term("arpu", "Telko: ARPU & EBITDA margin", "Pendapatan rata-rata per pelanggan; margin operasi.",
             "ARPU = Pendapatan ÷ Rata-rata pelanggan",
             "Persaingan harga ↓ → ARPU ↓. EBITDA margin ±45–55% umum.",
             "Capex jaringan besar → nilai pakai EV/EBITDA & FCF, bukan hanya PER.", "", "Belum ada.", ("infrastruktur",), 1),
        Term("tower", "Menara: tenancy ratio & kontrak", "Berapa operator menyewa tiap menara.",
             "Tenancy ratio = Jumlah penyewa ÷ Jumlah menara",
             "Tenancy naik = margin naik (biaya menara hampir tetap). Kontrak sewa panjang (±10 tahun) = pendapatan stabil.",
             "Merger operator telko → penyewa berkurang. Utang besar → peka suku bunga.", "", "Belum ada.",
             ("infrastruktur",), 2),
        Term("toll", "Jalan tol: lalu lintas & tarif", "Pendapatan dari kendaraan yang lewat.",
             "Pendapatan ≈ Volume lalu lintas × Tarif (naik berkala sesuai inflasi)",
             "Ruas lama sudah untung; ruas baru rugi bertahun-tahun (bunga & penyusutan).",
             "Utang besar → suku bunga ↓ menguntungkan.", "", "Belum ada.", ("infrastruktur",), 3),
        Term("construction", "Konstruksi: kontrak baru, order book & piutang", "Pekerjaan yang didapat & yang belum dibayar.",
             "Order book ÷ pendapatan tahunan = tahun pekerjaan tersisa",
             "Kontrak baru ↑ = pendapatan masa depan ↑. Piutang & tagihan bruto menumpuk = arus kas buruk.",
             "Banyak BUMN karya bermasalah utang — cek DER, arus kas operasi & jatuh tempo obligasi.",
             "Laba bisa positif sementara kas terus negatif.", "Belum ada.", ("infrastruktur",), 2),
        Term("utility", "Utilitas listrik & energi terbarukan", "Pembangkit dengan kontrak jual listrik jangka panjang.",
             "Pendapatan ≈ Kapasitas (MW) × Faktor kapasitas × Tarif (PPA dengan PLN)",
             "Pendapatan stabil & diatur kontrak; pertumbuhan dari proyek baru.",
             "Capex & utang besar → peka suku bunga. Valuasi tinggi sering karena tema energi hijau & free float kecil.",
             "PER sangat tinggi tidak didukung pertumbuhan laba = risiko turun tajam.", "Belum ada.", ("infrastruktur",), 2),
    ],
    "Transportasi & logistik": [
        Term("shipping", "Pelayaran & penerbangan: tarif, utilisasi, bahan bakar", "Laba dari mengangkut barang/penumpang.",
             "Pelayaran: tarif sewa kapal (charter) × utilisasi · Penerbangan: load factor = kursi terisi ÷ kursi tersedia",
             "Utilisasi/load factor tinggi + tarif naik = margin naik tajam (biaya tetap besar).",
             "Bahan bakar (BBM/avtur) & kurs (sewa pesawat dalam USD) → biaya. Volume batu bara/komoditas → permintaan "
             "kapal tongkang.",
             "", "Belum ada.", ("transportasi",), 1),
    ],
}

# =============================================================================
# CRYPTO
# =============================================================================
CRYPTO: List[Term] = [
    Term("mcap", "Market cap, FDV & suplai beredar", "Nilai koin yang beredar vs nilai bila semua suplai sudah beredar.",
         "Market cap = Harga × Suplai beredar · FDV = Harga × Suplai maksimum · MC/FDV = beredar ÷ total",
         "MC/FDV rendah (mis. < 50%) = masih banyak token akan dilepas (tekanan jual).",
         "MC/FDV rendah + jadwal unlock dekat → suplai baru masuk → harga cenderung tertekan.",
         "Harga satuan murah (Rp1) tidak berarti murah — lihat market cap.",
         "Langkah 4 Analisa Crypto (CoinGecko) & risiko unlock.", ("tokenomics",)),
    Term("unlock", "Token unlock / vesting", "Jadwal token milik tim/investor awal yang mulai boleh dijual.",
         "Dampak ≈ Jumlah unlock ÷ Suplai beredar",
         "≥ 2% suplai dalam 30 hari = risiko besar (di aplikasi jadi red flag).",
         "Unlock besar + likuiditas tipis + funding tinggi = rawan turun.",
         "Tidak semua unlock langsung dijual; tetapi pasar sering mengantisipasi.",
         "Langkah 3 Crypto: catat manual dari Tokenomist/CryptoRank. Belum teruji.", ("tokenomics",)),
    Term("funding", "Funding rate (perpetual)", "Biaya yang dibayar long ke short (atau sebaliknya) tiap 8 jam.",
         "Positif = long membayar short · Tahunan ≈ funding × 3 × 365",
         "+0,01%/8 jam = normal (±11%/tahun). ≥ +0,03% = long ramai. Negatif = short ramai.",
         "Funding tinggi + OI naik + mayoritas akun long → rawan long squeeze (likuidasi beruntun turun). "
         "Funding negatif + harga naik → bahan bakar short squeeze.",
         "Funding bisa tinggi lama di pasar bullish kuat — bukan sinyal jual sendirian.",
         "Fitur Skor Kekuatan crypto (bobot negatif = funding tinggi buruk). Langkah 1 Analisa.", ("derivatif",)),
    Term("oi", "Open interest (OI)", "Total nilai posisi futures yang masih terbuka.",
         "OI naik = posisi baru dibuka · OI turun = posisi ditutup/likuidasi",
         "Baca bersama harga: OI↑+harga↑ = uang baru beli; OI↑+harga↓ = short menumpuk; OI↓+harga↑ = short menutup "
         "(kenaikan lemah); OI↓+harga↓ = long keluar/dilikuidasi.",
         "OI sangat tinggi dibanding market cap = pasar penuh leverage → gerakan liar.",
         "", "Langkah 2 Crypto (Gate.io/Binance). Data dikumpulkan harian, diuji Jan 2027.", ("derivatif",)),
    Term("lsr", "Rasio long/short (ritel vs akun top)", "Perbandingan akun yang posisi beli vs jual.",
         "Long % = Long ÷ (Long + Short)",
         "Ritel > 60–70% long = terlalu ramai (logika kontrarian). Akun top (whale) menambah long = sinyal searah.",
         "Ritel ramai long + funding tinggi = risiko squeeze turun.", "Rasio akun ≠ ukuran posisi.",
         "Langkah 1 (ritel) & 2 (akun top). Belum teruji.", ("derivatif",)),
    Term("leverage", "Leverage, margin & likuidasi", "Pinjaman bursa yang memperbesar untung DAN rugi.",
         "Jarak likuidasi ≈ 1 ÷ Leverage (dikurangi margin pemeliharaan)",
         "10x → harga bergerak ±9–10% melawan = posisi habis. Koin bergerak 5–10% sehari itu biasa.",
         "Leverage tinggi + volatilitas tinggi = peluang likuidasi tinggi walau arah analisa benar.",
         "SL harus lebih dekat dari harga likuidasi.", "Kalkulator lot (crypto) memberi peringatan likuidasi.",
         ("risiko",)),
    Term("btcd", "BTC dominance (BTC.D)", "Porsi market cap Bitcoin dari seluruh crypto.",
         "BTC.D = Market cap BTC ÷ Market cap total crypto",
         "BTC.D naik = dana condong ke BTC (altcoin cenderung kalah). Turun + total market naik = 'musim altcoin'.",
         "Pasar takut → dana kembali ke BTC/stablecoin → BTC.D naik.",
         "Stablecoin ikut dihitung di total → BTC.D bisa naik saat semua koin turun.",
         "Langkah 3 Crypto (katalis sektoral) — info, tidak masuk skor keputusan.", ("pasar",)),
    Term("stable", "Suplai stablecoin & Coinbase premium", "Amunisi dolar di dunia crypto; permintaan investor AS.",
         "Premium = Harga BTC Coinbase (USD) − Harga BTC Binance (USDT), dalam %",
         "Suplai stablecoin naik = likuiditas masuk. Premium positif = pembeli AS (institusi) aktif.",
         "Premium positif + OI naik + harga naik = kenaikan sehat.", "",
         "Langkah 2 Crypto. Uji: premium cenderung positif tapi belum lolos (bobot ½); stablecoin tidak berguna "
         "untuk timing (info saja).", ("aliran",)),
    Term("fng", "Fear & Greed Index", "Suasana pasar crypto 0 (takut) – 100 (serakah).",
         "Gabungan volatilitas, momentum, volume, media sosial, dominasi",
         "< 25 takut ekstrem (kontrarian: peluang beli bertahap); > 75 serakah ekstrem (hati-hati).",
         "Takut ekstrem + funding negatif sering terjadi dekat dasar jangka pendek.",
         "Bisa bertahan ekstrem berminggu-minggu.", "Kartu pasar Ringkasan. Belum teruji.", ("pasar",)),
    Term("tvl", "TVL & pendapatan protokol", "Dana yang dikunci di protokol DeFi; biaya yang dihasilkan.",
         "MC/TVL · P/F = Market cap ÷ Biaya tahunan",
         "MC/TVL < 1 atau P/F rendah dibanding sejenis = relatif murah (mirip PER untuk saham).",
         "Pendapatan nyata membedakan proyek berguna dari spekulasi.", "TVL bisa menggelembung karena insentif token.",
         "Belum ada di aplikasi (lihat DefiLlama).", ("fundamental",)),
]


# -----------------------------------------------------------------------------
# CRYPTO — tambahan (dikelompokkan di CRYPTO_GROUPS)
# -----------------------------------------------------------------------------
CRYPTO_MORE: List[Term] = [
    Term("spotperp", "Spot vs futures (perpetual)", "Spot = beli koinnya; perpetual = kontrak tanpa jatuh tempo, bisa leverage & short.",
         "Harga perpetual dijaga dekat harga spot lewat funding rate",
         "Pemula: spot dulu. Perpetual menambah risiko likuidasi & biaya funding.",
         "Leverage di perpetual yang menggerakkan funding, OI & squeeze.", "Long perpetual saat funding tinggi = bayar mahal tiap 8 jam.",
         "QuantPulse menyarankan spot (long saja) untuk aturan teruji.", ("pasar",), 1),
    Term("liq", "Likuiditas, order book & slippage", "Seberapa mudah membeli/menjual tanpa menggeser harga.",
         "Slippage = Harga eksekusi − Harga yang terlihat · Spread = Ask − Bid",
         "Koin kecil: order book tipis → beli/jual besar menggeser harga beberapa persen.",
         "Volume harian rendah + market cap kecil = mudah dipompa & dibuang. Pakai limit order, bukan market order.",
         "Volume palsu (wash trading) di bursa kecil.", "Langkah 4 Crypto (nilai transaksi 30 hari).", ("pasar",), 2),
    Term("halving", "Halving Bitcoin & siklus 4 tahun", "Hadiah penambang BTC dipotong separuh tiap 210.000 blok (±4 tahun).",
         "Suplai maksimum 21 juta BTC · Halving terakhir April 2024, berikutnya ±2028",
         "Sejarah: puncak harga besar 12–18 bulan setelah halving — tapi sampelnya hanya 4 kali.",
         "Suplai baru turun → bila permintaan (ETF, stablecoin) tetap, tekanan jual penambang berkurang.",
         "Pola siklus bisa berubah karena ETF & institusi.", "Belum ada di aplikasi.", ("pasar",), 3),
    Term("altseason", "Musim altcoin & korelasi", "Kapan koin selain BTC mengungguli BTC.",
         "Indikasi: BTC.D turun + market cap total naik + ETH/BTC naik",
         "Altcoin biasanya menyusul setelah BTC naik kuat; saat turun, altcoin jatuh lebih dalam.",
         "Crypto berkorelasi dengan saham teknologi AS & berlawanan dengan dolar (DXY) di banyak periode.",
         "Korelasi naik saat panik — semua turun bersama.", "Kartu BTC.D (info).", ("pasar",), 2),
    Term("stabletype", "Jenis stablecoin & risiko depeg", "Koin yang dipatok ±$1.",
         "Dijamin fiat (USDT, USDC) · dijamin crypto (DAI) · algoritmik (berisiko, mis. UST runtuh 2022)",
         "Depeg = harga jauh dari $1 → kepercayaan hilang.",
         "Suplai stablecoin = 'amunisi' untuk membeli koin lain.", "Simpan dana besar di satu stablecoin = risiko terpusat.",
         "Suplai stablecoin (Langkah 2, info).", ("risiko",), 2),
    Term("emission", "Inflasi token, burn & staking", "Penambahan & pengurangan suplai di luar jadwal unlock.",
         "Inflasi tahunan = Token baru per tahun ÷ Suplai beredar · Imbal hasil riil staking ≈ yield staking − inflasi",
         "Yield staking 10% dengan inflasi 10% = nilai riil hampir tidak bertambah.",
         "Burn (pembakaran) mengurangi suplai; berarti hanya bila dibiayai pendapatan nyata.",
         "APY tinggi sering dibayar dengan token baru (dilusi).", "Belum ada di aplikasi.", ("tokenomics",), 2),
    Term("holders", "Konsentrasi pemegang", "Berapa banyak suplai dipegang segelintir dompet.",
         "Porsi 10 dompet terbesar (di luar bursa & kontrak)",
         "Konsentrasi tinggi = risiko dibuang mendadak oleh tim/whale.",
         "Konsentrasi tinggi + unlock dekat + likuiditas tipis = kombinasi paling berbahaya.", "",
         "Belum ada (cek explorer / Arkham).", ("tokenomics",), 3),
    Term("basis", "Basis & premium futures", "Selisih harga futures/perpetual dibanding spot.",
         "Basis tahunan = (Harga futures ÷ Spot − 1) × (365 ÷ hari ke jatuh tempo)",
         "Basis tinggi = permintaan leverage long tinggi (pasar panas); negatif = pesimis.",
         "Sejalan dengan funding rate; basis & funding sama-sama ekstrem = rawan koreksi.", "", "Belum ada.",
         ("derivatif",), 3),
    Term("liqmap", "Peta likuidasi", "Di harga berapa banyak posisi leverage akan dilikuidasi.",
         "Dihitung dari OI & leverage perkiraan (Coinglass)",
         "Harga sering 'tertarik' ke klaster likuidasi besar sebelum berbalik.",
         "Klaster likuidasi long di bawah harga + funding tinggi = target turun.", "Hanya perkiraan.",
         "Belum ada (tautan Coinglass di Langkah 1).", ("derivatif",), 3),
    Term("netflow", "Aliran ke/dari bursa (exchange netflow)", "Koin masuk ke bursa (siap dijual) vs keluar (disimpan).",
         "Netflow = Masuk ke bursa − Keluar dari bursa",
         "Masuk besar = potensi tekanan jual; keluar besar = akumulasi jangka panjang.",
         "Whale memindahkan koin ke bursa + funding tinggi = waspada.", "Perpindahan antar dompet bursa bisa salah dibaca.",
         "Belum ada (CryptoQuant).", ("onchain",), 2),
    Term("etf", "Aliran ETF spot (BTC/ETH)", "Dana masuk/keluar dari ETF Bitcoin & Ethereum spot di AS.",
         "Net flow harian (USD) — sejak Jan 2024 (BTC) & Jul 2024 (ETH)",
         "Arus masuk beruntun = permintaan institusi; keluar beruntun = tekanan.",
         "Sejalan dengan Coinbase premium (permintaan AS).", "Data harian, rilis setelah pasar AS tutup.",
         "Belum ada di aplikasi.", ("onchain",), 2),
    Term("mvrv", "MVRV & realized price", "Harga pasar dibanding rata-rata harga beli seluruh pemegang.",
         "MVRV = Market cap ÷ Realized cap (nilai koin pada harga terakhir berpindah)",
         "Historis BTC: > ±3,5 = terlalu panas; < 1 = di bawah modal rata-rata (sering dekat dasar siklus).",
         "Harga di bawah realized price = mayoritas pemegang rugi → kapitulasi.", "Sinyal siklus panjang, bukan timing 20 hari.",
         "Belum ada (Glassnode/CryptoQuant).", ("onchain",), 3),
    Term("activity", "Aktivitas jaringan & hash rate", "Pemakaian nyata blockchain; keamanan jaringan BTC.",
         "Alamat aktif, jumlah transaksi, biaya jaringan · Hash rate = daya komputasi penambang",
         "Aktivitas & biaya naik = permintaan nyata. Hash rate naik = penambang yakin.",
         "Biaya jaringan = pendapatan protokol → dasar P/F.", "Aktivitas bisa dipompa insentif/airdrop.", "Belum ada.",
         ("onchain",), 3),
    Term("cryptorisk", "Risiko khusus crypto", "Hal yang tidak ada di saham.",
         "Hack/eksploit, depeg, delisting bursa, rug pull, regulasi, kehilangan kunci dompet",
         "Simpan di bursa = risiko bursa; simpan sendiri = risiko kunci hilang.",
         "Berita hack/delisting = red flag besar di Langkah 5 Analisa.", "Tidak ada perlindungan investor seperti di BEI.",
         "Langkah 3 & 5 Crypto (kata kunci berita buruk).", ("risiko",), 1),
]

# -----------------------------------------------------------------------------
# FOREX & EMAS — tambahan (dikelompokkan di FOREX_GROUPS)
# -----------------------------------------------------------------------------
FOREX_MORE: List[Term] = [
    Term("pair", "Pasangan mata uang: base, quote, major/minor/eksotik", "Cara membaca kuotasi.",
         "EUR/USD 1,0850 = 1 EUR bernilai 1,0850 USD · Beli EUR/USD = beli EUR, jual USD",
         "Major (dengan USD) paling likuid & spread kecil; eksotik (USD/IDR, USD/TRY) spread besar.",
         "Pair naik = base menguat ATAU quote melemah — cek keduanya.", "", "Menu Forex & emas.", ("dasar",), 1),
    Term("spread", "Bid/ask, spread & komisi", "Biaya tersembunyi setiap transaksi.",
         "Spread = Ask − Bid (dalam pip) · Biaya = Spread × Nilai pip × Lot",
         "Spread melebar saat rilis berita, pasar sepi (pagi WIB), & akhir pekan.",
         "Trading sering + spread lebar = biaya menggerus keunggulan kecil.", "Spread 'mulai dari 0' sering ditambah komisi.",
         "Banner rilis: hindari masuk tepat saat angka keluar.", ("dasar",), 1),
    Term("swap", "Swap / rollover", "Bunga yang dibayar/diterima bila posisi menginap melewati tengah malam broker.",
         "Swap ≈ Selisih suku bunga kedua mata uang (dikurangi markup broker); Rabu dihitung 3 hari",
         "Beli mata uang berbunga tinggi vs rendah = swap positif (carry).",
         "Swing berhari-hari → swap ikut menentukan untung/rugi.", "Akun swap-free bisa mengenakan biaya lain.", "Belum ada.",
         ("dasar",), 2),
    Term("sessions", "Sesi pasar & jam ramai (WIB)", "Forex buka 24 jam Senin–Jumat, tapi likuiditas berbeda.",
         "Tokyo ±06:00–15:00 · London ±14:00–23:00 · New York ±19:00–04:00 WIB (geser ±1 jam saat musim panas AS/Eropa; WITA +1)",
         "Paling ramai saat London & New York tumpang tindih (±19:00–23:00 WIB). Data AS rilis ±19:30/20:30 WIB.",
         "Pair JPY/AUD bergerak di sesi Asia; EUR/GBP di sesi London.", "Gap harga Senin pagi bila ada berita akhir pekan.",
         "Kalender (jam rilis WITA).", ("dasar",), 2),
    Term("marginlevel", "Margin level, margin call & stop out", "Batas sebelum broker menutup posisi paksa.",
         "Margin level = Ekuitas ÷ Margin terpakai × 100% · Stop out (umum 20–50%, tergantung broker)",
         "Jaga margin level jauh di atas 100%.",
         "Lot besar + leverage tinggi → margin terpakai besar → sedikit gerak berlawanan langsung margin call.",
         "Posisi banyak yang searah (mis. semua short USD) = satu risiko besar.", "Kalkulator lot.", ("risiko",), 1),
    Term("rr", "Risiko per transaksi, R:R & ATR", "Mengukur rugi sebelum masuk.",
         "Lot = (Risiko % × Modal) ÷ (Jarak SL pip × Nilai pip) · R:R = Jarak TP ÷ Jarak SL",
         "Risiko 0,5–1% per transaksi. SL di luar gerak normal (pakai ATR), bukan angka bulat.",
         "Win rate 40% masih untung bila R:R ≥ 2. ATR besar → SL lebar → lot kecil.",
         "Menggeser SL saat rugi menghapus manfaatnya.", "Kalkulator lot & Rencana.", ("risiko",), 1),
    Term("cpi", "Inflasi (CPI, PCE)", "Kenaikan harga barang & jasa.",
         "CPI YoY = Indeks bulan ini ÷ indeks 12 bulan lalu − 1 · Core = tanpa energi & pangan",
         "Pasar melihat KEJUTAN vs perkiraan & angka inti (core).",
         "Inflasi di atas perkiraan → bank sentral lebih ketat → mata uang menguat, emas cenderung turun.", "",
         "Kalender & banner rilis (teruji jam pertama).", ("makro",), 1),
    Term("jobs", "Tenaga kerja (NFP, pengangguran, upah)", "Kesehatan ekonomi AS.",
         "NFP = penambahan pekerjaan non-pertanian, rilis Jumat pertama tiap bulan",
         "NFP kuat + upah naik → ekspektasi bunga naik → USD menguat.",
         "Revisi bulan sebelumnya sering sama penting dengan angka baru.", "Gerak sangat liar di menit pertama.",
         "Uji: NFP salah satu yang paling konsisten di jam pertama (emas 77%).", ("makro",), 1),
    Term("gdppmi", "GDP & PMI", "Pertumbuhan ekonomi & survei aktivitas bisnis.",
         "PMI > 50 = ekspansi, < 50 = kontraksi · GDP QoQ disetahunkan (AS)",
         "PMI lebih cepat (bulanan) & sering lebih menggerakkan pasar daripada GDP.",
         "PMI lemah → ekspektasi pemangkasan bunga → mata uang melemah.", "", "Kalender.", ("makro",), 2),
    Term("guidance", "Panduan bank sentral & dot plot", "Petunjuk arah suku bunga ke depan.",
         "Dot plot Fed = proyeksi suku bunga tiap anggota FOMC (rapat Mar/Jun/Sep/Des)",
         "Hawkish = condong naik/menahan bunga tinggi; dovish = condong turun.",
         "Kata-kata gubernur bisa menggerakkan pasar lebih dari keputusan bunga itu sendiri.",
         "Keputusan yang sudah diperkirakan tidak menggerakkan harga.", "Panel Bank sentral & peluang Fed (futures).",
         ("makro",), 2),
    Term("yields", "Imbal hasil obligasi & imbal hasil riil", "Bunga pasar obligasi pemerintah.",
         "Imbal hasil riil ≈ Imbal hasil nominal − Ekspektasi inflasi",
         "US 10 tahun naik → USD cenderung kuat, emas tertekan.",
         "Selisih imbal hasil 2 tahun antarnegara sering paling dekat dengan arah pair.", "", "Belum ada di aplikasi.",
         ("makro",), 2),
    Term("ca", "Neraca berjalan & neraca dagang", "Aliran uang keluar-masuk dari perdagangan & investasi.",
         "Defisit neraca berjalan = negara butuh modal asing untuk menutup",
         "Negara defisit (termasuk Indonesia) lebih rentan saat dolar menguat.",
         "Harga komoditas ekspor naik → neraca membaik → mata uang (AUD, CAD, IDR) didukung.", "", "Belum ada.",
         ("makro",), 3),
    Term("vix", "VIX & suasana risiko", "Ukuran ketakutan pasar saham AS.",
         "VIX > 25 = gelisah · < 15 = tenang", "VIX melonjak → risk-off → JPY, CHF, USD, emas menguat.",
         "Risk-off juga membuat crypto & IHSG tertekan.", "", "Kartu VIX & Suasana risiko global.", ("sentimen",), 2),
    Term("goldmech", "Emas (XAU/USD): kontrak & penggerak", "Logam mulia yang diperdagangkan seperti mata uang.",
         "1 lot = 100 oz · gerak $1 = $100 per lot · 0,01 lot = $1",
         "Emas naik saat dolar & imbal hasil riil turun, saat krisis/geopolitik, dan saat bank sentral dunia membeli.",
         "Kebalikan DXY & imbal hasil riil; bereaksi kuat pada CPI & NFP.", "Gerak harian $20–50 umum — lot kecil.",
         "Kalkulator lot (XAU), banner rilis (uji emas: reaksi jam pertama 62%).", ("emas",), 1),
]


# -----------------------------------------------------------------------------
# CRYPTO — KATEGORI KOIN (padanan "sektor" di saham)
# Term dipakai ulang: formula = contoh koin · read = yang dilihat · links = penggerak · trap = risiko khas
# -----------------------------------------------------------------------------
CRYPTO_CATEGORIES: List[Term] = [
    Term("c_btc", "Bitcoin — penyimpan nilai", "Aset crypto terbesar; 'emas digital' dengan suplai tetap 21 juta.",
         "Contoh: BTC", "Aliran ETF spot, suplai stablecoin, likuiditas global (suku bunga Fed, DXY), siklus halving.",
         "BTC naik duluan saat dana baru masuk; dominasinya naik saat pasar takut. Paling berkorelasi dengan saham "
         "teknologi AS & berlawanan dengan dolar.",
         "Volatil ±50–80% dari puncak di pasar bearish.", "Skor Kekuatan crypto, kartu BTC.D, konteks pasar crypto.",
         ("kategori",), 1),
    Term("c_l1", "Layer 1 (blockchain smart contract)", "Jaringan utama tempat aplikasi berjalan — seperti 'sistem operasi'.",
         "Contoh: ETH, SOL, BNB, ADA, AVAX, TRX, TON, SUI, APT, NEAR, DOT, ATOM, ALGO, HBAR, ICP, SEI, INJ, EGLD, ETC, "
         "XTZ, VET, NEO, FLOW, KAVA, MINA, IOTA",
         "Pemakaian nyata: alamat aktif, biaya jaringan, TVL di ekosistemnya, stablecoin yang beredar di jaringan, "
         "jumlah pengembang. Inflasi token & unlock.",
         "Biaya jaringan = 'pendapatan' → dasar valuasi (P/F). Ekosistem ramai (DeFi, meme, aplikasi) menarik "
         "permintaan token jaringannya.",
         "Persaingan ketat — L1 lama bisa ditinggal pengguna. FDV jauh di atas market cap pada L1 baru.",
         "Langkah 4 Crypto (suplai CoinGecko), unlock di Langkah 3.", ("kategori",), 1),
    Term("c_l2", "Layer 2 & skalabilitas", "Jaringan di atas L1 (umumnya Ethereum/Bitcoin) agar transaksi murah & cepat.",
         "Contoh: ARB, OP, STRK, IMX, STX (Bitcoin)",
         "Jumlah transaksi & pengguna, biaya yang dibayar ke L1, pangsa di antara L2, jadwal unlock (sering besar).",
         "Tumbuh bersama aktivitas Ethereum; tapi nilai token L2 tidak selalu ikut naik bila pendapatan kecil.",
         "Unlock tim/investor besar & rutin → tekanan jual.", "Unlock (Langkah 3).", ("kategori",), 2),
    Term("c_defi", "DeFi (keuangan terdesentralisasi)", "Bursa, pinjam-meminjam, derivatif & staking tanpa perantara.",
         "Contoh: UNI, AAVE, CRV, COMP, LDO, PENDLE, SNX, DYDX, JUP, 1INCH, RUNE, JTO, ENA",
         "TVL, volume, biaya & pendapatan protokol (P/F), apakah pendapatan dibagi ke pemegang token, utang macet/likuidasi.",
         "Pasar ramai & leverage tinggi → volume & pendapatan DeFi naik. Suku bunga stablecoin menentukan daya tarik.",
         "Risiko hack/eksploit kontrak; token 'governance' tanpa bagian pendapatan.", "Belum ada (DefiLlama).",
         ("kategori",), 1),
    Term("c_oracle", "Oracle & infrastruktur data", "Penyedia data harga/off-chain, penyimpanan, & lapisan data.",
         "Contoh: LINK, PYTH, GRT, FIL, TIA, THETA",
         "Jumlah protokol pengguna, nilai yang diamankan, pendapatan layanan.",
         "Tumbuh bila DeFi & aplikasi tumbuh (permintaan turunan).", "Pendapatan sering kecil dibanding valuasi.",
         "Belum ada.", ("kategori",), 2),
    Term("c_pay", "Pembayaran & koin generasi awal", "Koin untuk transfer nilai / remitansi; termasuk privasi.",
         "Contoh: XRP, XLM, LTC, BCH, DASH, ZEC",
         "Berita regulasi & kemitraan (XRP), likuiditas di bursa, korelasi dengan BTC.",
         "Bergerak mengikuti BTC; kadang melonjak karena berita hukum/ETF.",
         "Koin privasi (ZEC, DASH) rawan delisting di bursa yang patuh regulasi.", "Langkah 3 (berita).",
         ("kategori",), 2),
    Term("c_ai", "AI & komputasi", "Token jaringan untuk komputasi/model AI terdesentralisasi.",
         "Contoh: FET (ASI), TAO, WLD, RENDER",
         "Narasi AI global (saham chip/AI), pemakaian jaringan, unlock & inflasi token.",
         "Sangat terpengaruh berita AI di pasar saham (mis. laporan keuangan produsen chip).",
         "Valuasi didorong narasi; inflasi/unlock tinggi (WLD).", "Langkah 3 (berita).", ("kategori",), 2),
    Term("c_meme", "Meme coin", "Koin tanpa arus kas, nilainya dari komunitas & perhatian.",
         "Contoh: DOGE, SHIB, PEPE, BONK, FLOKI, WIF, ORDI",
         "Volume, perhatian media sosial, listing bursa besar, funding (sering sangat tinggi).",
         "Naik paling kencang di akhir fase bullish ('serakah'), jatuh paling dalam saat risk-off.",
         "Tidak ada nilai fundamental — perlakukan seperti lotre, ukuran sangat kecil.",
         "Skor Kekuatan tetap berlaku, tapi gerak ±20%/hari biasa.", ("kategori",), 1),
    Term("c_game", "Gaming, metaverse & NFT", "Token game, dunia virtual, marketplace NFT, fan token.",
         "Contoh: SAND, MANA, AXS, GALA, APE, IMX, BLUR, CHZ, GMT",
         "Jumlah pemain aktif, volume NFT, unlock token.",
         "Ramai di siklus bullish; banyak yang turun > 90% dari puncak siklus sebelumnya.",
         "Pengguna sering pergi setelah insentif habis.", "Belum ada.", ("kategori",), 3),
    Term("c_rwa", "RWA (aset dunia nyata)", "Tokenisasi obligasi pemerintah, kredit, properti di blockchain.",
         "Contoh: ONDO", "Nilai aset tokenisasi (TVL), imbal hasil obligasi AS, kemitraan institusi.",
         "Suku bunga AS tinggi → produk obligasi tokenisasi menarik.", "Bergantung pada regulasi & kustodian.",
         "Belum ada.", ("kategori",), 3),
]

CRYPTO_CATEGORY_OF: Dict[str, str] = {
    "BTC": "c_btc",
    **{c: "c_l1" for c in ("ETH", "SOL", "BNB", "ADA", "AVAX", "TRX", "TON", "SUI", "APT", "NEAR", "DOT", "ATOM", "ALGO",
                           "HBAR", "ICP", "SEI", "INJ", "EGLD", "ETC", "XTZ", "VET", "NEO", "FLOW", "KAVA", "MINA", "IOTA")},
    **{c: "c_l2" for c in ("ARB", "OP", "STRK", "IMX", "STX", "POL", "MATIC")},
    **{c: "c_defi" for c in ("UNI", "AAVE", "CRV", "COMP", "LDO", "PENDLE", "SNX", "DYDX", "JUP", "1INCH", "RUNE", "JTO",
                             "ENA")},
    **{c: "c_oracle" for c in ("LINK", "PYTH", "GRT", "FIL", "TIA", "THETA")},
    **{c: "c_pay" for c in ("XRP", "XLM", "LTC", "BCH", "DASH", "ZEC")},
    **{c: "c_ai" for c in ("FET", "TAO", "WLD", "RENDER", "RNDR")},
    **{c: "c_meme" for c in ("DOGE", "SHIB", "PEPE", "BONK", "FLOKI", "WIF", "ORDI")},
    **{c: "c_game" for c in ("SAND", "MANA", "AXS", "GALA", "APE", "BLUR", "CHZ", "GMT")},
    "ONDO": "c_rwa",
}

# -----------------------------------------------------------------------------
# FOREX — PROFIL MATA UANG (padanan "sektor": apa yang menggerakkan tiap mata uang)
# formula = bank sentral & data utama · read = karakter · links = korelasi · trap = jebakan
# -----------------------------------------------------------------------------
CURRENCIES: List[Term] = [
    Term("USD", "USD — dolar AS", "Mata uang cadangan dunia; ujung lain dari hampir semua pair.",
         "Fed (FOMC 8×/tahun) · CPI & PCE, NFP & upah, ISM/PMI, klaim pengangguran",
         "Menguat saat data AS kuat (bunga lebih lama tinggi) DAN saat dunia panik (safe haven).",
         "DXY ↑ → EUR/USD, GBP/USD, AUD/USD, emas ↓; USD/JPY, USD/IDR ↑. Imbal hasil obligasi AS 2 tahun paling dekat.",
         "'Kabar buruk = USD naik' saat risk-off, tapi 'kabar buruk = USD turun' saat pasar fokus pada pemangkasan bunga.",
         "Kalender, peluang Fed (futures), banner rilis.", ("mata uang",), 1),
    Term("EUR", "EUR — euro", "Mata uang kedua terbesar; ±58% bobot DXY.",
         "ECB · HICP (inflasi kawasan), PMI, data Jerman (IFO, ZEW), upah",
         "Bergerak mengikuti selisih kebijakan ECB vs Fed.",
         "EUR/USD ≈ kebalikan DXY. Harga energi tinggi menekan ekonomi Eropa → EUR lemah.",
         "Perbedaan antarnegara (Jerman vs Italia) bisa memicu tekanan.", "Kalender & bank sentral.", ("mata uang",), 1),
    Term("JPY", "JPY — yen Jepang", "Safe haven & mata uang pendanaan carry trade.",
         "BoJ · Tokyo CPI, upah (shunto), imbal hasil JGB; risiko intervensi Kementerian Keuangan",
         "Bunga Jepang rendah → yen dipinjam untuk membeli aset berbunga tinggi (carry). Saat panik, carry ditutup → "
         "yen melonjak.",
         "USD/JPY sangat dekat dengan selisih imbal hasil AS–Jepang. Risk-off (VIX ↑) → JPY menguat.",
         "Intervensi pemerintah bisa menggerakkan USD/JPY 2–5 yen dalam hitungan menit.", "Uji: USD/JPY jam pertama 70%.",
         ("mata uang",), 1),
    Term("GBP", "GBP — poundsterling", "Mata uang Inggris, lebih volatil dari EUR.",
         "BoE · CPI Inggris, data tenaga kerja & upah, PMI, kebijakan fiskal (anggaran)",
         "Inflasi jasa Inggris yang lengket membuat BoE cenderung lebih lama ketat.",
         "GBP/USD ikut arah EUR/USD tetapi bereaksi berbeda pada data Inggris. EUR/GBP = selisih ECB vs BoE.",
         "Kejutan politik/fiskal bisa memukul pound tajam.", "Kalender & bank sentral.", ("mata uang",), 2),
    Term("CHF", "CHF — franc Swiss", "Safe haven klasik Eropa.", "SNB · CPI Swiss; SNB bisa intervensi di pasar valas",
         "Menguat saat krisis Eropa/geopolitik. Bunga sangat rendah.", "Bergerak mirip emas & JPY saat risk-off.",
         "SNB tidak suka franc terlalu kuat — bisa menahan penguatan.", "Kalender.", ("mata uang",), 3),
    Term("AUD", "AUD — dolar Australia", "Mata uang komoditas & proksi ekonomi Tiongkok.",
         "RBA · data tenaga kerja & CPI Australia, data Tiongkok (PMI, kredit), harga bijih besi",
         "Mata uang 'risk-on': menguat saat ekonomi global & Tiongkok membaik.",
         "Bijih besi & tembaga ↑ → AUD ↑. Saham global ↑ → AUD ↑. Mirip IDR saat risk-off.",
         "Stimulus Tiongkok bisa membuat AUD melompat sesaat.", "Kalender.", ("mata uang",), 2),
    Term("NZD", "NZD — dolar Selandia Baru", "Mata uang komoditas pertanian kecil.",
         "RBNZ · CPI, tenaga kerja, harga susu (lelang Global Dairy Trade)", "Mirip AUD tapi lebih kecil & likuiditas lebih tipis.",
         "AUD/NZD = selisih kebijakan RBA vs RBNZ.", "Spread lebih lebar di sesi sepi.", "Kalender.", ("mata uang",), 3),
    Term("CAD", "CAD — dolar Kanada", "Mata uang yang terkait minyak & ekonomi AS.",
         "BoC · data tenaga kerja (rilis sama hari dengan NFP), CPI, harga minyak WTI",
         "Minyak ↑ → CAD ↑ (USD/CAD ↓). Ekonomi sangat terikat ke AS (ekspor).",
         "USD/CAD ≈ kebalikan harga minyak dalam banyak periode; kebijakan tarif dagang AS berdampak besar.",
         "Korelasi minyak bisa melemah bila selisih bunga lebih dominan.", "Uji: USD/CAD jam pertama 72%.",
         ("mata uang",), 2),
    Term("IDR", "IDR — rupiah", "Mata uang negara berkembang; peka aliran dana asing.",
         "Bank Indonesia (BI Rate) · neraca dagang, neraca berjalan, inflasi, cadangan devisa; BI aktif intervensi "
         "(spot, DNDF, SBN)",
         "Melemah saat dolar kuat, risk-off, & asing keluar dari saham/obligasi Indonesia.",
         "USD/IDR ↑ → tekanan ke IHSG & saham importir; eksportir komoditas diuntungkan. Harga batu bara/CPO ↑ → neraca "
         "dagang membaik → rupiah didukung.",
         "Intervensi BI membuat gerak rupiah lebih halus dari fundamentalnya.", "Kartu USD/IDR, Langkah 5 risiko (kurs).",
         ("mata uang",), 1),
    Term("XAU", "XAU — emas", "Logam mulia yang diperdagangkan seperti mata uang (terhadap USD).",
         "Penggerak: imbal hasil riil AS, DXY, pembelian bank sentral, geopolitik · Data: CPI, NFP, FOMC",
         "Tidak memberi bunga → menarik saat bunga riil turun & saat krisis.",
         "Kebalikan DXY & imbal hasil riil; reaksi kuat pada CPI & NFP (uji: jam pertama 62%, NFP 77%).",
         "Gerak $20–50 sehari umum — lot kecil (1 lot = 100 oz).", "Banner rilis, kalkulator lot XAU.", ("mata uang",), 1),
]
CURRENCY_BY_CODE: Dict[str, Term] = {t.key: t for t in CURRENCIES}
PAIRS: List[str] = ["EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD", "NZD/USD", "XAU/USD", "EUR/JPY",
                    "GBP/JPY", "EUR/GBP", "AUD/NZD", "AUD/JPY", "USD/IDR"]
PAIR_GROUPS: Dict[str, str] = {
    "Major (dengan USD)": "EUR/USD, GBP/USD, USD/JPY, USD/CHF, AUD/USD, USD/CAD, NZD/USD — paling likuid, spread kecil",
    "Silang (tanpa USD)": "EUR/JPY, GBP/JPY, EUR/GBP, AUD/NZD — mencerminkan selisih dua bank sentral non-AS; spread "
                          "lebih lebar",
    "Komoditas": "AUD, NZD, CAD — ikut harga komoditas & risiko global",
    "Safe haven": "JPY, CHF, USD, emas — menguat saat panik",
    "Negara berkembang": "USD/IDR dan sejenisnya — peka aliran dana asing & dolar; spread besar, jarang untuk trading ritel",
}


def pair_reading(base: str, quote: str) -> str:
    """Kalimat cara membaca satu pair dari profil kedua mata uang."""
    b, q = CURRENCY_BY_CODE.get(base), CURRENCY_BY_CODE.get(quote)
    if not b or not q:
        return ""
    if base == "XAU":
        return ("Beli XAU/USD = bertaruh emas naik terhadap dolar. Emas naik saat imbal hasil riil AS & DXY turun, saat "
                "krisis/geopolitik, dan saat bank sentral dunia membeli; turun saat Fed lebih ketat dari perkiraan.")
    return (f"Beli {base}/{quote} = bertaruh {base} menguat dibanding {quote}. Yang menggerakkan: "
            f"{b.formula.split(' · ')[0]} vs {q.formula.split(' · ')[0]} (selisih arah suku bunga), ditambah "
            f"karakter keduanya. {base}: {b.read} {quote}: {q.read}")

# =============================================================================
# FOREX & EMAS
# =============================================================================
FOREX: List[Term] = [
    Term("pip", "Pip, lot & nilai pip", "Satuan gerak terkecil; ukuran posisi.",
         "Pip = 0,0001 (0,01 untuk pair JPY) · 1 lot standar = 100.000 unit · Nilai pip = ukuran pip × unit "
         "(dalam mata uang kedua)",
         "XXX/USD: 1 lot = $10 per pip; 0,1 lot = $1; 0,01 lot = $0,10. Emas: 1 lot = 100 oz, gerak $1 = $100.",
         "Nilai pip × jarak SL (pip) = rugi bila kena SL → dasar menghitung lot.",
         "Pair silang (EUR/JPY) nilai pipnya perlu dikonversi ke USD.", "Kalkulator lot (Forex & emas).",
         ("dasar",)),
    Term("margin", "Leverage & margin", "Uang jaminan untuk membuka posisi besar.",
         "Margin = Nilai posisi ÷ Leverage",
         "Leverage tinggi bukan berarti lot boleh besar — ukuran posisi tetap dari risiko (±1% modal per SL).",
         "Margin call terjadi saat ekuitas < margin minimum broker.", "", "Kalkulator lot.", ("dasar",)),
    Term("rates", "Selisih suku bunga & bank sentral", "Penggerak utama nilai tukar jangka menengah.",
         "Carry ≈ Bunga mata uang dibeli − Bunga mata uang dijual (swap harian)",
         "Pasar bergerak karena PERUBAHAN ekspektasi suku bunga, bukan levelnya saja.",
         "Data inflasi/tenaga kerja kuat → ekspektasi suku bunga naik → mata uang menguat. Bank sentral hawkish "
         "vs dovish menentukan arah swing.",
         "Kejutan sudah 'dihargai' pasar bila sesuai perkiraan.",
         "Langkah 2 Forex swing (bank sentral) & panel Kalender & bank sentral (peluang Fed dari futures).",
         ("makro",)),
    Term("dxy", "DXY — indeks dolar", "Kekuatan USD terhadap 6 mata uang utama.",
         "Bobot: EUR 57,6% · JPY 13,6% · GBP 11,9% · CAD 9,1% · SEK 4,2% · CHF 3,6%",
         "DXY ↑ → EUR/USD, GBP/USD, emas cenderung ↓; USD/JPY, USD/IDR cenderung ↑.",
         "DXY ↑ biasanya menekan emas, komoditas, rupiah, dan aliran asing ke IHSG.",
         "Didominasi EUR — DXY hampir cermin EUR/USD.", "Kartu pasar & Langkah 3 Forex.", ("makro",)),
    Term("cot", "COT (posisi institusi CFTC)", "Posisi net spekulan besar di futures mata uang AS.",
         "Net % = (Long − Short) ÷ Open interest",
         "Searah tren = konfirmasi; ekstrem (sangat long/short) = rawan berbalik.",
         "Data Selasa, rilis Jumat — tertinggal beberapa hari.", "",
         "Langkah 1 Forex swing. Belum teruji.", ("posisi",)),
    Term("retail", "Sentimen ritel (kontrarian)", "Porsi trader ritel yang long vs short.",
         "Long % ritel", "> 70% long → condong turun; > 70% short → condong naik.",
         "Ritel sering melawan tren → posisi ramai jadi bahan bakar gerakan berlawanan.", "",
         "Langkah 4 Forex swing (Myfxbook — sering diblokir di jaringan Anda).", ("posisi",)),
    Term("news", "Rilis data ekonomi", "CPI, NFP, PMI, keputusan suku bunga.",
         "Kejutan = Aktual − Perkiraan",
         "Uji QuantPulse: arah benar ±62–72% hanya di 1 jam pertama setelah rilis; sebelum rilis 50/50; "
         "sesudah 1 jam acak.",
         "Kejutan inflasi/tenaga kerja → ekspektasi suku bunga → mata uang & emas.",
         "Spread melebar & slip saat rilis.", "Menu Forex: Main cepat (banner rilis) & Kalender. TERUJI (jam pertama).",
         ("data",)),
    Term("safe", "Risk-on / risk-off & korelasi", "Bagaimana mata uang bereaksi saat pasar berani vs takut.",
         "Safe haven: JPY, CHF, USD, emas · Risiko: AUD, NZD, mata uang berkembang (IDR)",
         "Risk-off (VIX ↑) → JPY & CHF menguat, AUD & IDR melemah.",
         "CAD ikut minyak; AUD ikut bijih besi/China; emas ikut kebalikan imbal hasil riil & USD.",
         "Korelasi bisa berubah saat rezim pasar berubah.", "Kartu Suasana risiko global & VIX.", ("makro",)),
]

# =============================================================================
# MAKRO — MENGHUBUNGKAN SEMUA PASAR
# =============================================================================
MACRO: List[Term] = [
    Term("birate", "BI Rate & Fed Funds", "Suku bunga acuan Indonesia & AS.",
         "Selisih bunga IDR − USD memengaruhi aliran dana asing",
         "Fed turun / BI tahan → selisih melebar → rupiah & IHSG cenderung didukung.",
         "Bunga ↓ → KPR & kredit murah → properti & bank (volume kredit) diuntungkan; CoF bank ↓.",
         "Pasar bergerak saat ekspektasi berubah, bukan saat keputusan diumumkan.",
         "Panel Bank sentral & peluang Fed. Regime Lab: aturan seputar FOMC/BI tidak terbukti.", ("makro",)),
    Term("usdidr", "USD/IDR", "Harga dolar dalam rupiah.",
         "Naik = rupiah melemah", "Rupiah melemah cepat (≥ 2%/20 hari) = tekanan untuk saham importir & asing keluar.",
         "Rupiah ↓ → eksportir batu bara/CPO (pendapatan USD) diuntungkan; konsumer & farmasi (bahan impor) "
         "tertekan; emiten utang USD terbebani.",
         "", "Kartu pasar, Langkah 5 risiko (sektor sensitif impor), Regime Lab (aturan rupiah tidak terbukti).",
         ("makro",)),
]

# Tingkat untuk istilah dasar yang sudah ada (1 wajib · 2 penting · 3 tambahan)
_BASIC_LEVEL = {"eps": 1, "per": 1, "pbv": 1, "roe": 1, "roa": 2, "npm": 1, "der": 1, "dy": 1, "fcf": 2, "ev": 3,
                "growth": 1, "foreign": 2, "insider": 2}
STOCK_BASICS = [replace(t, level=_BASIC_LEVEL.get(t.key, 2)) for t in STOCK_BASICS]
_SECTOR_L1 = {"nim", "casa", "npl", "ldr", "car", "asp", "cashcost", "aisc", "marketing"}
_OLD = {k: [replace(t, level=1 if t.key in _SECTOR_L1 else 2) for t in v] for k, v in SECTORS.items()}
# Urutan & nama mengikuti 11 sektor BEI (IDX-IC); 'Konsumer & ritel' & 'Telekomunikasi' lama digabung ke sektor barunya
SECTOR_PARENT: Dict[str, str] = {
    "Bank": "Keuangan", "Multifinance & asuransi": "Keuangan",
    "Batu bara": "Energi", "Minyak & gas": "Energi",
    "Tambang logam (nikel, emas, tembaga)": "Barang baku", "Semen & bahan bangunan": "Barang baku",
    "Konglomerat & otomotif (mis. ASII)": "Perindustrian",
    "Konsumer primer (makanan, rokok, perkebunan)": "Barang konsumen primer",
    "Konsumer non-primer (ritel, otomotif ritel, media)": "Barang konsumen non-primer",
    "Kesehatan": "Kesehatan", "Properti": "Properti & real estat", "Teknologi": "Teknologi",
    "Infrastruktur (telko, menara, tol, konstruksi, utilitas)": "Infrastruktur",
    "Transportasi & logistik": "Transportasi & logistik",
}
SECTORS = {k: (_OLD.get(k) or SECTOR_MORE.get(k, [])) for k in SECTOR_PARENT}
SECTOR_LABEL: Dict[str, str] = {
    "Bank": "Keuangan · Bank", "Multifinance & asuransi": "Keuangan · Multifinance & asuransi",
    "Batu bara": "Energi · Batu bara", "Minyak & gas": "Energi · Minyak & gas",
    "Tambang logam (nikel, emas, tembaga)": "Barang baku · Logam", "Semen & bahan bangunan": "Barang baku · Semen, kimia, kertas",
    "Konglomerat & otomotif (mis. ASII)": "Perindustrian · Konglomerat & otomotif",
    "Konsumer primer (makanan, rokok, perkebunan)": "Konsumer primer", "Konsumer non-primer (ritel, otomotif ritel, media)":
    "Konsumer non-primer", "Kesehatan": "Kesehatan", "Properti": "Properti", "Teknologi": "Teknologi",
    "Infrastruktur (telko, menara, tol, konstruksi, utilitas)": "Infrastruktur", "Transportasi & logistik": "Transportasi",
}

# Contoh saham besar per sektor (perkiraan untuk belajar — sektor resmi lihat profil emiten di idx.co.id)
STOCK_SECTOR: Dict[str, Tuple[str, str]] = {
    **{c: ("Bank", "Bank") for c in ("BBCA", "BBRI", "BMRI", "BBNI", "BRIS", "BBTN", "ARTO", "BNGA", "BDMN", "PNBN")},
    **{c: ("Multifinance & asuransi", "Pembiayaan") for c in ("BFIN", "ADMF", "CFIN")},
    **{c: ("Batu bara", "Batu bara") for c in ("PTBA", "ITMG", "AADI", "BUMI", "HRUM", "INDY", "BSSR")},
    "ADRO": ("Batu bara", "Energi (grup Adaro — batu bara metalurgi, mineral & energi terbarukan)"),
    **{c: ("Minyak & gas", "Minyak & gas") for c in ("MEDC", "PGAS", "AKRA", "ELSA", "ENRG")},
    **{c: ("Tambang logam (nikel, emas, tembaga)", "Logam & mineral") for c in
       ("ANTM", "INCO", "MDKA", "NCKL", "MBMA", "TINS", "AMMN", "BRMS", "PSAB")},
    **{c: ("Semen & bahan bangunan", "Semen") for c in ("SMGR", "INTP")},
    **{c: ("Semen & bahan bangunan", "Kimia / pulp & kertas") for c in ("TPIA", "BRPT", "INKP", "TKIM")},
    "ASII": ("Konglomerat & otomotif (mis. ASII)", "Konglomerat: otomotif, pembiayaan, alat berat & tambang, sawit, "
                                                    "infrastruktur"),
    "UNTR": ("Konglomerat & otomotif (mis. ASII)", "Alat berat, kontraktor tambang, batu bara & emas (anak usaha ASII)"),
    **{c: ("Konsumer primer (makanan, rokok, perkebunan)", "Makanan & minuman / rumah tangga") for c in
       ("UNVR", "ICBP", "INDF", "MYOR", "ULTJ", "CMRY")},
    **{c: ("Konsumer primer (makanan, rokok, perkebunan)", "Rokok") for c in ("GGRM", "HMSP", "WIIM")},
    **{c: ("Konsumer primer (makanan, rokok, perkebunan)", "Pakan & unggas") for c in ("CPIN", "JPFA", "MAIN")},
    **{c: ("Konsumer primer (makanan, rokok, perkebunan)", "Perkebunan sawit") for c in ("AALI", "LSIP", "TAPG", "DSNG")},
    **{c: ("Konsumer primer (makanan, rokok, perkebunan)", "Ritel bahan pokok") for c in ("AMRT", "MIDI")},
    **{c: ("Konsumer non-primer (ritel, otomotif ritel, media)", "Ritel & gaya hidup") for c in
       ("ACES", "MAPI", "MAPA", "ERAA", "RALS")},
    **{c: ("Kesehatan", "Rumah sakit") for c in ("MIKA", "HEAL", "SILO")},
    **{c: ("Kesehatan", "Farmasi") for c in ("KLBF", "TSPC", "KAEF")},
    **{c: ("Properti", "Properti") for c in ("BSDE", "CTRA", "PWON", "SMRA", "ASRI", "DMAS")},
    **{c: ("Teknologi", "Platform digital") for c in ("GOTO", "BUKA", "BELI")},
    **{c: ("Infrastruktur (telko, menara, tol, konstruksi, utilitas)", "Telekomunikasi") for c in ("TLKM", "EXCL", "ISAT")},
    **{c: ("Infrastruktur (telko, menara, tol, konstruksi, utilitas)", "Menara") for c in ("TOWR", "TBIG", "MTEL")},
    "JSMR": ("Infrastruktur (telko, menara, tol, konstruksi, utilitas)", "Jalan tol"),
    **{c: ("Infrastruktur (telko, menara, tol, konstruksi, utilitas)", "Konstruksi") for c in ("WIKA", "PTPP", "ADHI")},
    **{c: ("Infrastruktur (telko, menara, tol, konstruksi, utilitas)", "Utilitas listrik / energi baru") for c in
       ("BREN", "PGEO", "POWR")},
    **{c: ("Transportasi & logistik", "Transportasi & logistik") for c in ("BIRD", "ASSA", "SMDR", "TMAS", "GIAA")},
}
_CRYPTO_L1 = {"mcap", "unlock", "funding", "leverage", "btcd"}
CRYPTO = [replace(t, level=1 if t.key in _CRYPTO_L1 else 2) for t in CRYPTO]
_FX_L1 = {"pip", "margin", "rates", "dxy", "news"}
FOREX = [replace(t, level=1 if t.key in _FX_L1 else 2) for t in FOREX]


def _by(keys: List[str], *pools: List[Term]) -> List[Term]:
    idx = {t.key: t for pool in pools for t in pool}
    return [idx[k] for k in keys if k in idx]


CRYPTO_GROUPS: Dict[str, List[Term]] = {
    "Dasar & pasar": _by(["spotperp", "mcap", "liq", "btcd", "altseason", "halving", "fng"], CRYPTO, CRYPTO_MORE),
    "Tokenomics & fundamental": _by(["unlock", "emission", "holders", "tvl"], CRYPTO, CRYPTO_MORE),
    "Derivatif & leverage": _by(["funding", "oi", "lsr", "leverage", "basis", "liqmap"], CRYPTO, CRYPTO_MORE),
    "On-chain & aliran dana": _by(["stable", "netflow", "etf", "mvrv", "activity"], CRYPTO, CRYPTO_MORE),
    "Risiko": _by(["cryptorisk", "stabletype"], CRYPTO, CRYPTO_MORE),
    "Kategori koin": CRYPTO_CATEGORIES,
}
FOREX_GROUPS: Dict[str, List[Term]] = {
    "Dasar & mekanisme": _by(["pair", "pip", "spread", "swap", "sessions"], FOREX, FOREX_MORE),
    "Ukuran & risiko": _by(["margin", "marginlevel", "rr"], FOREX, FOREX_MORE),
    "Data & bank sentral": _by(["rates", "cpi", "jobs", "gdppmi", "guidance", "yields", "ca", "news"], FOREX, FOREX_MORE),
    "Sentimen & posisi": _by(["dxy", "cot", "retail", "safe", "vix"], FOREX, FOREX_MORE),
    "Emas": _by(["goldmech"], FOREX, FOREX_MORE),
    "Profil mata uang": CURRENCIES,
}
CRYPTO = [t for g in CRYPTO_GROUPS.values() for t in g]
FOREX = [t for g in FOREX_GROUPS.values() for t in g]
MACRO = [replace(t, level=1) for t in MACRO]

STOCK_GROUPS: Dict[str, List[Term]] = {"Valuasi & rasio": STOCK_BASICS, "Laporan keuangan": FIN_STATEMENTS,
                                       "Aksi korporasi": CORP_ACTIONS, "Mekanisme bursa": MARKET_MECH}
LEVEL_LABEL = {1: "Wajib tahu", 2: "Penting", 3: "Tambahan"}

ALL_TERMS: Dict[str, List[Term]] = {**{f"Saham · {k}": v for k, v in STOCK_GROUPS.items()}, **{f"Bank & sektor · {k}": v for k, v in SECTORS.items()},
                                    **{f"Crypto · {k}": v for k, v in CRYPTO_GROUPS.items()},
                                    **{f"Forex · {k}": v for k, v in FOREX_GROUPS.items()}, "Makro": MACRO}

# =============================================================================
# PETA KETERKAITAN (Graphviz DOT) — panah = "memengaruhi"
# =============================================================================
_DOT_STYLE = ('bgcolor="transparent"; rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#1b2639", '
              'color="#3b4a63", fontcolor="#e6edf6", fontname="Inter", fontsize=11]; '
              'edge [color="#7c8aa3", fontcolor="#b4c2d6", fontname="Inter", fontsize=9];')

MAPS: Dict[str, Tuple[str, str]] = {
    "Valuasi saham": ("""digraph { %s
  Pendapatan -> Laba [label="× margin (NPM)"]; Laba -> EPS [label="÷ jumlah saham"];
  EPS -> PER [label="harga ÷"]; Ekuitas -> BVPS; BVPS -> PBV [label="harga ÷"];
  Laba -> ROE; Ekuitas -> ROE [label="÷"]; ROE -> PBV [label="PBV = PER × ROE"]; PER -> PBV;
  Utang -> DER; DER -> ROE [label="leverage ↑"]; DER -> Risiko [label="bunga ↑"];
  ROE -> Pertumbuhan [label="× (1 − payout)"]; Pertumbuhan -> EPS [label="tahun depan"];
  EPS -> Dividen [label="× payout"]; Dividen -> Yield [label="÷ harga"];
}""".replace("%s", _DOT_STYLE),
                      "Laba per saham (EPS) adalah pusatnya: PER membandingkan harga dengan EPS, PBV membandingkan "
                      "harga dengan modal. Keduanya dihubungkan ROE (PBV = PER × ROE) — jadi saham ber-ROE tinggi "
                      "wajar ber-PBV tinggi. Utang menaikkan ROE tapi juga risiko."),
    "Laporan keuangan": ("""digraph { %s
  Pendapatan -> Laba_kotor [label="− HPP"]; Laba_kotor [label="Laba kotor"];
  Laba_kotor -> EBIT [label="− beban usaha"]; EBIT [label="Laba operasi (EBIT)"];
  EBIT -> Laba_bersih [label="− bunga − pajak"]; Laba_bersih [label="Laba bersih"];
  Laba_bersih -> Laba_ditahan [label="− dividen"]; Laba_ditahan [label="Laba ditahan"]; Laba_ditahan -> Ekuitas [label="+"];
  Utang [label="Liabilitas / utang"]; Utang -> Aset; Ekuitas -> Aset [label="Aset = Utang + Ekuitas"];
  Utang -> EBIT [label="beban bunga", style=dashed]; Laba_bersih -> CFO [label="± modal kerja"]; CFO [label="Arus kas operasi"];
  CFO -> FCF [label="− capex"]; FCF -> Dividen; FCF -> Bayar_utang [label=""]; Bayar_utang [label="Bayar utang"];
  Laba_bersih -> EPS [label="÷ saham"]; Ekuitas -> ROE [label="penyebut"]; Laba_bersih -> ROE;
}""".replace("%s", _DOT_STYLE),
                         "Tiga laporan saling menyambung: laba rugi (pendapatan → laba bersih), neraca (aset = utang + "
                         "ekuitas; laba yang ditahan menambah ekuitas tiap tahun), dan arus kas (laba disesuaikan modal "
                         "kerja → arus kas operasi → dikurangi capex = FCF untuk dividen & bayar utang)."),
    "Bank": ("""digraph { %s
  BI_Rate [label="BI Rate"]; BI_Rate -> CoF; CASA -> CoF [label="↑ CASA = ↓ CoF"];
  CoF -> NIM [label="↓"]; Yield_kredit [label="Bunga kredit"]; Yield_kredit -> NIM;
  Kredit -> LDR; DPK -> LDR; LDR -> CoF [label="LDR terlalu tinggi"];
  NIM -> Laba; Kredit -> Laba [label="volume"]; NPL -> CoC [label="pencadangan"]; CoC -> Laba [label="↓"];
  BOPO -> Laba [label="efisiensi"]; Laba -> ROE; CAR -> Kredit [label="ruang tumbuh"];
  ROE -> PBV [label="PBV wajar ≈ (ROE−g)/(COE−g)"]; Coverage -> CoC [label="bantalan"];
}""".replace("%s", _DOT_STYLE),
             "Laba bank = (NIM × kredit) − biaya operasional (BOPO) − pencadangan (CoC). CASA tinggi membuat dana "
             "murah → NIM tebal. NPL naik memaksa pencadangan → laba turun. CAR menentukan seberapa cepat kredit "
             "boleh tumbuh. Akhirnya bank dinilai dengan PBV dibanding ROE."),
    "Batu bara & komoditas": ("""digraph { %s
  Harga_acuan [label="Harga acuan (Newcastle/HBA)"]; Harga_acuan -> ASP; USDIDR [label="USD/IDR"];
  ASP -> Margin; Cash_cost [label="Cash cost"]; Cash_cost -> Margin [label="−"]; Solar -> Cash_cost;
  SR [label="Stripping ratio"]; SR -> Cash_cost; Royalti -> Margin [label="−"];
  Margin -> Laba; Volume -> Laba; USDIDR -> Laba [label="pendapatan USD"]; Laba -> Dividen; Laba -> PER [label="siklikal"];
}""".replace("%s", _DOT_STYLE),
                              "Laba tambang = (harga jual − biaya per ton) × volume. Karena biaya relatif tetap, "
                              "perubahan harga komoditas berdampak berlipat ke laba — PER murah di puncak harga bisa "
                              "menipu."),
    "Crypto derivatif": ("""digraph { %s
  Funding -> Ramai_long [label="tinggi"]; LSR [label="Long/short ritel"]; LSR -> Ramai_long [label="> 60% long"];
  OI [label="Open interest"]; OI -> Leverage; Ramai_long [label="Posisi long ramai"];
  Ramai_long -> Squeeze [label="+ harga turun"]; Leverage -> Squeeze; Squeeze [label="Likuidasi beruntun"];
  Unlock -> Suplai_baru [label="token dilepas"]; Suplai_baru [label="Tekanan jual"];
  Stablecoin -> Likuiditas; Premium [label="Coinbase premium"]; Premium -> Likuiditas [label="permintaan AS"];
  Likuiditas -> Harga; Squeeze -> Harga [label="↓"]; Suplai_baru -> Harga [label="↓"]; BTCD [label="BTC.D ↑"]; BTCD -> Altcoin [label="kalah dari BTC"];
}""".replace("%s", _DOT_STYLE),
                         "Harga crypto jangka pendek banyak digerakkan leverage: funding tinggi + mayoritas long + OI "
                         "tinggi = bahan bakar likuidasi turun. Likuiditas baru (stablecoin, permintaan AS) mendorong "
                         "naik; unlock token menambah suplai yang dijual."),
    "Crypto suplai & permintaan": ("""digraph { %s
  Unlock [label="Unlock token"]; Emisi [label="Emisi / inflasi token"]; Burn [label="Burn"];
  Unlock -> Suplai [label="+"]; Emisi -> Suplai [label="+"]; Burn -> Suplai [label="−"]; Staking -> Suplai [label="dikunci −"];
  Suplai [label="Suplai beredar"]; Suplai -> Harga [label="↑ suplai = tekanan"];
  ETF [label="Aliran ETF"]; Stable [label="Suplai stablecoin"]; Aktivitas [label="Pemakaian & biaya jaringan"];
  ETF -> Permintaan; Stable -> Permintaan; Aktivitas -> Permintaan; Permintaan -> Harga [label="↑"];
  Netflow [label="Koin masuk bursa"]; Netflow -> Harga [label="siap dijual"];
  Halving -> Emisi [label="BTC: emisi ÷2"]; Harga -> MVRV [label="vs harga beli rata-rata"];
}""".replace("%s", _DOT_STYLE),
                                   "Harga jangka menengah = suplai vs permintaan. Suplai bertambah dari unlock & emisi "
                                   "(dikurangi burn & staking). Permintaan datang dari ETF, stablecoin baru, dan pemakaian "
                                   "nyata. Koin yang mengalir ke bursa adalah suplai yang siap dijual."),
    "Emas": ("""digraph { %s
  Fed [label="Ekspektasi bunga Fed"]; Fed -> Yield_riil [label="↑"]; Yield_riil [label="Imbal hasil riil AS"];
  Inflasi -> Yield_riil [label="ekspektasi ↑ = riil ↓"]; Yield_riil -> Emas [label="↓"];
  DXY -> Emas [label="↓"]; Fed -> DXY [label="↑"]; Krisis [label="Krisis / geopolitik"]; Krisis -> Emas [label="safe haven ↑"];
  BS [label="Pembelian bank sentral"]; BS -> Emas [label="↑"]; Data [label="CPI / NFP"]; Data -> Fed [label="kejutan"];
}""".replace("%s", _DOT_STYLE),
             "Emas tidak memberi bunga, jadi bersaing dengan imbal hasil riil: bunga riil naik → emas kurang menarik. "
             "Dolar kuat juga menekan emas. Krisis & pembelian bank sentral mendorong naik."),
    "Forex & emas": ("""digraph { %s
  Data [label="Inflasi / tenaga kerja"]; Data -> Ekspektasi [label="kejutan"]; Ekspektasi [label="Ekspektasi suku bunga"];
  Bank_sentral [label="Bank sentral"]; Bank_sentral -> Ekspektasi; Ekspektasi -> Selisih [label="vs negara lain"];
  Selisih [label="Selisih bunga"]; Selisih -> Kurs [label="carry & aliran dana"];
  Risiko [label="Risk-off (VIX ↑)"]; Risiko -> Safe [label="JPY, CHF, USD ↑"]; Risiko -> EM [label="AUD, IDR ↓"];
  DXY -> Emas [label="↓"]; Yield_riil [label="Imbal hasil riil AS"]; Yield_riil -> Emas [label="↓"];
  COT -> Kurs [label="posisi besar"]; Ritel -> Kurs [label="kontrarian"]; DXY -> IHSG [label="asing keluar"];
}""".replace("%s", _DOT_STYLE),
                     "Mata uang digerakkan perubahan ekspektasi suku bunga (dipicu data & bank sentral) dan suasana "
                     "risiko. Emas bergerak berlawanan dengan dolar & imbal hasil riil. Dolar kuat juga menekan rupiah "
                     "dan IHSG lewat aliran asing."),
}

# =============================================================================
# CARA MENGANALISA (alur) — dihubungkan ke langkah di aplikasi
# =============================================================================
WORKFLOWS: Dict[str, List[Tuple[str, str]]] = {
    "Saham IDX": [
        ("Mulai dari Keputusan (teruji)", "Hanya ✅ Kandidat (Skor Kekuatan Q4/Q5) yang dipertimbangkan. Q5 historis 56% "
         "kali di atas median saham lain dalam 20 hari."),
        ("Pahami bisnisnya", "Sektor apa? Apa penggerak labanya? Bank → NIM, NPL, kredit. Batu bara → harga & cash cost. "
         "Konsumer → volume & margin."),
        ("Mahal atau murah?", "PER & PBV dibanding sektor dan sejarahnya sendiri. Cek PBV vs ROE (PBV = PER × ROE)."),
        ("Labanya berkualitas?", "ROE stabil, arus kas operasi ≥ laba, utang wajar (DER), pertumbuhan EPS."),
        ("Siapa yang membeli?", "Insider (Langkah 1) & asing (Langkah 2) — konfirmasi, bukan sinyal utama."),
        ("Apa pemicunya?", "Katalis bertanggal (dividen, RUPS, akuisisi, laporan kuartal) — Langkah 3."),
        ("Apa yang bisa salah?", "Rupiah, suku bunga, harga komoditas, red flag (Langkah 5) — ini sinyal keluar."),
        ("Ukuran & keluar", "SL 1,5×ATR, risiko 0,5–1% modal, jual hari ke-20 — Rencana & lot."),
    ],
    "Crypto": [
        ("Keputusan (teruji)", "✅ Kandidat Q4/Q5; Q5 historis 54% kali di atas median koin lain, tapi rata-rata didorong "
         "segelintir koin meroket → banyak posisi kecil."),
        ("Kondisi pasar", "Tren BTC, BTC.D, Fear & Greed. Aturan 'jangan beli saat BTC turun ≥10%/20 hari' sudah diuji ulang dan gugur — bukan alasan menunda beli."),
        ("Leverage di pasar", "Funding, rasio long/short, OI — hindari saat long sangat ramai."),
        ("Tokenomics", "MC/FDV & jadwal unlock — suplai baru = tekanan jual."),
        ("Aliran dana", "Akun top, taker, premium Coinbase, stablecoin."),
        ("Ukuran", "Separuh ukuran saham, SL 3×ATR, tanpa leverage tinggi."),
    ],
    "Forex": [
        ("Pilih gaya", "Main cepat: hanya jam pertama setelah rilis data (teruji). Swing: belum ada alat teruji."),
        ("Suku bunga", "Bank sentral mana yang lebih hawkish? Selisih ekspektasi menentukan arah swing."),
        ("Dolar & risiko", "DXY, VIX — risk-off menguatkan JPY/CHF/USD."),
        ("Posisi", "COT (searah tren = konfirmasi), ritel (kontrarian)."),
        ("Ukuran", "Nilai pip × jarak SL = rugi; lot kecil, risiko ≤1% modal."),
    ],
}

# =============================================================================
# PANDUAN SINGKAT untuk laporan Analisa (dipanggil app.render_stock_report)
# =============================================================================
_YAHOO_SECTOR = (("bank", "Bank"), ("insurance", "Multifinance & asuransi"), ("credit", "Multifinance & asuransi"),
                 ("financial", "Bank"), ("coal", "Batu bara"), ("oil", "Minyak & gas"), ("energy", "Batu bara"),
                 ("basic materials", "Tambang logam (nikel, emas, tembaga)"),
                 ("industrials", "Konglomerat & otomotif (mis. ASII)"),
                 ("consumer defensive", "Konsumer primer (makanan, rokok, perkebunan)"),
                 ("consumer cyclical", "Konsumer non-primer (ritel, otomotif ritel, media)"),
                 ("healthcare", "Kesehatan"), ("real estate", "Properti"), ("technology", "Teknologi"),
                 ("communication", "Infrastruktur (telko, menara, tol, konstruksi, utilitas)"),
                 ("utilities", "Infrastruktur (telko, menara, tol, konstruksi, utilitas)"),
                 ("transport", "Transportasi & logistik"))


def _short(text: str, n: int = 170) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def guide_for(asset_class: str, code: str, sector_hint: str = "") -> Optional[Dict[str, Any]]:
    """Panduan ringkas untuk satu aset: judul, penjelasan, 2–3 hal wajib dicek, dan tujuan di menu Belajar.
    None bila tidak ada panduan."""
    code = (code or "").upper().replace(".JK", "").replace("/", "").replace("=X", "")
    if asset_class == "IDX":
        sec, biz, est = None, "", False
        if code in STOCK_SECTOR:
            sec, biz = STOCK_SECTOR[code]
        else:
            h = (sector_hint or "").lower()
            sec = next((v for k, v in _YAHOO_SECTOR if k in h), None)
            biz, est = (sector_hint or ""), True
        if not sec or sec not in SECTORS:
            return None
        terms = [t for t in SECTORS[sec] if t.level == 1][:3] or SECTORS[sec][:2]
        return {"title": f"Sektor {SECTOR_LABEL.get(sec, sec)}",
                "sub": (biz + (" (perkiraan dari klasifikasi Yahoo)" if est else "")).strip(),
                "items": [(t.name, _short(t.read or t.short)) for t in terms],
                "extra": "Plus rasio umum: PER, PBV, ROE, DER, dividen — dibandingkan dengan saham sesektor.",
                "tab": "Sektor", "widget": ("lc_code", code if code in STOCK_SECTOR else None)}
    if asset_class == "CRYPTO":
        base = code.replace("USDT", "") if code.endswith("USDT") and code != "USDT" else code
        key = CRYPTO_CATEGORY_OF.get(base)
        cat = next((t for t in CRYPTO_CATEGORIES if t.key == key), None)
        if cat is None:
            return None
        return {"title": f"Kategori {cat.name}", "sub": cat.short,
                "items": [("Yang dilihat", _short(cat.read, 200)), ("Penggerak", _short(cat.links, 200)),
                          ("Risiko khas", _short(cat.trap, 160))],
                "extra": "Plus untuk semua koin: funding & long/short (leverage), MC/FDV & unlock (suplai).",
                "tab": "Crypto", "widget": ("lc_coin", base)}
    if asset_class == "FOREX":
        base, quote = code[:3], code[3:6]
        b, q = CURRENCY_BY_CODE.get(base), CURRENCY_BY_CODE.get(quote)
        if not b or not q:
            return None
        pair = f"{base}/{quote}"
        return {"title": f"Pair {pair}", "sub": _short(pair_reading(base, quote), 260),
                "items": [(b.name, _short(b.formula, 150)), (q.name, _short(q.formula, 150)),
                          ("Korelasi", _short(b.links, 170))],
                "extra": "", "tab": "Forex & emas", "widget": ("lc_pair_look", pair if pair in PAIRS else None)}
    return None


__all__ = ["Term", "STOCK_BASICS", "SECTORS", "CRYPTO", "FOREX", "MACRO", "ALL_TERMS", "MAPS", "WORKFLOWS"]
