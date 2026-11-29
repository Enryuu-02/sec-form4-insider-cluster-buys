# Form 4 insider purchases & cluster-buy signals (US, 2022–2026 Q3)

Dataset publik turunan dari **SEC Insider Transactions Data Sets** (Form 3/4/5,
kuartalan). Isinya hanya transaksi **open-market purchase** (kode `P`, acquired)
oleh insider emiten AS, plus sinyal **cluster buy** (≥2 insider berbeda membeli
di emiten yang sama dalam 10 hari).

- Sumber mentah: https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
- Lisensi data: dokumen SEC = domain publik. Kode: MIT.
- **Bukan nasihat investasi.** Tidak ada harga saham di sini.

## File

| File | Isi |
|---|---|
| `data/purchases.parquet` | satu baris per (filing × insider); kolom: `acc, trade_date, shares, price, filed, doc, issuer_cik, issuer, ticker, owner_cik, owner, rel, title, value` |
| `data/clusters.parquet` | sinyal cluster: `issuer_cik, ticker, issuer, signal_date, n_insiders, total_value, insiders, titles` |
| `data/events_clusters.parquet` | hasil event study: entry date, return & excess return 21/63 hari bursa |
| `data/events_singles.parquet` | baseline: pembelian yang bukan cluster |

## Metode

1. Ambil `NONDERIV_TRANS` kode `P` + `TRANS_ACQUIRED_DISP_CD=A`, join `SUBMISSION`
   (document type 4/4-A) dan `REPORTINGOWNER`.
2. Buang transaksi mustahil: harga ≤0 atau >$100k, nilai >$1B, filing >30 hari
   setelah tanggal transaksi.
3. Cluster: ≥2 `RPTOWNERCIK` **dan** ≥2 accession number berbeda, `TRANS_DATE`
   dalam 10 hari kalender. Syarat accession mencegah joint filer (Berkshire +
   Buffett, PIF + Ayar) dihitung sebagai dua insider — mereka satu keputusan ekonomi.
4. Point-in-time: sinyal baru dianggap diketahui pada **tanggal filing** yang
   melengkapi cluster, bukan tanggal transaksi. Entry = close hari bursa
   berikutnya. Satu sinyal per emiten per 30 hari.

## Investasi jangka panjang (beli & pegang)

Pertanyaan "apakah investasi ini berhasil beberapa tahun ke depan" diuji terpisah
(`bt5.py`): entry sama (close T+1 setelah filing), lalu **dipegang** 1 tahun,
3 tahun, dan sampai akhir data (2026-11-25, rata-rata 2,5 tahun).

| Horizon | n | Return saham (mean / median) | SPY di jendela sama | CAGR median saham | CAGR SPY | Kalah dari SPY |
|---|---|---|---|---|---|---|
| 1 tahun | 4.888 | +12,6% / +0,4% | +16,7% | +0,4% | +17,3% | 67% |
| 3 tahun | 2.526 | +48,8% / +5,6% | +62,3% | +1,8% | +18,8% | 77% |
| sampai akhir | 6.013 | +23,7% / +0,3% | +41,6% | +0,2% | +13,3% | 68% |

Excess vs SPY: −4,1% (1 thn, t −2,93), −13,5% (3 thn, t −0,98), −17,9%
(sampai akhir, t −6,20). Baseline pembelian tunggal lebih buruk lagi
(−22,9% sampai akhir).

Bacaan jujur: **pasar AS naik, tapi saham yang dibeli insider tidak naik bersama
pasar.** Return absolutnya positif (+23,7% rata-rata) karena pasar naik, tetapi
median sahamnya cuma +0,3% dalam 2,5 tahun sementara SPY +41,6% — angka rata-rata
ditarik sedikit pemenang besar. 68% pembelian cluster kalah dari beli SPY pasif.

Sebaliknya dibanding **saham biasa** universe yang sama, cluster menang jelas
(+26,6 pp sampai akhir; median +4,4 pp): sinyal ini memilih saham yang lebih baik
dari rata-rata, tapi seluruh universe-nya (small cap 2022–2026) kalah dari indeks.
Pilihan benchmark yang menentukan kesimpulan: vs saham biasa menang, vs beli-index
kalah. Uang yang bisa dibelanjakan hanya yang kedua.

## Hasil backtest (2022-01 → 2026-11)

Sinyal 8.199 cluster; 6.013 punya harga (73%). Baseline 49.706 single purchase.
Entry = close hari bursa setelah filing (point-in-time), biaya 20 bps round-trip.
Excess return = return saham − return benchmark pada jendela identik.

| Ukuran | 21 hari | 63 hari |
|---|---|---|
| Cluster vs SPY | +0,19% (t −0,76) | −0,34% (t −0,64) |
| Cluster vs SPY, net biaya | −0,01% | −0,54% |
| Single vs SPY | −0,80% (t −8,44) | −1,46% (t −8,48) |
| Cluster vs median saham universe | +1,51% (t bulanan +3,34) | +3,59% (t bulanan +4,84) |
| Single vs median saham universe | +0,54% | +2,48% (t bulanan +4,73) |
| Cluster − single (selisih) | +1,15 pp (t +2,98) | +1,03 pp (t +1,54) |

Median excess vs SPY negatif (−1,20% / −3,86%); mean positif kecil berasal dari
ekor kanan (q95 +48%). t-stat di atas dihitung dari rata-rata bulanan entry karena
event 63 hari saling tumpang tindih.

**Kesimpulan: tidak ada edge yang bisa dieksekusi.** Excess nol/negatif vs SPY
setelah biaya. Keunggulan vs "median saham" juga dimiliki pembelian tunggal →
itu faktor ukuran/likuiditas, bukan sinyal cluster. Selisih cluster − single tipis
(+1 pp di 21 hari) dan tidak bertahan di 63 hari.

## Reproduksi

`bt.py` (event study dasar) → `bt2.py` (benchmark universe) → `bt3.py` (benchmark
median saham, jendela identik) → `bt4.py` (uji selisih + sebaran ekor).
Butuh close harian dari API Nasdaq (tidak disertakan, lihat "Batas").

## Batas yang diketahui

- Harga saham **tidak** disertakan (data Nasdaq proprietary). Backtest
  memakai close harian dari API Nasdaq; emiten delisted/OTC tidak punya harga
  → survivorship bias, jumlahnya dilaporkan di laporan.
- Form 4 bisa salah ketik; filter di atas membuang yang ekstrem, bukan semuanya.
- Cluster ≠ keyakinan: pembelian bisa karena kompensasi/pajak, bukan sinyal.
- 10% owner dan dana bisa muncul sebagai beberapa entitas terkait yang lolos
  filter accession.
