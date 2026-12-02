# Perhitungan manual VSM

Query: **bea meterai dokumen**

## 1. Preprocessing query

- case_folding: `bea meterai dokumen`
- normalisasi: `bea meterai dokumen`
- tokenisasi: `['bea', 'meterai', 'dokumen']`
- stopword_removal: `['bea', 'meterai', 'dokumen']`
- stemming: `['bea', 'meterai', 'dokumen']`

## 2. DF dan IDF (N = 150 dokumen)

| term | DF | IDF = log10(N/DF) |
|---|---|---|
| bea | 17 | log10(150/17) = 0.9456 |
| meterai | 7 | log10(150/7) = 1.3310 |
| dokumen | 6 | log10(150/6) = 1.3979 |

## 3. TF dan bobot W = TF x IDF

| term | TF q | W q | TF D124 | W D124 | TF D125 | W D125 | TF D126 | W D126 |
|---|---|---|---|---|---|---|---|---|
| bea | 1 | 0.9456 | 7 | 6.6195 | 7 | 6.6195 | 4 | 3.7826 |
| meterai | 1 | 1.3310 | 7 | 9.3170 | 31 | 41.2608 | 16 | 21.2959 |
| dokumen | 1 | 1.3979 | 0 | 0.0000 | 1 | 1.3979 | 0 | 0.0000 |

## 4. Cosine similarity

|q| = akar(jumlah Wq^2) = 2.1494

|d| dihitung dari bobot **semua** term di dokumen, bukan hanya term query.

| dokumen | Wq . Wd | abs(d) | cosine manual | skor program |
|---|---|---|---|---|
| D124 | 18.6605 | 13.5018 | 0.6430 | 0.6430 |
| D125 | 63.1317 | 51.5142 | 0.5702 | 0.5702 |
| D126 | 31.9216 | 27.1046 | 0.5479 | 0.5479 |

Judul dokumen:

- D124: Peraturan Menteri Keuangan Nomor 151 Tahun 2021 tentang Penetapan Pemungut Bea Meterai dan Tata Cara Pemungutan, Penyetoran, dan Pelaporan Bea Meterai
- D125: Peraturan Menteri Keuangan Nomor 134 Tahun 2021 tentang Pembayaran Bea Meterai, Ciri Umum dan Ciri Khusus pada Meterai Tempel, Kode Unik dan Keterangan Tertentu pada Meterai Elektronik, Meterai dalam Bentuk Lain, dan Penentuan Keabsahan Meterai, serta Pemeteraian Kemudian
- D126: Peraturan Menteri Keuangan Nomor 4 Tahun 2021 tentang Pembayaran Bea Meterai, Ciri Umum dan Ciri Khusus Meterai Tempel, Meterai dalam Bentuk Lain, dan Penentuan Keabsahan Meterai, serta Pemeteraian Kemudian