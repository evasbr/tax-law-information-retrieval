# Sistem Temu Kembali Peraturan Perpajakan Indonesia

Aplikasi ini mencari peraturan pajak Indonesia dengan dua model.
Model pertama adalah Boolean Retrieval dengan operator AND, OR, dan NOT.
Model kedua adalah Vector Space Model dengan bobot TF-IDF dan Cosine Similarity.
Koleksinya berisi 150 peraturan (UU, PP, PMK, KMK, PER DJP) dari pajak.go.id.
Asal dan cara pengumpulan dataset dijelaskan di [data/SUMBER_DATASET.md](data/SUMBER_DATASET.md).

## Instalasi dan menjalankan

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```

Aplikasi terbuka di http://localhost:8501.
Pembukaan pertama membangun index dulu, sekitar 1 detik kalau `data/stem_cache.json` ada.
Tanpa file cache itu, stemming Sastrawi butuh sekitar 30–45 detik.

## Struktur file

| File | Isi |
|---|---|
| `ir/preprocess.py` | Case folding, normalisasi singkatan pajak, tokenisasi, stopword removal, stemming |
| `ir/boolean_model.py` | Inverted index dan pencarian Boolean (AND, OR, NOT) |
| `ir/vsm.py` | TF, DF, IDF, bobot TF-IDF, cosine similarity, ranking, tie-breaking |
| `ir/engine.py` | Memuat dataset dan membangun kedua model |
| `app.py` | Antarmuka Streamlit |
| `evaluate.py` | Evaluasi dengan query uji (P@5, P@10, Recall@10, MAP@10, MRR) |
| `manual_calc.py` | Perhitungan TF-IDF dan cosine langkah demi langkah |
| `data/peraturan_pajak.csv` | Dataset: `id, judul, jenis, nomor, tahun, isi, sumber` |
| `data/queries.csv` | 12 query uji, versi VSM dan versi Boolean |
| `data/qrels.csv` | Penilaian relevansi (1 = relevan, 0 = tidak) |
| `results/` | Hasil evaluasi, analisis error, perhitungan manual |

## Aturan penting di sistem ini

- **Teks yang diindeks adalah judul ditambah isi.** Isi berupa bagian "Tentang" dan "Menimbang" dari setiap peraturan.
- **Singkatan pajak dinormalisasi.** Contohnya "PPh" menjadi "pajak penghasilan", dan "PPh 22" menjadi "pajak penghasilan pasal_22". Daftar lengkapnya ada di `TAX_ABBREVIATIONS` di `ir/preprocess.py`.
- **Dua kata dikecualikan dari stemming Sastrawi.** Sastrawi mengubah "perpajakan" menjadi "paja", jadi "perpajakan" dan "perpajakannya" langsung dipetakan ke "pajak" (`STEM_EXCEPTIONS` di `ir/preprocess.py`).
- **Rumus bobot adalah TF x IDF.** TF adalah jumlah kemunculan kata, dan IDF = log10(N/DF).
- **Skor sama diurutkan berdasarkan ID dokumen.** Ini aturan tie-breaking, supaya urutan hasil selalu sama.
- **Boolean tidak memberi skor bertingkat.** Semua dokumen yang cocok bernilai 1 dan diurutkan berdasarkan ID.
- **Prioritas operator Boolean adalah NOT, lalu AND, lalu OR.** Tanda kurung belum didukung.

## Contoh query

| Metode | Query |
|---|---|
| VSM | `pph pasal 22 impor barang` |
| VSM | `bea meterai atas dokumen` |
| VSM | `insentif pajak pandemi covid` |
| Boolean | `ppn AND impor` |
| Boolean | `keberatan OR banding` |
| Boolean | `pajak penghasilan NOT final` |

## Evaluasi

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe manual_calc.py "bea meterai dokumen"
```

**Kriteria relevansi:** dokumen dinilai relevan kalau pokok bahasan peraturannya (judul atau bagian "Tentang") mengatur topik query secara langsung.
Dokumen yang hanya menyebut kata yang sama tanpa mengatur topik itu dinilai tidak relevan.

**Cara penilaian (pooling):** untuk setiap query, gabungan Top-10 VSM dan Top-10 Boolean dinilai satu per satu.
Totalnya 135 pasangan query–dokumen.
Dokumen di luar pool dianggap tidak relevan.

Hasil rata-rata atas 12 query:

| Metode | P@5 | P@10 | Recall@10 | MAP@10 | MRR |
|---|---|---|---|---|---|
| Boolean | 0.400 | 0.258 | 0.608 | 0.565 | 0.875 |
| VSM | 0.650 | 0.408 | 0.976 | 0.889 | 0.944 |

**Keterbatasan evaluasi:**
- **Recall@10 adalah perkiraan.** Dokumen relevan yang tidak masuk Top-10 kedua model tidak pernah dinilai, sehingga Recall@10 cenderung terlalu tinggi.
- **P@10 dibatasi jumlah dokumen relevan.** Query Q06 dan Q12 hanya punya 1 dokumen relevan, jadi P@10 maksimalnya 0,1.
- **Urutan hasil Boolean tidak bermakna.** Boolean diurutkan berdasarkan ID, jadi nilai P@k Boolean bergantung pada urutan ID dokumen.

## Deploy ke Streamlit Community Cloud

1. Upload folder ini ke repo GitHub. File `data/stem_cache.json` ikut di-commit supaya aplikasi cepat terbuka.
2. Buka share.streamlit.io, pilih repo tersebut, lalu isi main file dengan `app.py`.

## Penggunaan AI

Kode dan pengumpulan dataset dibantu oleh Claude (asisten AI).
Draf penilaian relevansi di `data/qrels.csv` juga dibuat dengan bantuan AI berdasarkan judul peraturan, lalu diperiksa oleh kelompok.
