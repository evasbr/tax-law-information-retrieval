"""Text preprocessing untuk dokumen peraturan pajak dan query.

Urutan tahapan:
1. Case folding   : semua huruf jadi kecil.
2. Normalisasi    : singkatan pajak diganti kepanjangannya ("pph" -> "pajak penghasilan"),
                    dan "pasal 21" digabung jadi satu token "pasal_21".
3. Tokenization   : teks dipecah jadi kata (huruf, angka, garis bawah).
4. Stopword removal: kata umum ("yang", "dan", "atas") dibuang (daftar Sastrawi).
5. Stemming       : kata dikembalikan ke kata dasar ("perpajakan" -> "pajak") dengan Sastrawi.

Setiap tahap bisa dilihat hasilnya lewat preprocess_steps(), untuk ditampilkan di laporan dan UI.
"""

import json
import re
from pathlib import Path

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Singkatan yang sering muncul di peraturan pajak, diganti dengan kepanjangannya.
# Tujuannya: query "pph" dan dokumen yang menulis "pajak penghasilan" tetap bertemu.
TAX_ABBREVIATIONS = {
    "pph": "pajak penghasilan",
    "ppn": "pajak pertambahan nilai",
    "ppnbm": "pajak penjualan atas barang mewah",
    "pbb": "pajak bumi dan bangunan",
    "bphtb": "bea perolehan hak atas tanah dan bangunan",
    "kup": "ketentuan umum dan tata cara perpajakan",
    "npwp": "nomor pokok wajib pajak",
    "nik": "nomor induk kependudukan",
    "spt": "surat pemberitahuan",
    "wp": "wajib pajak",
    "pkp": "pengusaha kena pajak",
    "bkp": "barang kena pajak",
    "jkp": "jasa kena pajak",
    "skp": "surat ketetapan pajak",
    "umkm": "usaha mikro kecil dan menengah",
    "hpp": "harmonisasi peraturan perpajakan",
    "pps": "program pengungkapan sukarela",
    "pdrd": "pajak daerah dan retribusi daerah",
    "pmk": "peraturan menteri keuangan",
    "djp": "direktorat jenderal pajak",
    "uu": "undang undang",
    "pp": "peraturan pemerintah",
}

_stemmer = StemmerFactory().create_stemmer()
# Stopword = daftar Sastrawi + kata yang muncul di hampir semua peraturan tapi tidak membedakan
# isinya ("Perubahan atas ...", "Menimbang: a. bahwa ..."). Kata "atas" tidak ada di daftar Sastrawi.
DOMAIN_STOPWORDS = {"atas", "tentang", "menimbang", "huruf", "menetapkan"}
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) | DOMAIN_STOPWORDS

# Stemming Sastrawi lambat (puluhan detik untuk 150 dokumen). Hasil tiap kata disimpan
# di memori dan di file data/stem_cache.json, supaya build berikutnya cepat.
# Isi cache sama persis dengan hasil Sastrawi; menghapus file ini hanya membuat build lambat lagi.
STEM_CACHE_FILE = Path(__file__).resolve().parent.parent / "data" / "stem_cache.json"
_stem_cache = json.loads(STEM_CACHE_FILE.read_text(encoding="utf-8")) if STEM_CACHE_FILE.exists() else {}


# Kata yang salah di-stem oleh Sastrawi. Sastrawi mengubah "perpajakan" menjadi "paja",
# sehingga dokumen yang menulis "perpajakan" tidak cocok dengan query "pajak".
# Daftar ini diperiksa sebelum Sastrawi dan sebelum cache.
STEM_EXCEPTIONS = {
    "perpajakan": "pajak",
    "perpajakannya": "pajak",
}


def save_stem_cache():
    STEM_CACHE_FILE.write_text(json.dumps(_stem_cache, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def case_folding(text):
    return str(text).lower()


def normalize(text):
    # "PPh Pasal 21" / "pph 21" -> "pph pasal_21"
    text = re.sub(r"\bpph\s*(?:pasal\s*)?(\d+[a-z]?)\b", r"pph pasal_\1", text)
    # "pasal 4 ayat (2)" -> "pasal_4 ayat_2"
    text = re.sub(r"\bpasal\s+(\d+[a-z]?)\b", r"pasal_\1", text)
    text = re.sub(r"\bayat\s*\(?(\d+)\)?", r"ayat_\1", text)
    # Ganti singkatan dengan kepanjangannya (hanya kata utuh).
    for short, long in TAX_ABBREVIATIONS.items():
        text = re.sub(rf"\b{short}\b", long, text)
    return text


def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text)


def remove_stopwords(tokens):
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def stem_word(word):
    # Token berisi angka atau garis bawah ("pasal_21", "2023") tidak di-stem.
    if any(char.isdigit() for char in word) or "_" in word:
        return word
    if word in STEM_EXCEPTIONS:
        return STEM_EXCEPTIONS[word]
    if word not in _stem_cache:
        _stem_cache[word] = _stemmer.stem(word)
    return _stem_cache[word]


def stem(tokens):
    return [stem_word(token) for token in tokens]


def preprocess_steps(text):
    """Jalankan semua tahap dan kembalikan hasil tiap tahap (untuk ditampilkan)."""
    folded = case_folding(text)
    normalized = normalize(folded)
    tokens = tokenize(normalized)
    without_stopwords = remove_stopwords(tokens)
    stemmed = stem(without_stopwords)
    return {
        "case_folding": folded,
        "normalisasi": normalized,
        "tokenisasi": tokens,
        "stopword_removal": without_stopwords,
        "stemming": stemmed,
    }


def preprocess(text):
    """Teks mentah -> daftar term akhir."""
    return preprocess_steps(text)["stemming"]
