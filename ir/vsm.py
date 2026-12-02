"""Vector Space Model dengan pembobotan TF-IDF dan Cosine Similarity.

Rumus yang dipakai (sama dengan perhitungan manual di laporan):
    TF(t, d)     = jumlah kemunculan term t di dokumen d
    DF(t)        = jumlah dokumen yang memuat term t
    IDF(t)       = log10(N / DF(t))          N = jumlah seluruh dokumen
    W(t, d)      = TF(t, d) x IDF(t)
    cos(q, d)    = sum(Wq x Wd) / (|q| x |d|)
    |d|          = akar dari jumlah kuadrat semua bobot di dokumen d

Vektor disimpan sebagai dict {term: bobot} supaya hanya term yang muncul yang disimpan.
"""

import math
from collections import Counter


def compute_df(doc_terms):
    df = Counter()
    for terms in doc_terms.values():
        for term in set(terms):
            df[term] += 1
    return df


def compute_idf(df, total_docs):
    return {term: math.log10(total_docs / count) for term, count in df.items()}


def tfidf_vector(terms, idf):
    """Daftar term -> vektor TF-IDF {term: bobot}. Term yang tidak ada di koleksi diabaikan."""
    tf = Counter(terms)
    return {term: count * idf[term] for term, count in tf.items() if term in idf}


def vector_length(vector):
    return math.sqrt(sum(weight * weight for weight in vector.values()))


def cosine_similarity(query_vector, doc_vector, doc_length):
    query_length = vector_length(query_vector)
    if query_length == 0 or doc_length == 0:
        return 0.0
    dot_product = sum(weight * doc_vector.get(term, 0.0) for term, weight in query_vector.items())
    return dot_product / (query_length * doc_length)


def rank_documents(query_vector, doc_vectors, doc_lengths):
    """Hitung skor semua dokumen, urutkan dari tertinggi.

    Tie-breaking: jika skor sama (dibulatkan 6 desimal), dokumen dengan ID lebih kecil
    ditaruh lebih dulu. Hasilnya selalu sama setiap kali dijalankan.
    Dokumen dengan skor 0 tidak ikut ditampilkan.
    """
    scores = []
    for doc_id, doc_vector in doc_vectors.items():
        score = cosine_similarity(query_vector, doc_vector, doc_lengths[doc_id])
        if score > 0:
            scores.append((doc_id, score))
    scores.sort(key=lambda item: (-round(item[1], 6), item[0]))
    return scores
