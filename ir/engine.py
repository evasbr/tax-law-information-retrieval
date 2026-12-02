"""Mesin pencari: memuat dataset, membangun index, dan menjalankan pencarian.

Dipakai oleh app.py (Streamlit), evaluate.py, dan manual_calc.py, supaya ketiganya
memakai perhitungan yang persis sama.
"""

from pathlib import Path

import pandas as pd

from .boolean_model import boolean_search, build_inverted_index
from .preprocess import preprocess, save_stem_cache
from .vsm import compute_df, compute_idf, rank_documents, tfidf_vector, vector_length

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "peraturan_pajak.csv"


class SearchEngine:
    def __init__(self, csv_path=DATA_PATH):
        self.docs = pd.read_csv(csv_path, dtype={"id": str, "nomor": str}).fillna("")
        self.docs = self.docs.set_index("id", drop=False)
        self.doc_ids = sorted(self.docs.index)

        # Teks yang diindeks = judul + isi. Judul ikut supaya nama peraturan bisa dicari.
        self.doc_terms = {
            doc_id: preprocess(f"{row['judul']} {row['isi']}") for doc_id, row in self.docs.iterrows()
        }
        save_stem_cache()

        # Model 1: Boolean
        self.inverted_index = build_inverted_index(self.doc_terms)

        # Model 2: VSM
        self.total_docs = len(self.doc_ids)
        self.df = compute_df(self.doc_terms)
        self.idf = compute_idf(self.df, self.total_docs)
        self.doc_vectors = {doc_id: tfidf_vector(terms, self.idf) for doc_id, terms in self.doc_terms.items()}
        self.doc_lengths = {doc_id: vector_length(vector) for doc_id, vector in self.doc_vectors.items()}

    def search_vsm(self, query, top_k=10):
        """Kembalikan daftar (doc_id, skor cosine), sudah terurut, maksimal top_k."""
        query_vector = tfidf_vector(preprocess(query), self.idf)
        return rank_documents(query_vector, self.doc_vectors, self.doc_lengths)[:top_k]

    def search_boolean(self, query, top_k=10):
        """Boolean tidak punya skor bertingkat: semua dokumen yang cocok bernilai 1.
        Urutannya mengikuti ID dokumen. Kembalikan (hasil top_k, jumlah total cocok)."""
        matched = sorted(boolean_search(query, self.inverted_index, self.doc_ids))
        return [(doc_id, 1.0) for doc_id in matched[:top_k]], len(matched)

    def search(self, query, method="VSM", top_k=10):
        if method == "Boolean":
            results, _ = self.search_boolean(query, top_k)
            return results
        return self.search_vsm(query, top_k)
