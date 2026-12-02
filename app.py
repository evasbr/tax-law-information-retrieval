"""Antarmuka pencarian peraturan pajak (Streamlit).

Jalankan:  streamlit run app.py
"""

from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from ir.engine import SearchEngine
from ir.preprocess import preprocess_steps

RESULTS = Path(__file__).parent / "results"

st.set_page_config(page_title="Pencarian Peraturan Pajak", layout="wide")


@st.cache_resource
def load_engine():
    # Index dibangun sekali saat aplikasi pertama kali dibuka, lalu dipakai ulang.
    return SearchEngine()


engine = load_engine()

st.title("Sistem Temu Kembali Peraturan Perpajakan Indonesia")
st.caption(
    f"Boolean Retrieval dan Vector Space Model (TF-IDF + Cosine Similarity) "
    f"atas {engine.total_docs} dokumen peraturan pajak, {len(engine.idf)} term unik."
)

tab_search, tab_eval, tab_data = st.tabs(["Pencarian", "Evaluasi", "Dataset"])

with tab_search:
    with st.form("search_form"):
        query = st.text_input("Query", placeholder="contoh: pph pasal 21 karyawan  /  ppn AND impor NOT emas")
        col_method, col_k = st.columns(2)
        method = col_method.radio("Metode pencarian", ["VSM", "Boolean"], horizontal=True)
        top_k = col_k.radio("Jumlah hasil (Top-k)", [5, 10], horizontal=True)
        submitted = st.form_submit_button("Search")

    if method == "Boolean":
        st.info("Boolean: pakai AND, OR, NOT (huruf besar). Kata tanpa operator dianggap AND.")

    if submitted and query.strip():
        if method == "VSM":
            results = engine.search_vsm(query, top_k)
            total = len(engine.search_vsm(query, engine.total_docs))
        else:
            results, total = engine.search_boolean(query, top_k)

        st.write(f"**{total}** dokumen cocok. Ditampilkan {len(results)} teratas.")
        if not results:
            st.warning("Tidak ada dokumen yang cocok.")

        steps = preprocess_steps(query)
        query_terms = set(steps["stemming"])
        for rank, (doc_id, score) in enumerate(results, start=1):
            doc = engine.docs.loc[doc_id]
            matched = sorted(query_terms & set(engine.doc_terms[doc_id]))
            label = f"cosine = {score:.4f}" if method == "VSM" else "cocok (Boolean)"
            with st.expander(f"#{rank}  [{doc_id}]  {doc['judul']}  —  {label}", expanded=rank <= 3):
                st.write(f"**Jenis:** {doc['jenis']}  |  **Nomor:** {doc['nomor']}  |  **Tahun:** {doc['tahun']}")
                st.write(f"**Term query yang ditemukan:** {', '.join(matched) if matched else '-'}")
                st.write(doc["isi"][:700] + ("..." if len(doc["isi"]) > 700 else ""))
                if doc["sumber"]:
                    st.write(f"Sumber: {doc['sumber']}")

        with st.expander("Lihat preprocessing query"):
            for name, value in steps.items():
                st.write(f"**{name}:** `{value}`")

        if method == "VSM" and results:
            with st.expander("Lihat bobot TF-IDF query dan dokumen hasil"):
                query_tf = Counter(t for t in steps["stemming"] if t in engine.idf)
                rows = []
                for term in query_tf:
                    row = {"term": term, "DF": engine.df[term], "IDF": round(engine.idf[term], 4),
                           "W query": round(query_tf[term] * engine.idf[term], 4)}
                    for doc_id, _ in results:
                        row[f"W {doc_id}"] = round(engine.doc_vectors[doc_id].get(term, 0.0), 4)
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), hide_index=True)
                st.caption("W = TF x IDF, IDF = log10(N/DF). Cosine = (Wq . Wd) / (|q| x |d|).")

with tab_eval:
    summary_file = RESULTS / "ringkasan.csv"
    if summary_file.exists():
        st.subheader("Rata-rata metrik semua query uji")
        st.dataframe(pd.read_csv(summary_file).round(3), hide_index=True)
        st.subheader("Per query")
        st.dataframe(pd.read_csv(RESULTS / "evaluasi_per_query.csv").round(3), hide_index=True)
        error_file = RESULTS / "analisis_error.md"
        if error_file.exists():
            with st.expander("Analisis kesalahan ranking"):
                st.markdown(error_file.read_text(encoding="utf-8"))
    else:
        st.info("Belum ada hasil evaluasi. Jalankan `python evaluate.py` dulu.")

with tab_data:
    st.dataframe(engine.docs[["id", "jenis", "nomor", "tahun", "judul"]], hide_index=True)
