"""Antarmuka pencarian peraturan pajak (Streamlit).

Jalankan:  streamlit run app.py

File ini hanya mengatur tampilan. Semua perhitungan ada di folder ir/.
"""

import html
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from ir.boolean_model import OPERATORS
from ir.engine import SearchEngine
from ir.preprocess import preprocess, preprocess_steps
from ir.vsm import tfidf_vector, vector_length

RESULTS = Path(__file__).parent / "results"
EXAMPLE_QUERIES = [
    ("pph pasal 22 impor", "VSM"),
    ("bea meterai dokumen", "VSM"),
    ("insentif pajak pandemi covid", "VSM"),
    ("ppn AND impor", "Boolean"),
    ("keberatan OR banding", "Boolean"),
]
SNIPPET_WORDS = 45

st.set_page_config(page_title="Pencarian Peraturan Pajak", layout="wide")

st.markdown(
    """
    <style>
    .badge {display:inline-block; padding:2px 10px; margin:0 6px 4px 0; border-radius:999px;
            background:#E8EEF5; color:#1F4E79; font-size:0.85rem; font-weight:600;}
    .badge-muted {background:#F1F3F5; color:#495057; font-weight:500;}
    .rank {font-size:1.4rem; font-weight:700; color:#1F4E79;}
    .doc-label {font-size:0.9rem; color:#6C757D; font-weight:600;}
    .doc-title {font-size:1.05rem; font-weight:600; margin:2px 0 6px 0;}
    .snippet {color:#343A40; line-height:1.6;}
    .snippet mark {background:#FFE8A3; padding:0 2px; border-radius:3px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine():
    # Index dibangun sekali saat aplikasi pertama kali dibuka, lalu dipakai ulang.
    return SearchEngine()


engine = load_engine()


# ---------- fungsi bantu tampilan ----------

def short_label(doc):
    """"PMK 154/2010" atau "PER DJP PER-29/PJ/2016"."""
    if "/" in str(doc["nomor"]):
        return f"{doc['jenis']} {doc['nomor']}"
    return f"{doc['jenis']} {doc['nomor']}/{doc['tahun']}"


def subject_of(doc):
    """Bagian judul setelah kata "tentang" pertama."""
    judul = doc["judul"]
    position = judul.find(" tentang ")
    return judul[position + len(" tentang "):] if position >= 0 else judul


def highlighted_snippet(text, query_terms):
    """Ambil potongan teks di sekitar kata pertama yang cocok, lalu tandai kata yang cocok.
    Kata dianggap cocok kalau hasil preprocessing-nya sama dengan salah satu term query."""
    words = text.split()
    matches = [bool(set(preprocess(word)) & query_terms) for word in words]
    first = matches.index(True) if True in matches else 0
    start = max(0, first - 12)
    parts = []
    for word, matched in zip(words[start:start + SNIPPET_WORDS], matches[start:start + SNIPPET_WORDS]):
        safe = html.escape(word)
        parts.append(f"<mark>{safe}</mark>" if matched else safe)
    prefix = "… " if start > 0 else ""
    suffix = " …" if start + SNIPPET_WORDS < len(words) else ""
    return prefix + " ".join(parts) + suffix


def vsm_query_text(query):
    # Operator Boolean tidak punya arti di VSM, jadi dibuang dari query VSM.
    return " ".join(word for word in query.split() if word not in OPERATORS)


def term_weights_table(query, doc_id):
    """Kontribusi setiap term query ke skor cosine satu dokumen."""
    query_tf = Counter(t for t in preprocess(query) if t in engine.idf)
    doc_tf = Counter(engine.doc_terms[doc_id])
    rows = []
    for term, tf_query in query_tf.items():
        idf = engine.idf[term]
        rows.append({
            "term": term, "DF": engine.df[term], "IDF": idf,
            "TF query": tf_query, "W query": tf_query * idf,
            "TF dok": doc_tf[term], "W dok": doc_tf[term] * idf,
            "Wq x Wd": tf_query * idf * doc_tf[term] * idf,
        })
    return pd.DataFrame(rows)


def show_cosine_formula(query, doc_id, table):
    """Tampilkan rumus IDF dan cosine dalam LaTeX, diisi angka dokumen ini."""
    query_length = vector_length(tfidf_vector(preprocess(query), engine.idf))
    doc_length = engine.doc_lengths[doc_id]
    dot_product = table["Wq x Wd"].sum() if not table.empty else 0.0
    cosine = dot_product / (query_length * doc_length) if query_length and doc_length else 0.0
    st.latex(r"\text{IDF}(t) = \log_{10} \frac{N}{\text{DF}(t)}, \qquad W = \text{TF} \times \text{IDF}")
    st.latex(
        r"\cos(q, d) = \frac{\sum_t W_{q,t} \, W_{d,t}}{|q| \times |d|}"
        + r" = \frac{" + f"{dot_product:.4f}" + "}{" + f"{query_length:.4f}" + r" \times "
        + f"{doc_length:.4f}" + "} = " + f"{cosine:.4f}"
    )
    st.caption("|q| dan |d| adalah panjang vektor: akar dari jumlah kuadrat semua bobot di query atau dokumen.")


def show_result_card(rank, doc_id, score, method, query, query_terms):
    doc = engine.docs.loc[doc_id]
    matched = sorted(query_terms & set(engine.doc_terms[doc_id]))
    with st.container(border=True):
        col_rank, col_body, col_score = st.columns([0.6, 7, 2.4])
        col_rank.markdown(f"<div class='rank'>#{rank}</div>", unsafe_allow_html=True)
        with col_body:
            st.markdown(
                f"<div class='doc-label'>{html.escape(short_label(doc))} · {doc_id}</div>"
                f"<div class='doc-title'>{html.escape(subject_of(doc))}</div>"
                f"<span class='badge'>{html.escape(doc['jenis'])}</span>"
                f"<span class='badge badge-muted'>{doc['tahun']}</span>"
                + "".join(f"<span class='badge badge-muted'>{html.escape(t)}</span>" for t in matched),
                unsafe_allow_html=True,
            )
            st.markdown(f"<div class='snippet'>{highlighted_snippet(doc['isi'], query_terms)}</div>",
                        unsafe_allow_html=True)
            if doc["sumber"]:
                st.markdown(f"[Buka di pajak.go.id]({doc['sumber']})")
        with col_score:
            if method == "VSM":
                st.metric("Cosine similarity", f"{score:.4f}")
                st.progress(min(score, 1.0))
            else:
                st.metric("Boolean", "cocok")
        if method == "VSM":
            with st.expander("Detail perhitungan TF-IDF untuk dokumen ini"):
                table = term_weights_table(query, doc_id)
                st.dataframe(table.round(4), hide_index=True, width="stretch")
                show_cosine_formula(query, doc_id, table)


def show_compact_list(title, results, method, other_ids):
    st.markdown(f"#### {title}")
    if not results:
        st.info("Tidak ada dokumen yang cocok.")
    for rank, (doc_id, score) in enumerate(results, start=1):
        doc = engine.docs.loc[doc_id]
        shared = " · juga di metode lain" if doc_id in other_ids else ""
        score_text = f"{score:.4f}" if method == "VSM" else "cocok"
        with st.container(border=True):
            st.markdown(
                f"<span class='rank' style='font-size:1rem'>#{rank}</span> "
                f"<span class='doc-label'>{html.escape(short_label(doc))} · {doc_id} · skor {score_text}{shared}</span>"
                f"<div class='doc-title' style='font-size:0.95rem'>{html.escape(subject_of(doc))}</div>",
                unsafe_allow_html=True,
            )


STEP_NAMES = {
    "case_folding": "1. Case folding",
    "normalisasi": "2. Normalisasi",
    "tokenisasi": "3. Tokenisasi",
    "stopword_removal": "4. Stopword removal",
    "stemming": "5. Stemming",
}


def show_preprocessing_steps(steps):
    for name, value in steps.items():
        shown = value if isinstance(value, str) else "  |  ".join(value)
        st.markdown(f"**{STEP_NAMES[name]}**  \n`{shown}`")


def use_example(query, method):
    st.session_state["query"] = query
    st.session_state["method"] = method


# ---------- halaman ----------

st.title("Pencarian Peraturan Perpajakan")

tab_search, tab_eval, tab_data, tab_about = st.tabs(["Pencarian", "Evaluasi", "Dataset", "Tentang"])

# Nilai awal widget. Tombol contoh query mengubah nilai ini lewat use_example().
st.session_state.setdefault("method", "VSM")
st.session_state.setdefault("top_k", 5)

with tab_search:
    col_query, col_button, col_method, col_k = st.columns([5, 1, 3, 1.6], vertical_alignment="bottom")
    query = col_query.text_input("Query", key="query", placeholder="contoh: pph pasal 22 impor")
    # Pencarian juga berjalan saat Enter ditekan; tombol ini menjalankan pencarian dengan query di kolom.
    col_button.button("Cari", type="primary", width="stretch")
    # segmented_control bisa dikosongkan dengan klik ulang; kalau kosong, pakai nilai awal.
    method = col_method.segmented_control("Metode", ["VSM", "Boolean", "Bandingkan"], key="method") or "VSM"
    top_k = col_k.segmented_control("Top-k", [5, 10], key="top_k") or 5

    # Kolom "Coba:" dibuat sempit supaya teks tombol contoh tidak terpotong.
    example_cols = st.columns([0.5] + [1] * len(EXAMPLE_QUERIES), vertical_alignment="center")
    example_cols[0].caption("Coba:")
    for column, (example, example_method) in zip(example_cols[1:], EXAMPLE_QUERIES):
        column.button(example, on_click=use_example, args=(example, example_method), width="stretch")

    if query.strip():
        steps = preprocess_steps(vsm_query_text(query))
        query_terms = set(steps["stemming"])

        # Hasil preprocessing selalu terlihat di atas hasil; tahap lengkapnya di panel popover.
        col_terms, col_steps = st.columns([8, 2], vertical_alignment="center")
        col_terms.markdown(
            "<span class='doc-label'>Term query setelah preprocessing:</span> "
            + "".join(f"<span class='badge'>{html.escape(term)}</span>" for term in steps["stemming"]),
            unsafe_allow_html=True,
        )
        with col_steps.popover("Tahapan preprocessing", width="stretch"):
            show_preprocessing_steps(steps)

        if method == "Bandingkan":
            vsm_results = engine.search_vsm(vsm_query_text(query), top_k)
            bool_results, bool_total = engine.search_boolean(query, top_k)
            vsm_ids = {doc_id for doc_id, _ in vsm_results}
            bool_ids = {doc_id for doc_id, _ in bool_results}
            st.caption(
                f"Boolean menemukan {bool_total} dokumen. "
                f"{len(vsm_ids & bool_ids)} dokumen muncul di Top-{top_k} kedua metode."
            )
            col_vsm, col_bool = st.columns(2)
            with col_vsm:
                show_compact_list("VSM (cosine)", vsm_results, "VSM", bool_ids)
            with col_bool:
                show_compact_list("Boolean", bool_results, "Boolean", vsm_ids)
        else:
            if method == "VSM":
                all_matches = engine.search_vsm(vsm_query_text(query), engine.total_docs)
                results, total = all_matches[:top_k], len(all_matches)
            else:
                results, total = engine.search_boolean(query, top_k)
            st.markdown(f"**{total}** dokumen cocok · menampilkan **{len(results)}** teratas")
            if not results:
                st.warning("Tidak ada dokumen yang cocok. Coba kata lain atau metode VSM.")
            for rank, (doc_id, score) in enumerate(results, start=1):
                show_result_card(rank, doc_id, score, method, vsm_query_text(query), query_terms)

with tab_eval:
    summary_file = RESULTS / "ringkasan.csv"
    if summary_file.exists():
        summary = pd.read_csv(summary_file).set_index("metode")
        st.markdown("#### Rata-rata 12 query uji")
        st.caption("Angka besar = VSM. Angka kecil = selisih terhadap Boolean.")
        metric_cols = st.columns(len(summary.columns))
        for column, metric in zip(metric_cols, summary.columns):
            vsm_value, bool_value = summary.loc["VSM", metric], summary.loc["Boolean", metric]
            column.metric(metric, f"{vsm_value:.3f}", f"{vsm_value - bool_value:+.3f} vs Boolean")

        chart_data = summary.T[["Boolean", "VSM"]]
        st.bar_chart(chart_data, stack=False, horizontal=True, sort=False,
                     color=["#ADB5BD", "#1F4E79"], height=340)

        st.markdown("#### Per query")
        st.dataframe(pd.read_csv(RESULTS / "evaluasi_per_query.csv").round(3), hide_index=True, width="stretch")
        error_file = RESULTS / "analisis_error.md"
        if error_file.exists():
            with st.expander("Analisis kesalahan ranking (VSM)"):
                st.markdown(error_file.read_text(encoding="utf-8"))
    else:
        st.info("Belum ada hasil evaluasi. Jalankan `python evaluate.py` dulu.")

with tab_data:
    counts = engine.docs["jenis"].value_counts()
    count_cols = st.columns(len(counts))
    for column, (jenis, count) in zip(count_cols, counts.items()):
        column.metric(jenis, count)
    st.dataframe(engine.docs[["id", "jenis", "nomor", "tahun", "judul", "sumber"]], hide_index=True,
                 width="stretch", column_config={"sumber": st.column_config.LinkColumn("sumber")})

with tab_about:
    st.markdown("#### Tentang sistem ini")
    st.markdown(
        "Aplikasi ini mencari peraturan perpajakan Indonesia dengan dua model temu kembali informasi: "
        "Boolean Retrieval dan Vector Space Model (VSM)."
    )
    stat_cols = st.columns(4)
    stat_cols[0].metric("Dokumen", engine.total_docs)
    stat_cols[1].metric("Term unik", f"{len(engine.idf):,}".replace(",", "."))
    stat_cols[2].metric("Jenis peraturan", engine.docs["jenis"].nunique())
    stat_cols[3].metric("Query uji", len(pd.read_csv(Path(__file__).parent / "data" / "queries.csv")))

    st.markdown("#### Cara kerja")
    st.markdown(
        "1. **Preprocessing.** Teks dokumen dan query melewati case folding, normalisasi singkatan pajak "
        "(misalnya PPh menjadi pajak penghasilan), tokenisasi, penghapusan stopword, dan stemming Sastrawi.\n"
        "2. **Boolean Retrieval.** Inverted index mencatat dokumen mana yang memuat setiap term. "
        "Query dengan AND, OR, dan NOT menghasilkan himpunan dokumen yang cocok, tanpa skor bertingkat.\n"
        "3. **Vector Space Model.** Setiap dokumen dan query diubah menjadi vektor bobot "
        r"$W = \text{TF} \times \text{IDF}$, dengan $\text{IDF} = \log_{10}(N/\text{DF})$. "
        "Kemiripan dihitung dengan cosine similarity.\n"
        "4. **Ranking.** Dokumen diurutkan dari skor tertinggi. Jika skor sama, dokumen dengan ID lebih kecil "
        "ditampilkan lebih dulu."
    )

    st.markdown("#### Cara menulis query Boolean")
    st.markdown(
        "- **Operator ditulis huruf besar:** AND, OR, NOT.\n"
        "- **Kata berurutan tanpa operator harus muncul semua.** `bea meterai` sama hasilnya dengan "
        "`bea AND meterai`.\n"
        "- **Urutan prioritas: NOT, lalu AND, lalu OR.** "
        "`ppn AND impor OR bea NOT cukai` dibaca (ppn AND impor) OR (bea AND NOT cukai).\n"
        "- **Tanda kurung belum didukung.**\n"
        "- **Contoh:** `keberatan OR banding`, `pajak penghasilan NOT final`."
    )

    st.markdown("#### Sumber data")
    st.markdown(
        "Seluruh dokumen diambil dari halaman peraturan di "
        "[pajak.go.id](https://www.pajak.go.id/id/peraturan). "
        "Isi setiap dokumen terdiri dari pokok bahasan peraturan dan bagian \"Menimbang\"."
    )
