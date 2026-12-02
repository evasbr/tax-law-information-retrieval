"""Evaluasi Boolean dan VSM dengan query uji.

Dua langkah:

1. Buat daftar dokumen yang perlu dinilai (pooling):
       python evaluate.py pool
   Untuk tiap query di data/queries.csv, gabungan Top-10 VSM dan Top-10 Boolean
   ditulis ke data/qrels.csv dengan kolom `relevant` kosong.
   Isi kolom itu dengan 1 (relevan) atau 0 (tidak relevan) sesuai kriteria di README.

2. Hitung metrik:
       python evaluate.py
   Menghasilkan results/evaluasi_per_query.csv, results/ringkasan.csv,
   dan results/analisis_error.md.

Catatan keterbatasan: penilaian hanya dilakukan pada dokumen di pool.
Dokumen di luar pool dianggap tidak relevan, sehingga Recall@10 adalah perkiraan.
"""

import sys
from pathlib import Path

import pandas as pd

from ir.engine import SearchEngine
from ir.preprocess import preprocess

ROOT = Path(__file__).parent
QUERIES = ROOT / "data" / "queries.csv"
QRELS = ROOT / "data" / "qrels.csv"
RESULTS = ROOT / "results"
K = 10


def precision_at(ranked, relevant, k):
    return sum(1 for doc_id in ranked[:k] if doc_id in relevant) / k


def recall_at(ranked, relevant, k):
    if not relevant:
        return 0.0
    return sum(1 for doc_id in ranked[:k] if doc_id in relevant) / len(relevant)


def average_precision_at(ranked, relevant, k):
    """AP@k: rata-rata precision di setiap posisi dokumen relevan, dibagi jumlah dokumen relevan."""
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for position, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / position
    return total / len(relevant)


def reciprocal_rank(ranked, relevant):
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1 / position
    return 0.0


def make_pool(engine, queries):
    if QRELS.exists():
        print(f"{QRELS} sudah ada. Hapus atau ganti nama dulu supaya penilaian lama tidak tertimpa.")
        return
    rows = []
    for _, q in queries.iterrows():
        vsm_ids = [doc_id for doc_id, _ in engine.search_vsm(q["query"], K)]
        bool_ids = [doc_id for doc_id, _ in engine.search_boolean(q["boolean_query"], K)[0]]
        for doc_id in sorted(set(vsm_ids) | set(bool_ids)):
            rows.append({
                "qid": q["qid"], "query": q["query"], "doc_id": doc_id,
                "judul": engine.docs.loc[doc_id, "judul"], "relevant": "",
            })
    pd.DataFrame(rows).to_csv(QRELS, index=False, encoding="utf-8")
    print(f"{len(rows)} pasangan query-dokumen ditulis ke {QRELS}. Isi kolom 'relevant' dengan 1/0.")


def evaluate(engine, queries):
    qrels = pd.read_csv(QRELS, dtype={"doc_id": str})
    if qrels["relevant"].isna().any():
        print("Masih ada baris 'relevant' yang kosong di qrels.csv. Isi dulu semua dengan 1 atau 0.")
        return
    relevant_by_query = {
        qid: set(group.loc[group["relevant"] == 1, "doc_id"]) for qid, group in qrels.groupby("qid")
    }

    judged_by_query = {qid: set(group["doc_id"]) for qid, group in qrels.groupby("qid")}

    per_query, error_lines = [], ["# Analisis kesalahan ranking (VSM)", ""]
    for _, q in queries.iterrows():
        relevant = relevant_by_query.get(q["qid"], set())
        # Dokumen Top-10 yang belum pernah dinilai dihitung tidak relevan. Beri tahu supaya bisa dinilai.
        top10 = [d for d, _ in engine.search_vsm(q["query"], K)]
        top10 += [d for d, _ in engine.search_boolean(q["boolean_query"], K)[0]]
        unjudged = sorted(set(top10) - judged_by_query.get(q["qid"], set()))
        if unjudged:
            print(f"PERINGATAN {q['qid']}: dokumen belum dinilai di Top-10: {unjudged}")
        full_vsm = engine.search_vsm(q["query"], engine.total_docs)
        runs = {
            "VSM": [doc_id for doc_id, _ in full_vsm],
            "Boolean": [doc_id for doc_id, _ in engine.search_boolean(q["boolean_query"], engine.total_docs)[0]],
        }
        for method, ranked in runs.items():
            per_query.append({
                "qid": q["qid"], "query": q["query"] if method == "VSM" else q["boolean_query"],
                "metode": method, "jumlah_relevan": len(relevant), "jumlah_hasil": len(ranked),
                "P@5": precision_at(ranked, relevant, 5), "P@10": precision_at(ranked, relevant, 10),
                "R@10": recall_at(ranked, relevant, 10), "AP@10": average_precision_at(ranked, relevant, 10),
                "RR": reciprocal_rank(ranked, relevant),
            })

        # Analisis error: dokumen tidak relevan yang naik ke Top-5, dan dokumen relevan yang terlewat dari Top-10.
        scores = dict(full_vsm)
        ranks = {doc_id: position for position, (doc_id, _) in enumerate(full_vsm, start=1)}
        query_terms = set(preprocess(q["query"]))
        error_lines += [f"## {q['qid']}: {q['query']}", ""]
        false_positives = [d for d in runs["VSM"][:5] if d not in relevant]
        misses = [d for d in sorted(relevant) if ranks.get(d, 999) > 10]
        if not false_positives and not misses:
            error_lines += ["Tidak ada kesalahan di Top-5 dan tidak ada dokumen relevan yang terlewat dari Top-10.", ""]
        for d in false_positives:
            shared = sorted(query_terms & set(engine.doc_terms[d]))
            error_lines.append(
                f"- **Tidak relevan di Top-5**: {d} (peringkat {ranks[d]}, skor {scores[d]:.4f}) "
                f"{engine.docs.loc[d, 'judul']}. Term query yang cocok: {shared}"
            )
        for d in misses:
            shared = sorted(query_terms & set(engine.doc_terms[d]))
            position = ranks.get(d, "tidak muncul (skor 0)")
            error_lines.append(
                f"- **Relevan tapi di luar Top-10**: {d} (peringkat {position}) "
                f"{engine.docs.loc[d, 'judul']}. Term query yang cocok: {shared}"
            )
        error_lines.append("")

    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(per_query)
    table.to_csv(RESULTS / "evaluasi_per_query.csv", index=False, encoding="utf-8")
    summary = table.groupby("metode")[["P@5", "P@10", "R@10", "AP@10", "RR"]].mean()
    summary = summary.rename(columns={"AP@10": "MAP@10", "RR": "MRR"})
    summary.to_csv(RESULTS / "ringkasan.csv", encoding="utf-8")
    (RESULTS / "analisis_error.md").write_text("\n".join(error_lines), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print("\nRata-rata semua query:")
    print(summary.round(3).to_string())
    print(f"\nHasil disimpan di folder {RESULTS}")


def main():
    engine = SearchEngine()
    queries = pd.read_csv(QUERIES)
    if len(sys.argv) > 1 and sys.argv[1] == "pool":
        make_pool(engine, queries)
    else:
        evaluate(engine, queries)


if __name__ == "__main__":
    main()
