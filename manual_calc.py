"""Cetak perhitungan TF-IDF dan cosine similarity langkah demi langkah.

Pemakaian:
    python manual_calc.py "pajak penghasilan pasal 21"
    python manual_calc.py "bea meterai" D003 D010 D021

Tanpa ID dokumen, dipakai 3 dokumen teratas hasil VSM.
Hasil ditulis ke results/perhitungan_manual.md, untuk BAB IV laporan.
Angka terakhir (cosine manual) harus sama dengan skor dari program.
"""

import math
import sys
from collections import Counter
from pathlib import Path

from ir.engine import SearchEngine
from ir.preprocess import preprocess_steps

OUTPUT = Path(__file__).parent / "results" / "perhitungan_manual.md"


def main():
    query = sys.argv[1] if len(sys.argv) > 1 else "pajak penghasilan pasal 21"
    engine = SearchEngine()
    doc_ids = sys.argv[2:] or [doc_id for doc_id, _ in engine.search_vsm(query, top_k=3)]

    steps = preprocess_steps(query)
    query_terms = [term for term in steps["stemming"] if term in engine.idf]
    query_tf = Counter(query_terms)
    unique_terms = list(dict.fromkeys(query_terms))
    n = engine.total_docs

    lines = [f"# Perhitungan manual VSM", "", f"Query: **{query}**", ""]
    lines += ["## 1. Preprocessing query", ""]
    for name, value in steps.items():
        lines.append(f"- {name}: `{value}`")

    lines += ["", f"## 2. DF dan IDF (N = {n} dokumen)", "", "| term | DF | IDF = log10(N/DF) |", "|---|---|---|"]
    for term in unique_terms:
        lines.append(f"| {term} | {engine.df[term]} | log10({n}/{engine.df[term]}) = {engine.idf[term]:.4f} |")

    lines += ["", "## 3. TF dan bobot W = TF x IDF", ""]
    header = "| term | TF q | W q | " + " | ".join(f"TF {d} | W {d}" for d in doc_ids) + " |"
    lines += [header, "|" + "---|" * (3 + 2 * len(doc_ids))]
    doc_tf = {d: Counter(engine.doc_terms[d]) for d in doc_ids}
    for term in unique_terms:
        idf = engine.idf[term]
        row = f"| {term} | {query_tf[term]} | {query_tf[term] * idf:.4f} | "
        row += " | ".join(f"{doc_tf[d][term]} | {doc_tf[d][term] * idf:.4f}" for d in doc_ids)
        lines.append(row + " |")

    query_length = math.sqrt(sum((query_tf[t] * engine.idf[t]) ** 2 for t in unique_terms))
    lines += ["", "## 4. Cosine similarity", "", f"|q| = akar(jumlah Wq^2) = {query_length:.4f}", ""]
    lines += ["|d| dihitung dari bobot **semua** term di dokumen, bukan hanya term query.", ""]
    lines += ["| dokumen | Wq . Wd | abs(d) | cosine manual | skor program |", "|---|---|---|---|---|"]
    program_scores = dict(engine.search_vsm(query, top_k=engine.total_docs))
    for d in doc_ids:
        dot = sum(query_tf[t] * engine.idf[t] * doc_tf[d][t] * engine.idf[t] for t in unique_terms)
        length = engine.doc_lengths[d]
        cosine = dot / (query_length * length) if query_length and length else 0.0
        lines.append(f"| {d} | {dot:.4f} | {length:.4f} | {cosine:.4f} | {program_scores.get(d, 0.0):.4f} |")

    lines += ["", "Judul dokumen:", ""]
    for d in doc_ids:
        lines.append(f"- {d}: {engine.docs.loc[d, 'judul']}")

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nDisimpan ke {OUTPUT}")


if __name__ == "__main__":
    main()
