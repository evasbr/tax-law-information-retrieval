"""Boolean Retrieval dengan inverted index.

Inverted index: untuk setiap term, simpan himpunan ID dokumen yang memuat term itu.
    "pajak"  -> {D001, D002, ...}
    "meterai" -> {D014, D077}

Aturan query:
- Operator: AND, OR, NOT (huruf besar).
- Kata berurutan tanpa operator dianggap satu frasa: dokumen harus memuat semua kata
  ("bea meterai" sama hasilnya dengan "bea AND meterai").
- Urutan prioritas: NOT dulu, lalu AND, terakhir OR.
  Contoh: "ppn AND impor OR bea NOT cukai" dibaca (ppn AND impor) OR (bea AND NOT cukai).
- Tanda kurung belum didukung (keterbatasan, disebut di laporan).
"""

from collections import defaultdict

from .preprocess import preprocess

OPERATORS = {"AND", "OR", "NOT"}


def build_inverted_index(doc_terms):
    """doc_terms: {doc_id: [term, ...]} -> {term: set(doc_id)}"""
    index = defaultdict(set)
    for doc_id, terms in doc_terms.items():
        for term in terms:
            index[term].add(doc_id)
    return dict(index)


def _docs_for_phrase(phrase, index):
    """Satu frasa query bisa jadi beberapa term setelah preprocessing
    (mis. "pph" -> pajak, hasil). Dokumen harus memuat semua term itu."""
    terms = preprocess(phrase)
    if not terms:
        return None  # kata hilang karena stopword: diabaikan
    result = None
    for term in terms:
        postings = index.get(term, set())
        result = postings if result is None else result & postings
    return result


def parse_query(query):
    """Pecah query jadi grup OR, tiap grup berisi daftar (negasi?, frasa).

    Kata-kata berurutan tanpa operator digabung jadi satu frasa, supaya normalisasi
    tetap jalan ("pph 22" -> "pajak penghasilan pasal_22").

    "ppn AND impor OR bea meterai NOT cukai" ->
        [[(False, "ppn"), (False, "impor")], [(False, "bea meterai"), (True, "cukai")]]
    """
    groups = [[]]
    phrase, negated = [], False

    def close_phrase():
        nonlocal phrase, negated
        if phrase:
            groups[-1].append((negated, " ".join(phrase)))
        phrase, negated = [], False

    for word in query.split():
        if word in OPERATORS:
            close_phrase()
            if word == "OR":
                groups.append([])
            elif word == "NOT":
                negated = True
        else:
            phrase.append(word)
    close_phrase()
    return [group for group in groups if group]


def boolean_search(query, index, all_doc_ids):
    """Kembalikan himpunan ID dokumen yang memenuhi query."""
    matched = set()
    for group in parse_query(query):
        group_result = set(all_doc_ids)
        for negated, phrase in group:
            docs = _docs_for_phrase(phrase, index)
            if docs is None:
                continue
            group_result = group_result - docs if negated else group_result & docs
        matched |= group_result
    return matched
