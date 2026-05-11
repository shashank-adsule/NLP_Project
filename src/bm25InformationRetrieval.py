from util import *

import math
from collections import defaultdict


class BM25InformationRetrieval():
    """
    BM25 (Okapi BM25) retrieval model.

    Addresses two systematic failures of TF-IDF:
      - Document length bias: long documents accumulate high raw TF counts
        even when they are not more relevant. BM25 normalises by avg length.
      - TF saturation: TF-IDF rewards a term linearly with frequency.
        BM25 caps the reward via the k1 parameter — the 10th occurrence of
        a term adds far less than the 1st.

    Parameters
    ----------
    k1 : float
        Term frequency saturation. Higher = slower saturation.
        Typical range 1.2–2.0. Default 1.5.
    b  : float
        Length normalisation. 0 = no normalisation, 1 = full.
        Default 0.75 (standard Okapi BM25 value).

    Formula (Robertson & Sparck Jones, 1976)
    -----------------------------------------
    IDF(t)     = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
    TF_norm(t,d) = tf(t,d) * (k1 + 1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))
    score(q,d) = sum_{t in q} IDF(t) * TF_norm(t,d)
    """

    def __init__(self, k1=1.5, b=0.75):
        self.k1    = k1
        self.b     = b
        self.index = None

    # ── index build ────────────────────────────────────────────────────────────
    def buildIndex(self, docs, docIDs):
        """
        Pre-compute all BM25 statistics from the corpus.

        Parameters
        ----------
        docs   : list of list of list of str   (doc → sentence → token)
        docIDs : list of int
        """
        N = len(docs)

        # ── raw term frequencies and document lengths ──────────────────────
        tf_raw   = []   # tf_raw[i] = {term: count}
        doc_lens = []   # number of tokens in each document

        for doc in docs:
            counts = defaultdict(int)
            for sentence in doc:
                for token in sentence:
                    counts[token.lower()] += 1
            tf_raw.append(counts)
            doc_lens.append(sum(counts.values()))

        avgdl = sum(doc_lens) / N if N > 0 else 1.0

        # ── document frequency ─────────────────────────────────────────────
        df = defaultdict(int)
        for counts in tf_raw:
            for term in counts:
                df[term] += 1

        # ── BM25 IDF (Robertson variant with +1 floor to keep IDF > 0) ────
        idf = {}
        for term, dft in df.items():
            idf[term] = math.log((N - dft + 0.5) / (dft + 0.5) + 1)

        self.index = {
            "docIDs":   docIDs,
            "tf_raw":   tf_raw,
            "doc_lens": doc_lens,
            "avgdl":    avgdl,
            "df":       df,
            "idf":      idf,
            "N":        N,
        }

    # ── ranking ────────────────────────────────────────────────────────────────
    def rank(self, queries):
        """
        Score every document for each query using BM25.

        Parameters
        ----------
        queries : list of list of list of str   (query → sentence → token)

        Returns
        -------
        list of list of int
            For each query: doc IDs sorted by BM25 score descending.
        """
        doc_IDs_ordered = []

        if self.index is None:
            return doc_IDs_ordered

        docIDs   = self.index["docIDs"]
        tf_raw   = self.index["tf_raw"]
        doc_lens = self.index["doc_lens"]
        avgdl    = self.index["avgdl"]
        idf      = self.index["idf"]
        k1, b    = self.k1, self.b

        for query in queries:
            # flatten query tokens
            q_tokens = [t.lower() for sent in query for t in sent]

            # unique query terms (count how many times each appears in query)
            q_counts = defaultdict(int)
            for t in q_tokens:
                q_counts[t] += 1

            # score every document
            scores = []
            for idx, (counts, dl) in enumerate(zip(tf_raw, doc_lens)):
                score = 0.0
                for term, q_tf in q_counts.items():
                    if term not in idf:
                        continue          # OOV term — skip
                    tf  = counts.get(term, 0)
                    # BM25 normalised TF
                    tf_norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
                    score  += idf[term] * tf_norm

                scores.append((docIDs[idx], score))

            # sort descending by score; ties broken by docID ascending
            scores.sort(key=lambda x: (-x[1], x[0]))
            doc_IDs_ordered.append([doc_id for doc_id, _ in scores])

        return doc_IDs_ordered


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL TEST  —  python bm25InformationRetrieval.py
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("=" * 60)
    print("  BM25InformationRetrieval — local unit test")
    print("=" * 60)

    toy_docs = [
        [["star", "solar", "system", "provides", "heat", "light"]],
        [["hollywood", "star", "walked", "red", "carpet", "movie", "premiere"]],
        [["astronomers", "observe", "distant", "stars", "galaxies", "using", "telescopes"]],
    ]
    toy_doc_ids = [1, 2, 3]

    ir = BM25InformationRetrieval()
    ir.buildIndex(toy_docs, toy_doc_ids)
    assert ir.index is not None
    assert ir.index["N"] == 3
    print("  ✓  index built  |  N=3  |  avgdl =", round(ir.index["avgdl"], 2))

    # IDF check: "star" appears in 2 docs so IDF should be less than "heat" (1 doc)
    assert ir.index["idf"]["star"] < ir.index["idf"]["heat"], \
        "star (df=2) should have lower IDF than heat (df=1)"
    print(f"  ✓  IDF(star)={ir.index['idf']['star']:.4f}  <  "
          f"IDF(heat)={ir.index['idf']['heat']:.4f}")

    # Query "star light" → d1 should rank first (both terms present)
    r1 = ir.rank([[["star", "light"]]])
    print(f"  'star light' ranking: {r1[0]}")
    assert r1[0][0] == 1, f"d1 should be rank 1, got {r1[0][0]}"
    assert r1[0][-1] == 3, f"d3 should be rank 3 (no overlap), got {r1[0][-1]}"
    print("  ✓  d1 ranked first, d3 ranked last")

    # Query "movie star" → d2 should rank first
    r2 = ir.rank([[["movie", "star"]]])
    print(f"  'movie star' ranking: {r2[0]}")
    assert r2[0][0] == 2, f"d2 should be rank 1, got {r2[0][0]}"
    print("  ✓  d2 ranked first for 'movie star'")

    # OOV query → all docs returned
    r3 = ir.rank([[["quantum", "entanglement"]]])
    assert set(r3[0]) == {1, 2, 3}
    print("  ✓  OOV query returns all docs")

    print("\n  ALL TESTS PASSED")
    print("=" * 60)
