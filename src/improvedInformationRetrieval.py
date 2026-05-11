from util import *

import math
import numpy as np
from collections import defaultdict
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


class ImprovedInformationRetrieval():
    """
    LSA-based IR using Latent Semantic Analysis (TruncatedSVD).

    Addresses key VSM failures:
      - Synonymy: "aircraft" / "airplane" mapped to shared latent dimension
      - Polysemy: context of co-occurring terms shifts sense representation
      - Vocabulary mismatch: query and doc can match via shared latent topics

    Interface is identical to InformationRetrieval so main.py can swap
    between the two with a single flag.
    """

    def __init__(self, n_components=300):
        self.n_components = n_components
        self.index = None

    def buildIndex(self, docs, docIDs):
        """
        Build TF-IDF matrix then apply TruncatedSVD (LSA).

        Parameters
        ----------
        docs : list of list of list of str
            Preprocessed corpus: doc → sentence → token
        docIDs : list
            Parallel list of document IDs
        """
        N = len(docs)

        # ── Step 1: raw TF per document ────────────────────────────────────
        tf_raw = []
        for doc in docs:
            counts = defaultdict(int)
            for sentence in doc:
                for token in sentence:
                    counts[token.lower()] += 1
            tf_raw.append(counts)

        # ── Step 2: document frequency and vocabulary ──────────────────────
        df = defaultdict(int)
        for counts in tf_raw:
            for term in counts:
                df[term] += 1

        vocab = sorted(df.keys())
        term2idx = {t: i for i, t in enumerate(vocab)}
        V = len(vocab)

        # ── Step 3: TF-IDF matrix  (N × V) ────────────────────────────────
        tfidf_matrix = np.zeros((N, V), dtype=np.float32)
        for i, counts in enumerate(tf_raw):
            total = sum(counts.values()) or 1
            for term, cnt in counts.items():
                tf_val = cnt / total
                idf_val = math.log(N / df[term])
                tfidf_matrix[i, term2idx[term]] = tf_val * idf_val

        # ── Step 4: LSA via TruncatedSVD ──────────────────────────────────
        # k cannot exceed min(N-1, V-1)
        k = min(self.n_components, N - 1, V - 1)
        svd = TruncatedSVD(n_components=k, random_state=42, n_iter=10)
        doc_lsa = svd.fit_transform(tfidf_matrix)  # N × k

        # L2-normalise each doc vector so cosine = dot product
        doc_lsa_normed = normalize(doc_lsa, norm="l2")

        self.index = {
            "docIDs":          docIDs,
            "svd":             svd,
            "doc_lsa_normed":  doc_lsa_normed,
            "term2idx":        term2idx,
            "df":              df,
            "N":               N,
            "V":               V,
        }

    def rank(self, queries):
        """
        Rank documents for each query using cosine similarity in LSA space.

        Parameters
        ----------
        queries : list of list of list of str
            Preprocessed queries: query → sentence → token

        Returns
        -------
        list of list of int
            For each query: doc IDs in descending relevance order
        """
        doc_IDs_ordered = []

        if self.index is None:
            return doc_IDs_ordered

        docIDs         = self.index["docIDs"]
        svd            = self.index["svd"]
        doc_lsa_normed = self.index["doc_lsa_normed"]
        term2idx       = self.index["term2idx"]
        df             = self.index["df"]
        N              = self.index["N"]
        V              = self.index["V"]

        for query in queries:
            # ── Build query TF-IDF vector in original vocab space ──────────
            q_tokens = [t.lower() for sent in query for t in sent]
            q_counts = defaultdict(int)
            for t in q_tokens:
                q_counts[t] += 1

            total_q = sum(q_counts.values()) or 1
            q_vec = np.zeros(V, dtype=np.float32)
            for term, cnt in q_counts.items():
                if term in term2idx:
                    tf_val = cnt / total_q
                    idf_val = math.log(N / df[term])
                    q_vec[term2idx[term]] = tf_val * idf_val

            # ── Project into LSA space ─────────────────────────────────────
            q_lsa = svd.transform(q_vec.reshape(1, -1))[0]  # k-dim
            q_norm = np.linalg.norm(q_lsa)

            if q_norm == 0:
                # All OOV: return original order
                doc_IDs_ordered.append(list(docIDs))
                continue

            q_lsa_normed = q_lsa / q_norm

            # ── Cosine similarity = dot product (both L2-normalised) ───────
            scores = doc_lsa_normed @ q_lsa_normed  # shape (N,)

            ranked = sorted(
                zip(docIDs, scores.tolist()),
                key=lambda x: (-x[1], x[0])
            )
            doc_IDs_ordered.append([doc_id for doc_id, _ in ranked])

        return doc_IDs_ordered


# ══════════════════════════════════════════════════════════════════════════════
# LOCAL TEST  —  python improvedInformationRetrieval.py
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":

    print("=" * 60)
    print("  ImprovedInformationRetrieval (LSA) — local unit test")
    print("=" * 60)

    toy_docs = [
        [["star", "solar", "system", "provides", "heat", "light"]],
        [["hollywood", "star", "walked", "red", "carpet", "movie", "premiere"]],
        [["astronomers", "observe", "distant", "stars", "galaxies", "using", "telescopes"]],
    ]
    toy_doc_ids = [1, 2, 3]

    ir = ImprovedInformationRetrieval(n_components=2)
    ir.buildIndex(toy_docs, toy_doc_ids)
    assert ir.index is not None
    print("  ✓  index built (LSA, k=2)")

    # Query "movie star" — d2 should rank first
    results = ir.rank([[["movie", "star"]]])
    assert len(results) == 1
    print(f"  'movie star' ranking: {results[0]}")
    # With k=2 on a 3-doc corpus, d3 (no overlap) must rank last
    assert results[0][-1] == 3, f"d3 should rank last (no overlap), got {results[0][-1]}"
    assert 2 in results[0][:2], f"d2 should be in top-2, got {results[0]}"
    print("  ✓  d3 ranked last (no 'movie'/'star' overlap); d2 in top-2")

    # OOV query
    oov = ir.rank([[["quantum", "entanglement"]]])
    assert set(oov[0]) == {1, 2, 3}
    print("  ✓  OOV query returns all docs (fallback)")

    print("\n  ALL TESTS PASSED")
    print("=" * 60)
