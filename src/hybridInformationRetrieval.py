from util import *

import math
import numpy as np
from collections import defaultdict
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


class HybridInformationRetrieval():
    """
    BM25 + LSA hybrid retrieval model.

    BM25 captures exact-match keyword signals with TF saturation and
    length normalisation. LSA captures latent semantic similarity,
    recovering relevant docs that share no exact keywords with the query.
    Their errors are complementary, so a weighted combination can
    outperform either alone.

    Scoring
    -------
    For each query, raw BM25 and LSA cosine scores are computed for all
    documents, then independently min-max normalised to [0, 1] and
    linearly combined:

        final_score = alpha * bm25_norm + (1 - alpha) * lsa_norm

    Parameters
    ----------
    k1 : float
        BM25 TF saturation parameter (default 1.5).
    b : float
        BM25 length normalisation parameter (default 0.75).
    n_components : int
        Number of LSA latent dimensions (default 300).
    alpha : float
        Weight for BM25 vs LSA. 0 = pure LSA, 1 = pure BM25 (default 0.5).
    """

    def __init__(self, k1=1.2, b=0.5, n_components=150, alpha=0.4):
        self.k1           = k1
        self.b            = b
        self.n_components = n_components
        self.alpha        = alpha
        self.index        = None

    def buildIndex(self, docs, docIDs):
        N = len(docs)

        # ── shared: raw TF counts and doc lengths ──────────────────────────
        tf_raw   = []
        doc_lens = []
        for doc in docs:
            counts = defaultdict(int)
            for sent in doc:
                for tok in sent:
                    counts[tok.lower()] += 1
            tf_raw.append(counts)
            doc_lens.append(sum(counts.values()))

        avgdl = sum(doc_lens) / N if N > 0 else 1.0

        # ── document frequency ─────────────────────────────────────────────
        df = defaultdict(int)
        for counts in tf_raw:
            for term in counts:
                df[term] += 1

        vocab     = sorted(df.keys())
        term2idx  = {t: i for i, t in enumerate(vocab)}
        V         = len(vocab)

        # ── BM25 IDF ───────────────────────────────────────────────────────
        idf = {}
        for term, dft in df.items():
            idf[term] = math.log((N - dft + 0.5) / (dft + 0.5) + 1)

        # ── TF-IDF matrix for LSA  (N × V) ────────────────────────────────
        tfidf_matrix = np.zeros((N, V), dtype=np.float32)
        for i, counts in enumerate(tf_raw):
            total = sum(counts.values()) or 1
            for term, cnt in counts.items():
                tf_val  = cnt / total
                idf_val = math.log(N / df[term])
                tfidf_matrix[i, term2idx[term]] = tf_val * idf_val

        # ── LSA via TruncatedSVD ───────────────────────────────────────────
        k   = min(self.n_components, N - 1, V - 1)
        svd = TruncatedSVD(n_components=k, random_state=42, n_iter=10)
        doc_lsa        = svd.fit_transform(tfidf_matrix)   # N × k
        doc_lsa_normed = normalize(doc_lsa, norm="l2")

        self.index = {
            "docIDs":          docIDs,
            # BM25 data
            "tf_raw":          tf_raw,
            "doc_lens":        doc_lens,
            "avgdl":           avgdl,
            "idf":             idf,
            # LSA data
            "svd":             svd,
            "doc_lsa_normed":  doc_lsa_normed,
            "term2idx":        term2idx,
            "df":              df,
            # shared
            "N":               N,
            "V":               V,
        }

    def rank(self, queries):
        doc_IDs_ordered = []

        if self.index is None:
            return doc_IDs_ordered

        docIDs         = self.index["docIDs"]
        tf_raw         = self.index["tf_raw"]
        doc_lens       = self.index["doc_lens"]
        avgdl          = self.index["avgdl"]
        idf            = self.index["idf"]
        svd            = self.index["svd"]
        doc_lsa_normed = self.index["doc_lsa_normed"]
        term2idx       = self.index["term2idx"]
        df             = self.index["df"]
        N              = self.index["N"]
        V              = self.index["V"]
        k1, b, alpha   = self.k1, self.b, self.alpha

        for query in queries:
            q_tokens = [t.lower() for sent in query for t in sent]
            q_counts = defaultdict(int)
            for t in q_tokens:
                q_counts[t] += 1

            # ── BM25 scores ────────────────────────────────────────────────
            bm25_scores = np.zeros(N, dtype=np.float64)
            for idx, (counts, dl) in enumerate(zip(tf_raw, doc_lens)):
                score = 0.0
                for term, _ in q_counts.items():
                    if term not in idf:
                        continue
                    tf      = counts.get(term, 0)
                    tf_norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
                    score  += idf[term] * tf_norm
                bm25_scores[idx] = score

            # ── LSA cosine scores ──────────────────────────────────────────
            total_q = sum(q_counts.values()) or 1
            q_vec   = np.zeros(V, dtype=np.float32)
            for term, cnt in q_counts.items():
                if term in term2idx:
                    tf_val  = cnt / total_q
                    idf_val = math.log(N / df[term])
                    q_vec[term2idx[term]] = tf_val * idf_val

            q_lsa  = svd.transform(q_vec.reshape(1, -1))[0]
            q_norm = np.linalg.norm(q_lsa)

            if q_norm > 0:
                lsa_scores = doc_lsa_normed @ (q_lsa / q_norm)
            else:
                lsa_scores = np.zeros(N, dtype=np.float64)

            # ── min-max normalise each score vector to [0, 1] ─────────────
            def minmax(v):
                lo, hi = v.min(), v.max()
                return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

            bm25_norm = minmax(bm25_scores)
            lsa_norm  = minmax(lsa_scores)

            # ── weighted combination ───────────────────────────────────────
            combined = alpha * bm25_norm + (1 - alpha) * lsa_norm

            ranked = sorted(
                zip(docIDs, combined.tolist()),
                key=lambda x: (-x[1], x[0])
            )
            doc_IDs_ordered.append([doc_id for doc_id, _ in ranked])

        return doc_IDs_ordered
