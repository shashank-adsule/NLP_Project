from util import *

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import nltk
from sklearn.preprocessing import normalize

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


class ESAInformationRetrieval():
    """
    ESA-based query expansion IR — Gabrilovich & Markovitch (2007).

    Instead of direct retrieval in concept space (which fails on a
    homogeneous corpus like Cranfield because every doc activates the
    same aeronautics/science concepts), ESA is used here as a
    **query expansion** engine:

      1. Project the query into the Wikipedia concept space.
      2. Identify the top-k most activated concepts.
      3. Extract the top-m discriminative terms from those concepts.
      4. Augment the original query with the discovered terms.
      5. Rank documents by cosine similarity to the expanded TF-IDF query.

    This exploits Wikipedia's knowledge of semantic relatedness (boundary
    layer → adverse pressure gradient → separation → reattachment) while
    using TF-IDF for robust final matching — the combination that works
    best for domain-specific corpora.

    Pre-fetch concept file once:  cd src && python fetch_wiki_concepts.py
    """

    DEFAULT_CONCEPTS = (
        Path(__file__).resolve().parent.parent / "data" / "wiki_concepts.json"
    )

    def __init__(
        self,
        concepts_file=None,
        n_expansion_concepts=3,
        n_expansion_terms=8,
        expansion_weight=0.1,
        min_concept_df=2,
    ):
        self.concepts_file = Path(concepts_file) if concepts_file else self.DEFAULT_CONCEPTS
        self.n_expansion_concepts = n_expansion_concepts
        self.n_expansion_terms    = n_expansion_terms
        self.expansion_weight     = expansion_weight   # weight of expanded vs original terms
        self.min_concept_df       = min_concept_df
        self.index = None

        self._stemmer    = PorterStemmer()
        self._stop_words = set(stopwords.words("english"))

    # ── Preprocessing ──────────────────────────────────────────────────────────

    def _preprocess(self, text):
        """Tokenise + stem + remove stopwords from raw text."""
        tokens = re.findall(r"[a-zA-Z]+", text.lower())
        return [
            self._stemmer.stem(t)
            for t in tokens
            if t not in self._stop_words and len(t) > 1
        ]

    def _load_concepts(self):
        if not self.concepts_file.exists():
            raise FileNotFoundError(
                f"\n[ESA] Concept file not found: {self.concepts_file}\n"
                "Run once:  cd src && python fetch_wiki_concepts.py\n"
            )
        return json.load(open(self.concepts_file))

    # ── Index build ────────────────────────────────────────────────────────────

    def buildIndex(self, docs, docIDs):
        """
        Build TF-IDF corpus index AND the ESA concept matrix.

        Parameters
        ----------
        docs : list of list of list of str
            Pre-processed corpus: doc → sentence → token (already stemmed)
        docIDs : list
        """
        N = len(docs)

        # ── Corpus TF-IDF (used for final ranking) ─────────────────────────
        tf_raw, df_corpus = [], defaultdict(int)
        for doc in docs:
            counts = defaultdict(int)
            for sent in doc:
                for tok in sent:
                    counts[tok.lower()] += 1
            tf_raw.append(counts)
            for t in counts:
                df_corpus[t] += 1

        tfidf_docs = []
        for counts in tf_raw:
            total = sum(counts.values()) or 1
            vec = {}
            for t, cnt in counts.items():
                vec[t] = (cnt / total) * math.log(N / df_corpus[t])
            tfidf_docs.append(vec)

        # ── Wikipedia concept space ────────────────────────────────────────
        raw_concepts = self._load_concepts()
        concept_titles = list(raw_concepts.keys())
        C = len(concept_titles)
        print(f"[ESA] {C} Wikipedia concepts loaded", flush=True)

        concept_token_lists = [self._preprocess(txt) for txt in raw_concepts.values()]

        df_c = defaultdict(int)
        concept_tf_raw = []
        for ctok in concept_token_lists:
            counts = defaultdict(int)
            for t in ctok:
                counts[t] += 1
            concept_tf_raw.append(counts)
            for t in counts:
                df_c[t] += 1

        c_vocab = sorted(t for t, d in df_c.items() if d >= self.min_concept_df)
        term2idx = {t: i for i, t in enumerate(c_vocab)}
        V = len(c_vocab)
        print(f"[ESA] Concept vocab: {V} terms", flush=True)

        # Concept TF-IDF matrix  (C × V)
        concept_matrix = np.zeros((C, V), dtype=np.float32)
        for c, counts in enumerate(concept_tf_raw):
            total = sum(counts.values()) or 1
            for term, cnt in counts.items():
                if term in term2idx:
                    tf  = cnt / total
                    idf = math.log((C + 1) / (df_c[term] + 1))
                    concept_matrix[c, term2idx[term]] = tf * idf

        # L2-normalise each concept row → cosine = dot product
        concept_matrix_normed = normalize(concept_matrix, norm="l2")

        # Pre-compute top-m terms per concept for fast expansion
        concept_top_terms = []
        for c in range(C):
            row = concept_matrix[c]
            top_idx = np.argsort(row)[::-1][: self.n_expansion_terms * 3]
            concept_top_terms.append(
                [(c_vocab[i], float(row[i])) for i in top_idx if row[i] > 0]
            )

        self.index = {
            "docIDs":                docIDs,
            "tfidf_docs":            tfidf_docs,
            "df_corpus":             df_corpus,
            "N":                     N,
            "concept_matrix_normed": concept_matrix_normed,
            "concept_top_terms":     concept_top_terms,
            "term2idx":              term2idx,
            "c_vocab":               c_vocab,
            "C":                     C,
            "V":                     V,
        }

    # ── ESA query expansion ────────────────────────────────────────────────────

    def _expand_query(self, query_tokens):
        """
        Use ESA to find semantically related terms and add them to the query.

        Returns
        -------
        dict
            {term: weight} covering both original and expanded terms
        """
        term2idx       = self.index["term2idx"]
        concept_matrix = self.index["concept_matrix_normed"]
        concept_top_terms = self.index["concept_top_terms"]
        V              = self.index["V"]

        # ── Original query TF vector in concept vocab ──────────────────────
        q_counts = defaultdict(int)
        total = 0
        for t in query_tokens:
            tl = t.lower()
            if tl in term2idx:
                q_counts[tl] += 1
                total += 1

        if total == 0:
            return {}

        qv = np.zeros(V, dtype=np.float32)
        for t, cnt in q_counts.items():
            qv[term2idx[t]] = cnt / total

        # ── Project into concept space ─────────────────────────────────────
        q_concept = concept_matrix @ qv   # (C,)
        q_norm    = np.linalg.norm(q_concept)
        if q_norm == 0:
            return {}
        q_concept /= q_norm

        # ── Top-k activated concepts ───────────────────────────────────────
        top_concept_idx = np.argsort(q_concept)[::-1][: self.n_expansion_concepts]

        # ── Collect expansion terms weighted by concept activation ─────────
        expansion = defaultdict(float)
        for c_idx in top_concept_idx:
            activation = float(q_concept[c_idx])
            if activation <= 0:
                break
            for term, weight in concept_top_terms[c_idx][: self.n_expansion_terms]:
                expansion[term] += activation * weight

        return expansion

    # ── Ranking ────────────────────────────────────────────────────────────────

    def rank(self, queries):
        """
        Rank documents for each query using ESA-expanded TF-IDF.

        Parameters
        ----------
        queries : list of list of list of str

        Returns
        -------
        list of list of int
        """
        doc_IDs_ordered = []

        if self.index is None:
            return doc_IDs_ordered

        docIDs     = self.index["docIDs"]
        tfidf_docs = self.index["tfidf_docs"]
        df_corpus  = self.index["df_corpus"]
        N          = self.index["N"]

        for query in queries:
            # ── Flatten query tokens ───────────────────────────────────────
            q_tokens = [tok.lower() for sent in query for tok in sent]

            # ── Original TF-IDF query vector ──────────────────────────────
            q_counts = defaultdict(int)
            for t in q_tokens:
                q_counts[t] += 1
            total_q = sum(q_counts.values()) or 1

            q_vec = {}
            for t, cnt in q_counts.items():
                if t in df_corpus:
                    q_vec[t] = (cnt / total_q) * math.log(N / df_corpus[t])

            if not q_vec:
                doc_IDs_ordered.append(list(docIDs))
                continue

            # ── ESA query expansion ────────────────────────────────────────
            expansion = self._expand_query(q_tokens)

            # Merge: original terms at weight 1, expansion at expansion_weight
            # (only add expansion terms that are in the corpus vocabulary)
            merged_q = dict(q_vec)
            for term, exp_weight in expansion.items():
                if term in df_corpus:
                    corpus_idf = math.log(N / df_corpus[term])
                    add = self.expansion_weight * exp_weight * corpus_idf
                    merged_q[term] = merged_q.get(term, 0) + add

            # L2-normalise merged query
            q_mag = math.sqrt(sum(v * v for v in merged_q.values()))
            if q_mag == 0:
                doc_IDs_ordered.append(list(docIDs))
                continue
            merged_q = {t: v / q_mag for t, v in merged_q.items()}

            # ── Score every document ───────────────────────────────────────
            scores = []
            for idx, doc_vec in enumerate(tfidf_docs):
                # dot product in TF-IDF space (documents are NOT pre-normalised)
                dot = sum(merged_q.get(t, 0) * doc_vec.get(t, 0) for t in merged_q)
                d_mag = math.sqrt(sum(v * v for v in doc_vec.values()))
                sim = dot / d_mag if d_mag > 0 else 0.0
                scores.append((docIDs[idx], sim))

            scores.sort(key=lambda x: (-x[1], x[0]))
            doc_IDs_ordered.append([d for d, _ in scores])

        return doc_IDs_ordered
