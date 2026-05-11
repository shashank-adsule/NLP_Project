"""
Hyperparameter sweep for the BM25+LSA hybrid model.

Stages
------
1. Load already-preprocessed docs/queries from output/ (skips the ~3 s pipeline).
2. Stage A — alpha sweep: fix BM25(k1=1.5,b=0.75) + LSA(n=300), vary alpha 0→1.
3. Stage B — BM25 params: fix best-alpha + LSA(n=300), sweep k1 × b grid.
4. Stage C — n_components: fix best-alpha + best-(k1,b), sweep LSA dims.
5. Stage D — Reciprocal Rank Fusion: rank-level combination, no score normalisation.

Writes results to output/hybrid_sweep_results.json and prints a summary table.
"""

import json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT      = Path(__file__).resolve().parent.parent
OUT       = ROOT / "output"
CRANFIELD = ROOT / "cranfield"

sys.path.insert(0, str(ROOT / "src"))
from evaluation import Evaluation

# ── load data ──────────────────────────────────────────────────────────────────
print("Loading preprocessed data …")
proc_docs    = json.load(open(OUT / "stopword_removed_docs.txt"))
proc_queries = json.load(open(OUT / "stopword_removed_queries.txt"))
qrels        = json.load(open(CRANFIELD / "cran_qrels.json"))
queries_meta = json.load(open(CRANFIELD / "cran_queries.json"))
docs_meta    = json.load(open(CRANFIELD / "cran_docs.json"))
query_ids    = [item["query number"] for item in queries_meta]
doc_ids      = [item["id"]           for item in docs_meta]
N            = len(proc_docs)
evaluator    = Evaluation()

# ── evaluation helper ──────────────────────────────────────────────────────────
def evaluate(rankings):
    """Return (nDCG@10, MAP@10) for a ranked list."""
    ndcg = evaluator.meanNDCG(rankings, query_ids, qrels, 10)
    mAP  = evaluator.meanAveragePrecision(rankings, query_ids, qrels, 10)
    return ndcg, mAP

# ── score helpers ──────────────────────────────────────────────────────────────
def minmax(v):
    lo, hi = v.min(), v.max()
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

def combine_scores(bm25_mat, lsa_mat, alpha):
    """Combine pre-computed score matrices (n_queries × n_docs) at given alpha."""
    rankings = []
    for q in range(len(bm25_mat)):
        bm = minmax(bm25_mat[q])
        ls = minmax(lsa_mat[q])
        combined = alpha * bm + (1 - alpha) * ls
        ranked = sorted(zip(doc_ids, combined.tolist()), key=lambda x: (-x[1], x[0]))
        rankings.append([d for d, _ in ranked])
    return rankings

# ── BM25 raw score matrix ──────────────────────────────────────────────────────
def build_bm25_scores(k1=1.5, b=0.75):
    tf_raw, doc_lens = [], []
    for doc in proc_docs:
        counts = defaultdict(int)
        for sent in doc:
            for tok in sent:
                counts[tok.lower()] += 1
        tf_raw.append(counts)
        doc_lens.append(sum(counts.values()))

    avgdl = sum(doc_lens) / N
    df    = defaultdict(int)
    for counts in tf_raw:
        for t in counts:
            df[t] += 1

    idf = {t: math.log((N - d + 0.5) / (d + 0.5) + 1) for t, d in df.items()}

    Q = len(proc_queries)
    scores = np.zeros((Q, N), dtype=np.float64)
    for qi, query in enumerate(proc_queries):
        q_counts = defaultdict(int)
        for sent in query:
            for tok in sent:
                q_counts[tok.lower()] += 1
        for di, (counts, dl) in enumerate(zip(tf_raw, doc_lens)):
            s = 0.0
            for term in q_counts:
                if term not in idf:
                    continue
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                denom   = tf + k1 * (1 - b + b * dl / avgdl)
                tf_norm = tf * (k1 + 1) / denom if denom > 0 else 0.0
                s      += idf[term] * tf_norm
            scores[qi, di] = s
    return scores

# ── LSA raw score matrix ───────────────────────────────────────────────────────
def build_lsa_scores(n_components=300):
    tf_raw = []
    df     = defaultdict(int)
    for doc in proc_docs:
        counts = defaultdict(int)
        for sent in doc:
            for tok in sent:
                counts[tok.lower()] += 1
        tf_raw.append(counts)
        for t in counts:
            df[t] += 1

    vocab    = sorted(df.keys())
    term2idx = {t: i for i, t in enumerate(vocab)}
    V        = len(vocab)

    tfidf_matrix = np.zeros((N, V), dtype=np.float32)
    for i, counts in enumerate(tf_raw):
        total = sum(counts.values()) or 1
        for term, cnt in counts.items():
            tfidf_matrix[i, term2idx[term]] = (cnt / total) * math.log(N / df[term])

    k   = min(n_components, N - 1, V - 1)
    svd = TruncatedSVD(n_components=k, random_state=42, n_iter=10)
    doc_lsa_normed = normalize(svd.fit_transform(tfidf_matrix), norm="l2")

    Q      = len(proc_queries)
    scores = np.zeros((Q, N), dtype=np.float64)
    for qi, query in enumerate(proc_queries):
        q_counts = defaultdict(int)
        for sent in query:
            for tok in sent:
                q_counts[tok.lower()] += 1
        total_q = sum(q_counts.values()) or 1
        q_vec   = np.zeros(V, dtype=np.float32)
        for term, cnt in q_counts.items():
            if term in term2idx:
                q_vec[term2idx[term]] = (cnt / total_q) * math.log(N / df[term])

        q_lsa  = svd.transform(q_vec.reshape(1, -1))[0]
        q_norm = np.linalg.norm(q_lsa)
        if q_norm > 0:
            scores[qi] = doc_lsa_normed @ (q_lsa / q_norm)
    return scores

# ── Reciprocal Rank Fusion ─────────────────────────────────────────────────────
def rrf(bm25_mat, lsa_mat, k=60):
    """
    Combine rankings using RRF.  k=60 is the standard constant from
    Cormack, Clarke & Buettcher (SIGIR 2009).
    """
    Q        = len(bm25_mat)
    rankings = []
    for qi in range(Q):
        bm25_order = np.argsort(-bm25_mat[qi])
        lsa_order  = np.argsort(-lsa_mat[qi])

        bm25_rank = np.empty(N, dtype=np.float64)
        lsa_rank  = np.empty(N, dtype=np.float64)
        bm25_rank[bm25_order] = np.arange(1, N + 1)
        lsa_rank[lsa_order]   = np.arange(1, N + 1)

        rrf_score = 1 / (k + bm25_rank) + 1 / (k + lsa_rank)
        ranked    = sorted(zip(doc_ids, rrf_score.tolist()),
                           key=lambda x: (-x[1], x[0]))
        rankings.append([d for d, _ in ranked])
    return rankings

# ══════════════════════════════════════════════════════════════════════════════
print("\n[Stage A] Alpha sweep  (BM25 k1=1.5 b=0.75, LSA n=300)")
print("─" * 55)

t0           = time.time()
bm25_default = build_bm25_scores(k1=1.5, b=0.75)
lsa_default  = build_lsa_scores(n_components=300)
print(f"  Score matrices built in {time.time()-t0:.1f}s")

alphas       = [round(a * 0.05, 2) for a in range(21)]   # 0.00, 0.05, … 1.00
alpha_results = []
print(f"\n  {'alpha':>6}  {'nDCG@10':>9}  {'MAP@10':>9}")
print(f"  {'------':>6}  {'---------':>9}  {'---------':>9}")
for alpha in alphas:
    r        = combine_scores(bm25_default, lsa_default, alpha)
    nd, mp   = evaluate(r)
    alpha_results.append({"alpha": alpha, "nDCG@10": nd, "MAP@10": mp})
    print(f"  {alpha:>6.2f}  {nd:>9.4f}  {mp:>9.4f}")

best_alpha_row = max(alpha_results, key=lambda x: x["nDCG@10"])
best_alpha     = best_alpha_row["alpha"]
print(f"\n  Best alpha = {best_alpha}  →  nDCG@10={best_alpha_row['nDCG@10']:.4f}  MAP@10={best_alpha_row['MAP@10']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
print(f"\n[Stage B] BM25 k1 × b sweep  (alpha={best_alpha}, LSA n=300)")
print("─" * 55)

k1_grid = [1.2, 1.5, 2.0]
b_grid  = [0.25, 0.5, 0.75, 1.0]
bm25_results = []
print(f"\n  {'k1':>4}  {'b':>5}  {'nDCG@10':>9}  {'MAP@10':>9}")
print(f"  {'----':>4}  {'-----':>5}  {'---------':>9}  {'---------':>9}")
for k1 in k1_grid:
    for b in b_grid:
        bm = build_bm25_scores(k1=k1, b=b)
        r  = combine_scores(bm, lsa_default, best_alpha)
        nd, mp = evaluate(r)
        bm25_results.append({"k1": k1, "b": b, "nDCG@10": nd, "MAP@10": mp})
        print(f"  {k1:>4.1f}  {b:>5.2f}  {nd:>9.4f}  {mp:>9.4f}")

best_bm25 = max(bm25_results, key=lambda x: x["nDCG@10"])
best_k1, best_b = best_bm25["k1"], best_bm25["b"]
print(f"\n  Best k1={best_k1}, b={best_b}  →  nDCG@10={best_bm25['nDCG@10']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
print(f"\n[Stage C] LSA n_components sweep  (alpha={best_alpha}, k1={best_k1}, b={best_b})")
print("─" * 55)

bm25_best    = build_bm25_scores(k1=best_k1, b=best_b)
n_comp_grid  = [50, 100, 150, 200, 250, 300, 350, 400]
lsa_results  = []
print(f"\n  {'n':>4}  {'nDCG@10':>9}  {'MAP@10':>9}")
print(f"  {'----':>4}  {'---------':>9}  {'---------':>9}")
for n in n_comp_grid:
    ls = build_lsa_scores(n_components=n)
    r  = combine_scores(bm25_best, ls, best_alpha)
    nd, mp = evaluate(r)
    lsa_results.append({"n_components": n, "nDCG@10": nd, "MAP@10": mp})
    print(f"  {n:>4d}  {nd:>9.4f}  {mp:>9.4f}")

best_lsa = max(lsa_results, key=lambda x: x["nDCG@10"])
best_n   = best_lsa["n_components"]
print(f"\n  Best n_components={best_n}  →  nDCG@10={best_lsa['nDCG@10']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
print(f"\n[Stage D] Reciprocal Rank Fusion  (k1={best_k1}, b={best_b}, LSA n={best_n})")
print("─" * 55)

lsa_best   = build_lsa_scores(n_components=best_n)
rrf_results = []
for k_rrf in [30, 60, 100]:
    r      = rrf(bm25_best, lsa_best, k=k_rrf)
    nd, mp = evaluate(r)
    rrf_results.append({"rrf_k": k_rrf, "nDCG@10": nd, "MAP@10": mp})
    print(f"  RRF k={k_rrf:>3d}  →  nDCG@10={nd:.4f}  MAP@10={mp:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# Final best config
best_lsa_mat  = build_lsa_scores(n_components=best_n)
best_bm25_mat = build_bm25_scores(k1=best_k1, b=best_b)
final_r       = combine_scores(best_bm25_mat, best_lsa_mat, best_alpha)
final_nd, final_mp = evaluate(final_r)

print("\n" + "═" * 55)
print("BEST CONFIG")
print(f"  alpha={best_alpha}, k1={best_k1}, b={best_b}, n_components={best_n}")
print(f"  nDCG@10 = {final_nd:.4f}   MAP@10 = {final_mp:.4f}")
print("═" * 55)

# ── Save ───────────────────────────────────────────────────────────────────────
out = {
    "best_config":   {"alpha": best_alpha, "k1": best_k1, "b": best_b, "n_components": best_n},
    "alpha_sweep":   alpha_results,
    "bm25_sweep":    bm25_results,
    "lsa_sweep":     lsa_results,
    "rrf_results":   rrf_results,
    "final_nDCG@10": final_nd,
    "final_MAP@10":  final_mp,
}
json.dump(out, open(OUT / "hybrid_sweep_results.json", "w"), indent=2)
print(f"\nResults saved → output/hybrid_sweep_results.json")
