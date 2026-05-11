"""
hypothesis_testing.py
=====================
Five-way comparison: TF-IDF (baseline) vs BM25 vs LSA (k=300) vs ESA vs Hybrid (BM25+LSA).

Hypothesis tests (Wilcoxon signed-rank, one-tailed):
  H1 (each model) : MAP@10(model) > MAP@10(TF-IDF)

Output
------
  output/hypothesis_test_results.txt   — full text report
  output/comparison_plot.png           — all 6 metrics vs k (five models)
  output/per_query_ap_plot.png         — per-query AP@10 scatter
"""

import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

current_dir = Path(__file__).resolve().parent
CRANFIELD   = current_dir.parent / "cranfield"
OUTPUT_DIR  = current_dir.parent / "output"
sys.path.insert(0, str(current_dir))

os.makedirs(OUTPUT_DIR, exist_ok=True)

from sentenceSegmentation         import SentenceSegmentation
from tokenization                 import Tokenization
from inflectionReduction          import InflectionReduction
from stopwordRemoval              import StopwordRemoval
from informationRetrieval         import InformationRetrieval
from bm25InformationRetrieval     import BM25InformationRetrieval
from improvedInformationRetrieval import ImprovedInformationRetrieval
from esaInformationRetrieval      import ESAInformationRetrieval
from hybridInformationRetrieval   import HybridInformationRetrieval
from evaluation                   import Evaluation


def preprocess_corpus(texts, seg, tok, red, sw):
    segmented = [seg.punkt(t)        for t in texts]
    tokenized = [tok.pennTreeBank(s) for s in segmented]
    reduced   = [red.reduce(t)       for t in tokenized]
    cleaned   = [sw.fromList(r)      for r in reduced]
    return cleaned


def per_query_ap(doc_IDs_ordered, query_ids, qrels, k=10):
    ev  = Evaluation()
    aps = []
    for i, qid in enumerate(query_ids):
        true_ids = ev._get_true_doc_IDs(qid, qrels)
        if not true_ids:
            aps.append(None)
            continue
        aps.append(ev.queryAveragePrecision(doc_IDs_ordered[i], qid, true_ids, k))
    return aps


def full_metrics(doc_IDs_ordered, query_ids, qrels):
    ev  = Evaluation()
    out = {m: [] for m in ["precisions", "recalls", "fscores", "MAPs", "nDCGs", "MRRs"]}
    for k in range(1, 11):
        out["precisions"].append(ev.meanPrecision(doc_IDs_ordered, query_ids, qrels, k))
        out["recalls"].append(ev.meanRecall(doc_IDs_ordered, query_ids, qrels, k))
        out["fscores"].append(ev.meanFscore(doc_IDs_ordered, query_ids, qrels, k))
        out["MAPs"].append(ev.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, k))
        out["nDCGs"].append(ev.meanNDCG(doc_IDs_ordered, query_ids, qrels, k))
        out["MRRs"].append(ev.meanReciprocalRank(doc_IDs_ordered, query_ids, qrels, k))
    return out


def wilcoxon_test(ap_improved, ap_baseline):
    """One-tailed Wilcoxon signed-rank: H1 = improved > baseline."""
    pairs   = [(a, b) for a, b in zip(ap_improved, ap_baseline)
               if a is not None and b is not None]
    arr_imp = np.array([a for a, _ in pairs])
    arr_bas = np.array([b for _, b in pairs])
    stat, p = stats.wilcoxon(arr_imp, arr_bas, alternative="greater")
    return arr_imp, arr_bas, stat, p


def main():
    # ── Load data ─────────────────────────────────────────────────────────────
    queries_json = json.load(open(CRANFIELD / "cran_queries.json"))
    query_ids    = [item["query number"] for item in queries_json]
    queries      = [item["query"]        for item in queries_json]

    docs_json = json.load(open(CRANFIELD / "cran_docs.json"))
    doc_ids   = [item["id"]   for item in docs_json]
    docs      = [item["body"] for item in docs_json]

    qrels = json.load(open(CRANFIELD / "cran_qrels.json"))

    # ── Preprocess once (shared across all models) ────────────────────────────
    seg = SentenceSegmentation()
    tok = Tokenization()
    red = InflectionReduction()
    sw  = StopwordRemoval()

    print("Preprocessing queries ...", flush=True)
    proc_queries = preprocess_corpus(queries, seg, tok, red, sw)
    print("Preprocessing documents ...", flush=True)
    proc_docs = preprocess_corpus(docs, seg, tok, red, sw)
    print("Done.\n")

    # ── TF-IDF baseline ───────────────────────────────────────────────────────
    print("=== Baseline: TF-IDF ===")
    t0 = time.time()
    ir_tfidf = InformationRetrieval()
    ir_tfidf.buildIndex(proc_docs, doc_ids)
    ranked_tfidf = ir_tfidf.rank(proc_queries)
    t_tfidf  = time.time() - t0
    m_tfidf  = full_metrics(ranked_tfidf, query_ids, qrels)
    ap_tfidf = per_query_ap(ranked_tfidf, query_ids, qrels)
    print(f"  MAP@10={m_tfidf['MAPs'][-1]:.4f}  MRR@10={m_tfidf['MRRs'][-1]:.4f}  "
          f"nDCG@10={m_tfidf['nDCGs'][-1]:.4f}  time={t_tfidf:.2f}s")

    # ── BM25 ──────────────────────────────────────────────────────────────────
    print("\n=== Experiment 1: BM25 (k1=1.5, b=0.75) ===")
    t0 = time.time()
    ir_bm25 = BM25InformationRetrieval(k1=1.5, b=0.75)
    ir_bm25.buildIndex(proc_docs, doc_ids)
    ranked_bm25 = ir_bm25.rank(proc_queries)
    t_bm25  = time.time() - t0
    m_bm25  = full_metrics(ranked_bm25, query_ids, qrels)
    ap_bm25 = per_query_ap(ranked_bm25, query_ids, qrels)
    print(f"  MAP@10={m_bm25['MAPs'][-1]:.4f}  MRR@10={m_bm25['MRRs'][-1]:.4f}  "
          f"nDCG@10={m_bm25['nDCGs'][-1]:.4f}  time={t_bm25:.2f}s")

    # ── LSA (k=300) ───────────────────────────────────────────────────────────
    print("\n=== Experiment 2: LSA (k=300) ===")
    t0 = time.time()
    ir_lsa = ImprovedInformationRetrieval(n_components=300)
    ir_lsa.buildIndex(proc_docs, doc_ids)
    ranked_lsa = ir_lsa.rank(proc_queries)
    t_lsa  = time.time() - t0
    m_lsa  = full_metrics(ranked_lsa, query_ids, qrels)
    ap_lsa = per_query_ap(ranked_lsa, query_ids, qrels)
    print(f"  MAP@10={m_lsa['MAPs'][-1]:.4f}  MRR@10={m_lsa['MRRs'][-1]:.4f}  "
          f"nDCG@10={m_lsa['nDCGs'][-1]:.4f}  time={t_lsa:.2f}s")

    # ── ESA ───────────────────────────────────────────────────────────────────
    print("\n=== Experiment 3: ESA (Wikipedia concepts) ===")
    t0 = time.time()
    ir_esa = ESAInformationRetrieval()
    ir_esa.buildIndex(proc_docs, doc_ids)
    ranked_esa = ir_esa.rank(proc_queries)
    t_esa  = time.time() - t0
    m_esa  = full_metrics(ranked_esa, query_ids, qrels)
    ap_esa = per_query_ap(ranked_esa, query_ids, qrels)
    print(f"  MAP@10={m_esa['MAPs'][-1]:.4f}  MRR@10={m_esa['MRRs'][-1]:.4f}  "
          f"nDCG@10={m_esa['nDCGs'][-1]:.4f}  time={t_esa:.2f}s")

    # ── Hybrid BM25+LSA ───────────────────────────────────────────────────────
    print("\n=== Experiment 4: Hybrid BM25+LSA (alpha=0.4, k1=1.2, b=0.5, n=150) ===")
    t0 = time.time()
    ir_hybrid = HybridInformationRetrieval(k1=1.2, b=0.5, n_components=150, alpha=0.4)
    ir_hybrid.buildIndex(proc_docs, doc_ids)
    ranked_hybrid = ir_hybrid.rank(proc_queries)
    t_hybrid  = time.time() - t0
    m_hybrid  = full_metrics(ranked_hybrid, query_ids, qrels)
    ap_hybrid = per_query_ap(ranked_hybrid, query_ids, qrels)
    print(f"  MAP@10={m_hybrid['MAPs'][-1]:.4f}  MRR@10={m_hybrid['MRRs'][-1]:.4f}  "
          f"nDCG@10={m_hybrid['nDCGs'][-1]:.4f}  time={t_hybrid:.2f}s")

    # ── Hypothesis tests ──────────────────────────────────────────────────────
    arr_bm25,   arr_tfidf, stat_bm25,   p_bm25   = wilcoxon_test(ap_bm25,   ap_tfidf)
    arr_lsa,    _,         stat_lsa,    p_lsa    = wilcoxon_test(ap_lsa,    ap_tfidf)
    arr_esa,    _,         stat_esa,    p_esa    = wilcoxon_test(ap_esa,    ap_tfidf)
    arr_hybrid, _,         stat_hybrid, p_hybrid = wilcoxon_test(ap_hybrid, ap_tfidf)

    map_tfidf  = float(arr_tfidf.mean())
    map_bm25   = float(arr_bm25.mean())
    map_lsa    = float(arr_lsa.mean())
    map_esa    = float(arr_esa.mean())
    map_hybrid = float(arr_hybrid.mean())

    # ── Text report ───────────────────────────────────────────────────────────
    W = 72
    lines = []
    lines.append("=" * W)
    lines.append("  FIVE-WAY COMPARISON: TF-IDF vs BM25 vs LSA vs ESA vs Hybrid (Cranfield)")
    lines.append("=" * W)

    lines.append(f"\n  Queries evaluated : {len(arr_tfidf)}")
    lines.append(f"\n  {'Model':<30} {'MAP@10':>8} {'MRR@10':>8} {'nDCG@10':>9} "
                 f"{'P@10':>7} {'R@10':>7} {'Time':>7}")
    lines.append("  " + "-" * 70)
    for label, m, t in [
        ("TF-IDF (baseline)",                m_tfidf,  t_tfidf),
        ("BM25 (k1=1.5, b=0.75)",            m_bm25,   t_bm25),
        ("LSA (k=300)",                       m_lsa,    t_lsa),
        ("ESA (Wikipedia)",                   m_esa,    t_esa),
        ("Hybrid BM25+LSA (tuned)",           m_hybrid, t_hybrid),
    ]:
        lines.append(
            f"  {label:<30} {m['MAPs'][-1]:>8.4f} {m['MRRs'][-1]:>8.4f} "
            f"{m['nDCGs'][-1]:>9.4f} {m['precisions'][-1]:>7.4f} "
            f"{m['recalls'][-1]:>7.4f} {t:>6.1f}s"
        )

    lines.append(f"\n" + "-" * W)
    lines.append("  WILCOXON SIGNED-RANK TEST (one-tailed: model > TF-IDF, on per-query AP@10)")
    lines.append("-" * W)

    for label, stat, p, map_imp in [
        ("BM25 vs TF-IDF",    stat_bm25,   p_bm25,   map_bm25),
        ("LSA vs TF-IDF",     stat_lsa,    p_lsa,    map_lsa),
        ("ESA vs TF-IDF",     stat_esa,    p_esa,    map_esa),
        ("Hybrid vs TF-IDF",  stat_hybrid, p_hybrid, map_hybrid),
    ]:
        rel = (map_imp - map_tfidf) / map_tfidf * 100
        lines.append(f"\n  {label}")
        lines.append(f"    MAP gain  : {rel:+.2f}%")
        lines.append(f"    W-stat    : {stat:.2f}")
        lines.append(f"    p-value   : {p:.6f}")
        decision = (
            "*** REJECT H0 — statistically significant (p < 0.05) ***"
            if p < 0.05
            else "Fail to reject H0 (p >= 0.05)"
        )
        lines.append(f"    Decision  : {decision}")

    lines.append("\n" + "=" * W)

    report = "\n".join(lines)
    print("\n" + report)

    report_path = OUTPUT_DIR / "hypothesis_test_results.txt"
    with open(report_path, "w") as f:
        f.write(report + "\n")
    print(f"\n[Saved] {report_path}")

    # ── Plot 1: all 6 metrics vs k — five models ──────────────────────────────
    ks = list(range(1, 11))
    metric_pairs = [
        ("Precision", "precisions"), ("Recall",    "recalls"),
        ("F0.5-Score", "fscores"),   ("MAP",       "MAPs"),
        ("nDCG",       "nDCGs"),     ("MRR",       "MRRs"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    styles = [
        ("TF-IDF",              m_tfidf,  "steelblue",  "o",  "-"),
        ("BM25",                m_bm25,   "darkorange",  "D",  "--"),
        ("LSA (k=300)",         m_lsa,    "seagreen",   "^",  "-"),
        ("ESA (Wikipedia)",     m_esa,    "tomato",     "s",  ":"),
        ("Hybrid BM25+LSA",     m_hybrid, "mediumpurple","*",  "-"),
    ]
    for ax, (name, key) in zip(axes, metric_pairs):
        for label, m, color, marker, ls in styles:
            ax.plot(ks, m[key], marker=marker, label=label,
                    color=color, linewidth=1.8, markersize=5, linestyle=ls)
        ax.set_title(name)
        ax.set_xlabel("k")
        ax.set_ylabel(name)
        ax.set_xticks(ks)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle("All five models — Cranfield (metrics vs k)", fontsize=13)
    plt.tight_layout()
    comp_path = OUTPUT_DIR / "comparison_plot.png"
    plt.savefig(comp_path, dpi=150)
    plt.close()
    print(f"[Saved] {comp_path}")

    # ── Plot 2: per-query AP scatter ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(arr_tfidf, arr_bm25,   alpha=0.40, s=12, color="darkorange",
               marker="D", label="BM25")
    ax.scatter(arr_tfidf, arr_lsa,    alpha=0.40, s=12, color="seagreen",
               marker="^", label="LSA (k=300)")
    ax.scatter(arr_tfidf, arr_esa,    alpha=0.30, s=10, color="tomato",
               marker="s", label="ESA (Wikipedia)")
    ax.scatter(arr_tfidf, arr_hybrid, alpha=0.50, s=16, color="mediumpurple",
               marker="*", label="Hybrid BM25+LSA")
    lim = max(arr_tfidf.max(), arr_hybrid.max()) + 0.02
    ax.plot([0, lim], [0, lim], "k--", linewidth=1, label="Equal performance")
    ax.set_xlabel("AP@10  TF-IDF (baseline)")
    ax.set_ylabel("AP@10  Improved model")
    ax.set_title("Per-query AP@10: all improved models vs TF-IDF baseline")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    scatter_path = OUTPUT_DIR / "per_query_ap_plot.png"
    plt.savefig(scatter_path, dpi=150)
    plt.close()
    print(f"[Saved] {scatter_path}")

    # ── Save metric JSONs ─────────────────────────────────────────────────────
    json.dump(m_tfidf,  open(OUTPUT_DIR / "metrics_tfidf.json",  "w"), indent=2)
    json.dump(m_bm25,   open(OUTPUT_DIR / "metrics_bm25.json",   "w"), indent=2)
    json.dump(m_lsa,    open(OUTPUT_DIR / "metrics_lsa.json",    "w"), indent=2)
    json.dump(m_esa,    open(OUTPUT_DIR / "metrics_esa.json",    "w"), indent=2)
    json.dump(m_hybrid, open(OUTPUT_DIR / "metrics_hybrid.json", "w"), indent=2)

    return m_tfidf, m_bm25, m_lsa, m_esa, m_hybrid


if __name__ == "__main__":
    main()
