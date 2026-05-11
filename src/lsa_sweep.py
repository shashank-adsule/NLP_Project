"""
lsa_sweep.py
============
Grid-search over LSA dimensionality k ∈ {50, 100, 200, 300}.

Preprocessing is done once (shared across all k values).
For each k:  build index → rank all queries → compute all metrics @ k=10.

Outputs
-------
  output/lsa_sweep_results.json   — raw numbers for every k
  output/lsa_sweep_map_plot.png   — MAP@10 vs k
  output/lsa_sweep_all_plot.png   — all 6 metrics vs k (one line per metric)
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

current_dir = Path(__file__).resolve().parent
CRANFIELD   = current_dir.parent / "cranfield"
OUTPUT_DIR  = current_dir.parent / "output"
sys.path.insert(0, str(current_dir))

os.makedirs(OUTPUT_DIR, exist_ok=True)

from sentenceSegmentation         import SentenceSegmentation
from tokenization                  import Tokenization
from inflectionReduction           import InflectionReduction
from stopwordRemoval               import StopwordRemoval
from improvedInformationRetrieval  import ImprovedInformationRetrieval
from informationRetrieval          import InformationRetrieval
from evaluation                    import Evaluation


def preprocess_corpus(texts, seg, tok, red, sw):
    segmented = [seg.punkt(t)        for t in texts]
    tokenized = [tok.pennTreeBank(s) for s in segmented]
    reduced   = [red.reduce(t)       for t in tokenized]
    cleaned   = [sw.fromList(r)      for r in reduced]
    return cleaned


def compute_metrics_at_10(doc_IDs_ordered, query_ids, qrels):
    ev = Evaluation()
    k  = 10
    return {
        "precision": ev.meanPrecision(doc_IDs_ordered, query_ids, qrels, k),
        "recall":    ev.meanRecall(doc_IDs_ordered, query_ids, qrels, k),
        "fscore":    ev.meanFscore(doc_IDs_ordered, query_ids, qrels, k),
        "map":       ev.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, k),
        "ndcg":      ev.meanNDCG(doc_IDs_ordered, query_ids, qrels, k),
        "mrr":       ev.meanReciprocalRank(doc_IDs_ordered, query_ids, qrels, k),
    }


def main():
    # ── Load data ────────────────────────────────────────────────────────────
    queries_json = json.load(open(CRANFIELD / "cran_queries.json"))
    query_ids    = [item["query number"] for item in queries_json]
    queries      = [item["query"]        for item in queries_json]

    docs_json = json.load(open(CRANFIELD / "cran_docs.json"))
    doc_ids   = [item["id"]   for item in docs_json]
    docs      = [item["body"] for item in docs_json]

    qrels = json.load(open(CRANFIELD / "cran_qrels.json"))

    # ── Preprocess once ──────────────────────────────────────────────────────
    seg = SentenceSegmentation()
    tok = Tokenization()
    red = InflectionReduction()
    sw  = StopwordRemoval()

    print("Preprocessing queries ...", flush=True)
    proc_queries = preprocess_corpus(queries, seg, tok, red, sw)
    print("Preprocessing documents ...", flush=True)
    proc_docs = preprocess_corpus(docs, seg, tok, red, sw)
    print("Done.\n")

    # ── TF-IDF baseline ──────────────────────────────────────────────────────
    print("=== Baseline: TF-IDF ===")
    ir_base = InformationRetrieval()
    t0 = time.time()
    ir_base.buildIndex(proc_docs, doc_ids)
    ranked_base = ir_base.rank(proc_queries)
    base_time = time.time() - t0
    base_metrics = compute_metrics_at_10(ranked_base, query_ids, qrels)
    print(f"  MAP@10={base_metrics['map']:.4f}  MRR@10={base_metrics['mrr']:.4f}  "
          f"nDCG@10={base_metrics['ndcg']:.4f}  time={base_time:.2f}s\n")

    # ── LSA sweep ────────────────────────────────────────────────────────────
    K_VALUES = [50, 100, 200, 300]
    sweep_results = {}

    for k in K_VALUES:
        print(f"=== LSA  k={k} ===")
        ir_lsa = ImprovedInformationRetrieval(n_components=k)
        t0 = time.time()
        ir_lsa.buildIndex(proc_docs, doc_ids)
        ranked_lsa = ir_lsa.rank(proc_queries)
        elapsed = time.time() - t0
        m = compute_metrics_at_10(ranked_lsa, query_ids, qrels)
        sweep_results[k] = {"metrics": m, "runtime_s": elapsed}
        print(f"  MAP@10={m['map']:.4f}  MRR@10={m['mrr']:.4f}  "
              f"nDCG@10={m['ndcg']:.4f}  Precision@10={m['precision']:.4f}  "
              f"Recall@10={m['recall']:.4f}  time={elapsed:.2f}s")

    # ── Find best k by MAP@10 ─────────────────────────────────────────────────
    best_k = max(K_VALUES, key=lambda k: sweep_results[k]["metrics"]["map"])
    print(f"\nBest k by MAP@10: {best_k}  "
          f"(MAP={sweep_results[best_k]['metrics']['map']:.4f})")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    output = {
        "baseline_tfidf": {"metrics": base_metrics, "runtime_s": base_time},
        "lsa_sweep": {str(k): sweep_results[k] for k in K_VALUES},
        "best_k": best_k,
    }
    json_path = OUTPUT_DIR / "lsa_sweep_results.json"
    json.dump(output, open(json_path, "w"), indent=2)
    print(f"\n[Saved] {json_path}")

    # ── Plot 1: MAP@10 vs k (with TF-IDF baseline) ────────────────────────────
    maps  = [sweep_results[k]["metrics"]["map"] for k in K_VALUES]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(K_VALUES, maps, marker='o', color='tomato', linewidth=2, label="LSA")
    ax.axhline(base_metrics["map"], color='steelblue', linestyle='--',
               linewidth=1.5, label=f"TF-IDF baseline ({base_metrics['map']:.4f})")
    for k, m in zip(K_VALUES, maps):
        ax.annotate(f"{m:.4f}", (k, m), textcoords="offset points",
                    xytext=(0, 8), ha='center', fontsize=9)
    ax.set_xlabel("Number of LSA dimensions (k)")
    ax.set_ylabel("MAP@10")
    ax.set_title("LSA Dimensionality Sweep — MAP@10 vs k")
    ax.set_xticks(K_VALUES)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    map_plot_path = OUTPUT_DIR / "lsa_sweep_map_plot.png"
    plt.savefig(map_plot_path, dpi=150)
    plt.close()
    print(f"[Saved] {map_plot_path}")

    # ── Plot 2: all 6 metrics vs k ────────────────────────────────────────────
    metric_keys  = ["precision", "recall", "fscore", "map", "ndcg", "mrr"]
    metric_names = ["Precision", "Recall", "F0.5-Score", "MAP", "nDCG", "MRR"]
    colors = ['#e41a1c','#377eb8','#4daf4a','#984ea3','#ff7f00','#a65628']

    fig, ax = plt.subplots(figsize=(9, 5))
    for key, name, color in zip(metric_keys, metric_names, colors):
        vals = [sweep_results[k]["metrics"][key] for k in K_VALUES]
        ax.plot(K_VALUES, vals, marker='o', label=name, color=color, linewidth=1.8)
    ax.set_xlabel("Number of LSA dimensions (k)")
    ax.set_ylabel("Score @ k=10")
    ax.set_title("LSA Dimensionality Sweep — All Metrics vs k")
    ax.set_xticks(K_VALUES)
    ax.legend(ncol=2, fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    all_plot_path = OUTPUT_DIR / "lsa_sweep_all_plot.png"
    plt.savefig(all_plot_path, dpi=150)
    plt.close()
    print(f"[Saved] {all_plot_path}")

    return best_k, sweep_results, base_metrics


if __name__ == "__main__":
    main()
