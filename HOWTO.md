# How to Run — NLP Assignment IR Project

## Quick Summary

| What | Command |
|------|---------|
| Setup venv + install packages | `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt && python -m spacy download en_core_web_sm` |
| Run TF-IDF baseline | `cd src && python main.py -model tfidf` |
| Run BM25 | `cd src && python main.py -model bm25` |
| Run LSA improved model (k=300) | `cd src && python main.py -model lsa` |
| Run ESA (Wikipedia expansion) | `cd src && python main.py -model esa` |
| **Run Hybrid BM25+LSA (final model)** | `cd src && python main.py -model hybrid` |
| Run dimensionality sweep (LSA) | `cd src && python lsa_sweep.py` |
| Run hybrid hyperparameter sweep | `cd src && python hybrid_sweep.py` |
| Run five-way hypothesis testing | `cd src && python hypothesis_testing.py` |
| Interactive custom query | `cd src && python main.py -model hybrid -custom` |

---

## 1. One-Time Setup

### Step 1 — Create and activate the virtual environment

```bash
cd /path/to/NLP_Project
python3 -m venv venv
source venv/bin/activate      # Linux/Mac
# or on Windows: venv\Scripts\activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

This installs: `nltk`, `spacy`, `numpy`, `matplotlib`, `scipy`, `scikit-learn`.

### Step 3 — Download model data (one-time)

```bash
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

---

## 2. Running the Baseline IR System (TF-IDF)

```bash
cd src
python main.py -model tfidf
```

Saves `output/metrics_tfidf.json` and `output/eval_plot_tfidf.png`.

**Results at k=10:** MAP=0.3026, nDCG=0.4636, MRR=0.7368

---

## 3. Running BM25

```bash
cd src
python main.py -model bm25
```

Uses standard Okapi BM25 ($k_1=1.5$, $b=0.75$). Saves `output/metrics_bm25.json` and `output/eval_plot_bm25.png`.

**Results at k=10:** MAP=0.3338 (+10.3%), nDCG=0.4930, MRR=0.7982

---

## 4. Running LSA

```bash
cd src
python main.py -model lsa
```

Applies TruncatedSVD with k=300 latent dimensions to the TF-IDF matrix. Saves `output/metrics_lsa.json` and `output/eval_plot_lsa.png`.

**Results at k=10:** MAP=0.3275 (+8.2%), nDCG=0.4891, MRR=0.7450

---

## 5. Running ESA (Wikipedia Query Expansion)

```bash
cd src
python main.py -model esa
```

Requires `data/wiki_concepts.json`. If missing, run:

```bash
cd src && python fetch_wiki_concepts.py
```

Saves `output/metrics_esa.json` and `output/eval_plot_esa.png`.

**Results at k=10:** MAP=0.3026 (+0.0%), not statistically significant.

---

## 6. Running the Hybrid BM25+LSA (Final/Best Model)

```bash
cd src
python main.py -model hybrid
```

Combines BM25 and LSA via min-max normalised linear fusion. Default parameters are the tuned values: $\alpha=0.40$, $k_1=1.2$, $b=0.50$, $n=150$.

Saves `output/metrics_hybrid.json` and `output/eval_plot_hybrid.png`.

**Results at k=10:** MAP=0.3593 (+18.7%), nDCG=0.5230 (+12.8%), MRR=0.8152 (+10.6%)

This is the **best model** — it outperforms every individual model on all six metrics.

---

## 7. Running the LSA Dimensionality Sweep

```bash
cd src
python lsa_sweep.py
```

Sweeps k ∈ {50, 100, 200, 300}. Saves:
- `output/lsa_sweep_results.json`
- `output/lsa_sweep_map_plot.png`
- `output/lsa_sweep_all_plot.png`

| k | MAP@10 | nDCG@10 |
|---|--------|---------|
| TF-IDF baseline | 0.3026 | 0.4636 |
| 50 | 0.2620 | 0.4051 |
| 100 | 0.3095 | 0.4624 |
| 200 | 0.3259 | 0.4862 |
| **300** | **0.3275** | **0.4891** |

---

## 8. Running the Hybrid Hyperparameter Sweep

```bash
cd src
python hybrid_sweep.py
```

Runs a staged sweep over:
1. Alpha (BM25 vs LSA weight): 0.00 to 1.00 in steps of 0.05
2. BM25 k1 × b grid: k1 ∈ {1.2, 1.5, 2.0} × b ∈ {0.25, 0.50, 0.75, 1.00}
3. LSA n_components: {50, 100, 150, 200, 250, 300, 350, 400}
4. Reciprocal Rank Fusion (RRF) comparison

Saves `output/hybrid_sweep_results.json`. Takes approximately 5–7 minutes.

**Best config found:** alpha=0.40, k1=1.2, b=0.50, n=150 → nDCG@10=0.5230

---

## 9. Running Five-Way Hypothesis Testing

```bash
cd src
python hypothesis_testing.py
```

Compares TF-IDF, BM25, LSA, ESA, and Hybrid using one-tailed Wilcoxon signed-rank tests on per-query AP@10. Saves:
- `output/hypothesis_test_results.txt` — full report with W-statistics and p-values
- `output/comparison_plot.png` — 6-panel metric comparison (all 5 models)
- `output/per_query_ap_plot.png` — per-query AP@10 scatter plot

| Comparison | MAP gain | p-value | Decision |
|---|---|---|---|
| BM25 vs TF-IDF | +10.3% | <0.001 | Reject H₀ |
| LSA vs TF-IDF | +8.2% | <0.001 | Reject H₀ |
| ESA vs TF-IDF | +0.0% | 0.330 | Fail to reject H₀ |
| **Hybrid vs TF-IDF** | **+18.7%** | **<0.001** | **Reject H₀** |

---

## 10. Interactive Custom Query Mode

```bash
cd src
python main.py -model hybrid -custom
```

After startup, type any query and press Enter. The system returns the Top 5 document IDs most relevant to your query.

---

## 11. Running Module-Level Unit Tests

```bash
cd src

python informationRetrieval.py        # TF-IDF retrieval
python improvedInformationRetrieval.py # LSA retrieval
python bm25InformationRetrieval.py    # BM25 retrieval
python evaluation.py                  # All six evaluation metrics
python sentenceSegmentation.py        # Sentence segmentation
python tokenization.py                # Tokenization
python inflectionReduction.py         # Stemming
python Stopwordremoval.py             # Stopword removal
```

---

## 12. Output Files Reference

| File | Generated by | Contents |
|------|-------------|----------|
| `output/segmented_*.txt` | `main.py` | Sentence-segmented docs/queries (JSON) |
| `output/tokenized_*.txt` | `main.py` | Tokenised docs/queries (JSON) |
| `output/reduced_*.txt` | `main.py` | Stemmed docs/queries (JSON) |
| `output/stopword_removed_*.txt` | `main.py` | Final preprocessed docs/queries (JSON) |
| `output/eval_plot_tfidf.png` | `main.py -model tfidf` | 6 metrics vs k — TF-IDF |
| `output/eval_plot_bm25.png` | `main.py -model bm25` | 6 metrics vs k — BM25 |
| `output/eval_plot_lsa.png` | `main.py -model lsa` | 6 metrics vs k — LSA |
| `output/eval_plot_esa.png` | `main.py -model esa` | 6 metrics vs k — ESA |
| `output/eval_plot_hybrid.png` | `main.py -model hybrid` | 6 metrics vs k — Hybrid |
| `output/metrics_tfidf.json` | `main.py -model tfidf` | Metric values per k |
| `output/metrics_bm25.json` | `main.py -model bm25` | Metric values per k |
| `output/metrics_lsa.json` | `main.py -model lsa` | Metric values per k |
| `output/metrics_esa.json` | `main.py -model esa` | Metric values per k |
| `output/metrics_hybrid.json` | `main.py -model hybrid` | Metric values per k |
| `output/lsa_sweep_results.json` | `lsa_sweep.py` | LSA dimensionality sweep raw metrics |
| `output/lsa_sweep_map_plot.png` | `lsa_sweep.py` | MAP@10 vs k with TF-IDF baseline |
| `output/lsa_sweep_all_plot.png` | `lsa_sweep.py` | All 6 metrics vs k (sweep) |
| `output/hybrid_sweep_results.json` | `hybrid_sweep.py` | Alpha, BM25, LSA, RRF sweep results |
| `output/comparison_plot.png` | `hypothesis_testing.py` | 6-panel five-model comparison |
| `output/per_query_ap_plot.png` | `hypothesis_testing.py` | Per-query AP@10 scatter |
| `output/hypothesis_test_results.txt` | `hypothesis_testing.py` | Full Wilcoxon test report |

---

## 13. Project Structure

```
NLP_Project/
├── cranfield/                        # Dataset (do not modify)
│   ├── cran_docs.json
│   ├── cran_queries.json
│   └── cran_qrels.json
├── data/
│   └── wiki_concepts.json            # Pre-fetched Wikipedia concepts (ESA)
├── src/                              # All Python source files
│   ├── main.py                       # Entry point: -model tfidf|bm25|lsa|esa|hybrid
│   ├── informationRetrieval.py       # TF-IDF VSM baseline
│   ├── bm25InformationRetrieval.py   # BM25 (k1=1.5, b=0.75)
│   ├── improvedInformationRetrieval.py  # LSA (default k=300)
│   ├── esaInformationRetrieval.py    # ESA Wikipedia query expansion
│   ├── hybridInformationRetrieval.py # Hybrid BM25+LSA (final model)
│   ├── lsa_sweep.py                  # LSA dimensionality sweep k∈{50,100,200,300}
│   ├── hybrid_sweep.py               # Hybrid hyperparameter sweep (alpha, k1, b, n)
│   ├── hypothesis_testing.py         # Five-way comparison + Wilcoxon tests
│   ├── evaluation.py                 # All six evaluation metrics
│   ├── sentenceSegmentation.py       # naive / punkt / spacy segmenter
│   ├── tokenization.py               # naive / PTB / spacy tokenizer
│   ├── inflectionReduction.py        # Porter stemmer / WordNet lemmatizer
│   ├── stopwordRemoval.py            # NLTK stopword removal
│   ├── fetch_wiki_concepts.py        # One-time Wikipedia concept fetcher
│   └── util.py                       # Helper utilities
├── output/                           # Generated plots, metrics, preprocessed data
├── theory_part/
│   └── part_4.md                     # Part 4: VSM limitations + OOV analysis
├── Optionally_use_this_template/     # LaTeX report (Springer LNCS format)
│   ├── Main.tex
│   ├── References.bib
│   └── Sections/
│       ├── Abstract.tex
│       ├── Introduction.tex
│       ├── ProblemStatement.tex
│       ├── Background.tex
│       ├── Approach.tex
│       ├── Experimentation.tex
│       ├── Discussion.tex
│       └── ConclusionAndFutureWork.tex
├── Official_Template/                # Springer LNCS style files (do not modify)
├── requirements.txt                  # Python dependencies
└── HOWTO.md                          # This file
```

---

## 14. Compiling the LaTeX Report

Upload `Optionally_use_this_template/` to [Overleaf](https://overleaf.com):
1. Zip the `Optionally_use_this_template/` folder.
2. On Overleaf: **New Project → Upload Project → select the zip**.
3. Also upload the required figures from `output/`:
   - `eval_plot_tfidf.png`, `eval_plot_bm25.png`, `eval_plot_lsa.png`, `eval_plot_esa.png`, `eval_plot_hybrid.png`
   - `lsa_sweep_map_plot.png`, `comparison_plot.png`, `per_query_ap_plot.png`
4. Place figure files in a `figures/` folder inside Overleaf.
5. Set the compiler to **pdfLaTeX** and click **Compile**.

---

## 15. Common Issues

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'nltk'` | Run `source venv/bin/activate` first |
| `OSError: [E050] Can't find model 'en_core_web_sm'` | Run `python -m spacy download en_core_web_sm` |
| `LookupError: Resource punkt not found` | Run `python -c "import nltk; nltk.download('punkt_tab')"` |
| `FileNotFoundError: cranfield/cran_docs.json` | Run from `src/` directory: `cd src && python main.py` |
| `FileNotFoundError: data/wiki_concepts.json` | Run `cd src && python fetch_wiki_concepts.py` |
| Plot not showing on WSL | Already handled — matplotlib uses `Agg` backend, plots saved to file |
