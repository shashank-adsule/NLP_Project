from sentenceSegmentation import SentenceSegmentation
from tokenization import Tokenization
from inflectionReduction import InflectionReduction
from stopwordRemoval import StopwordRemoval
from informationRetrieval import InformationRetrieval
from improvedInformationRetrieval import ImprovedInformationRetrieval
from esaInformationRetrieval import ESAInformationRetrieval
from hybridInformationRetrieval import HybridInformationRetrieval
from evaluation import Evaluation

from sys import version_info
import argparse
import json
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

if version_info.major == 3:
    pass
elif version_info.major == 2:
    try:
        input = raw_input
    except NameError:
        pass
else:
    print("Unknown python version - input function not safe")


class SearchEngine:

    def __init__(self, args):
        self.args = args

        if not os.path.exists(self.args.out_folder):
            os.makedirs(self.args.out_folder)

        self.tokenizer = Tokenization()
        self.sentenceSegmenter = SentenceSegmentation()
        self.inflectionReducer = InflectionReduction()
        self.stopwordRemover = StopwordRemoval()

        if args.model == "lsa":
            self.informationRetriever = ImprovedInformationRetrieval(n_components=300)
            print(f"[Model] LSA (n_components=300)")
        elif args.model == "esa":
            self.informationRetriever = ESAInformationRetrieval(
                n_expansion_concepts=3, n_expansion_terms=8, expansion_weight=0.1
            )
            print(f"[Model] ESA (Wikipedia query expansion, nc=3, nt=8, ew=0.1)")
        elif args.model == "hybrid":
            self.informationRetriever = HybridInformationRetrieval(
                k1=1.2, b=0.5, n_components=150, alpha=0.4
            )
            print(f"[Model] Hybrid BM25+LSA (alpha=0.4, k1=1.2, b=0.5, n=150)")
        else:
            self.informationRetriever = InformationRetrieval()
            print(f"[Model] TF-IDF (Vector Space Model)")

        self.evaluator = Evaluation()

    def segmentSentences(self, text):
        if self.args.segmenter == "naive":
            return self.sentenceSegmenter.naive(text)
        elif self.args.segmenter == "punkt":
            return self.sentenceSegmenter.punkt(text)

    def tokenize(self, text):
        if self.args.tokenizer == "naive":
            return self.tokenizer.naive(text)
        elif self.args.tokenizer == "ptb":
            return self.tokenizer.pennTreeBank(text)

    def reduceInflection(self, text):
        return self.inflectionReducer.reduce(text)

    def removeStopwords(self, text):
        return self.stopwordRemover.fromList(text)

    def preprocessQueries(self, queries):
        segmentedQueries = []
        for query in queries:
            segmentedQuery = self.segmentSentences(query)
            segmentedQueries.append(segmentedQuery)

        json.dump(segmentedQueries, open(os.path.join(self.args.out_folder, "segmented_queries.txt"), 'w'))

        tokenizedQueries = []
        for query in segmentedQueries:
            tokenizedQuery = self.tokenize(query)
            tokenizedQueries.append(tokenizedQuery)

        json.dump(tokenizedQueries, open(os.path.join(self.args.out_folder, "tokenized_queries.txt"), 'w'))

        reducedQueries = []
        for query in tokenizedQueries:
            reducedQuery = self.reduceInflection(query)
            reducedQueries.append(reducedQuery)

        json.dump(reducedQueries, open(os.path.join(self.args.out_folder, "reduced_queries.txt"), 'w'))

        stopwordRemovedQueries = []
        for query in reducedQueries:
            stopwordRemovedQuery = self.removeStopwords(query)
            stopwordRemovedQueries.append(stopwordRemovedQuery)

        json.dump(stopwordRemovedQueries, open(os.path.join(self.args.out_folder, "stopword_removed_queries.txt"), 'w'))

        return stopwordRemovedQueries

    def preprocessDocs(self, docs):
        segmentedDocs = []
        for doc in docs:
            segmentedDoc = self.segmentSentences(doc)
            segmentedDocs.append(segmentedDoc)

        json.dump(segmentedDocs, open(os.path.join(self.args.out_folder, "segmented_docs.txt"), 'w'))

        tokenizedDocs = []
        for doc in segmentedDocs:
            tokenizedDoc = self.tokenize(doc)
            tokenizedDocs.append(tokenizedDoc)

        json.dump(tokenizedDocs, open(os.path.join(self.args.out_folder, "tokenized_docs.txt"), 'w'))

        reducedDocs = []
        for doc in tokenizedDocs:
            reducedDoc = self.reduceInflection(doc)
            reducedDocs.append(reducedDoc)

        json.dump(reducedDocs, open(os.path.join(self.args.out_folder, "reduced_docs.txt"), 'w'))

        stopwordRemovedDocs = []
        for doc in reducedDocs:
            stopwordRemovedDoc = self.removeStopwords(doc)
            stopwordRemovedDocs.append(stopwordRemovedDoc)

        json.dump(stopwordRemovedDocs, open(os.path.join(self.args.out_folder, "stopword_removed_docs.txt"), 'w'))

        return stopwordRemovedDocs

    def evaluateDataset(self):
        total_start = time.time()

        queries_json = json.load(open(os.path.join(args.dataset, "cran_queries.json"), 'r'))[:]
        query_ids = [item["query number"] for item in queries_json]
        queries = [item["query"] for item in queries_json]

        t0 = time.time()
        processedQueries = self.preprocessQueries(queries)
        print(f"[Time] Query preprocessing:  {time.time() - t0:.2f}s")

        docs_json = json.load(open(os.path.join(args.dataset, "cran_docs.json"), 'r'))[:]
        doc_ids = [item["id"] for item in docs_json]
        docs = [item["body"] for item in docs_json]

        t0 = time.time()
        processedDocs = self.preprocessDocs(docs)
        print(f"[Time] Document preprocessing: {time.time() - t0:.2f}s")

        t0 = time.time()
        self.informationRetriever.buildIndex(processedDocs, doc_ids)
        print(f"[Time] Index build:            {time.time() - t0:.2f}s")

        t0 = time.time()
        doc_IDs_ordered = self.informationRetriever.rank(processedQueries)
        print(f"[Time] Ranking all queries:    {time.time() - t0:.2f}s")

        qrels = json.load(open(os.path.join(args.dataset, "cran_qrels.json"), 'r'))[:]

        precisions, recalls, fscores, MAPs, nDCGs, MRRs = [], [], [], [], [], []

        for k in range(1, 11):
            precision = self.evaluator.meanPrecision(doc_IDs_ordered, query_ids, qrels, k)
            recall    = self.evaluator.meanRecall(doc_IDs_ordered, query_ids, qrels, k)
            fscore    = self.evaluator.meanFscore(doc_IDs_ordered, query_ids, qrels, k)

            precisions.append(precision)
            recalls.append(recall)
            fscores.append(fscore)

            print(f"Precision, Recall, F-score @ {k}: {precision:.4f}, {recall:.4f}, {fscore:.4f}")

            MAP  = self.evaluator.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels, k)
            nDCG = self.evaluator.meanNDCG(doc_IDs_ordered, query_ids, qrels, k)
            MRR  = self.evaluator.meanReciprocalRank(doc_IDs_ordered, query_ids, qrels, k)

            MAPs.append(MAP)
            nDCGs.append(nDCG)
            MRRs.append(MRR)

            print(f"MAP, nDCG, MRR @ {k}: {MAP:.4f}, {nDCG:.4f}, {MRR:.4f}")

        total_time = time.time() - total_start
        print(f"\n[Time] Total IR system runtime: {total_time:.2f}s")

        # Save metrics to JSON for later use in hypothesis_testing / report
        metrics = {
            "model": args.model,
            "precisions": precisions,
            "recalls":    recalls,
            "fscores":    fscores,
            "MAPs":       MAPs,
            "nDCGs":      nDCGs,
            "MRRs":       MRRs,
            "runtime_s":  total_time,
        }
        json.dump(metrics, open(os.path.join(args.out_folder, f"metrics_{args.model}.json"), 'w'), indent=2)

        plt.figure(figsize=(10, 6))
        plt.plot(range(1, 11), precisions, label="Precision", marker='o')
        plt.plot(range(1, 11), recalls,    label="Recall",    marker='s')
        plt.plot(range(1, 11), fscores,    label="F0.5-Score",marker='^')
        plt.plot(range(1, 11), MAPs,       label="MAP",       marker='D')
        plt.plot(range(1, 11), nDCGs,      label="nDCG",      marker='v')
        plt.plot(range(1, 11), MRRs,       label="MRR",       marker='x')

        plt.legend()
        plt.title(f"Evaluation Metrics vs k  [{args.model.upper()}]")
        plt.xlabel("k")
        plt.ylabel("Score")
        plt.xticks(range(1, 11))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_folder, f"eval_plot_{args.model}.png"), dpi=150)
        plt.close()
        print(f"[Plot] Saved to output/eval_plot_{args.model}.png")

    def handleCustomQuery(self):
        print("Enter query below")
        query = input()

        processedQuery = self.preprocessQueries([query])[0]

        docs_json = json.load(open(os.path.join(args.dataset, "cran_docs.json"), 'r'))[:]
        doc_ids = [item["id"] for item in docs_json]
        docs = [item["body"] for item in docs_json]

        processedDocs = self.preprocessDocs(docs)

        self.informationRetriever.buildIndex(processedDocs, doc_ids)
        doc_IDs_ordered = self.informationRetriever.rank([processedQuery])[0]

        print("\nTop five document IDs : ")
        for id_ in doc_IDs_ordered[:5]:
            print(id_)


from pathlib import Path

current_dir = Path(__file__).resolve().parent
CRANFIELD_PATH = current_dir.parent / "cranfield"
OUTPUT_PATH = current_dir.parent / "output"


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='main.py')

    parser.add_argument('-dataset',   default=CRANFIELD_PATH)
    parser.add_argument('-out_folder', default=OUTPUT_PATH)
    parser.add_argument('-segmenter', default="punkt")
    parser.add_argument('-tokenizer', default="ptb")
    parser.add_argument('-custom',    action="store_true")
    parser.add_argument('-model',     default="tfidf",
                        choices=["tfidf", "lsa", "esa", "hybrid"],
                        help="IR model: tfidf (baseline), lsa (experiment 1), or esa (experiment 2)")

    args = parser.parse_args()

    searchEngine = SearchEngine(args)

    if args.custom:
        searchEngine.handleCustomQuery()
    else:
        searchEngine.evaluateDataset()
