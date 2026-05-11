# Part 4 — Analysis [Theory]

## 1. Limitations of the Vector Space Model (VSM)

The VSM represents documents and queries as bags-of-words weighted by TF-IDF. While effective as a baseline, it makes several implicit assumptions that lead to systematic retrieval failures.

---

### Limitation 1: No Handling of Synonymy

**The problem:** VSM requires an exact surface-form match between query and document tokens. Two terms that mean the same thing are treated as completely unrelated.

**Cranfield example:**  
Query 28 asks about *"skin friction drag"*. Several relevant Cranfield documents use the term *"boundary layer friction"* — a synonymous concept. After stemming, `drag` and `friction` remain distinct stems (`drag`, `friction`), so a document about "boundary layer drag reduction" and a query for "skin friction" may share no tokens at all, yielding a cosine similarity of 0 despite strong semantic overlap.

The VSM assigns **zero similarity** to two perfectly related documents that use different but equivalent terminology.

---

### Limitation 2: Polysemy / Word Sense Ambiguity

**The problem:** A single token can map to multiple unrelated concepts. The VSM treats all occurrences of a word as identical regardless of context.

**Example from Part 1 (toy corpus):**  
The word `star` appears with the meaning:
- *Astronomical object* in d1 ("solar system provides heat and **light**")
- *Celebrity* in d2 ("Hollywood **star** walked the red carpet")

For the query `"movie star"`, d1 receives a non-zero cosine score purely because it contains the token `star`, even though d1 is entirely about the Sun and is irrelevant to the query's intent.

**Cranfield example:**  
The term `"flow"` in aeronautics can mean fluid flow, heat flow, or traffic flow. Documents about gas dynamics and documents about laminar heat transfer both use `"flow"`, so a query for aerodynamic "shockwave flow" may incorrectly retrieve thermodynamics papers.

---

### Limitation 3: No Word Order or Phrase Structure

**The problem:** VSM is purely bag-of-words. "High pressure, low temperature" and "Low pressure, high temperature" produce the same document vector.

**Cranfield example:**  
Query 132 asks about *"flutter at high speeds"*. Documents about *"speed at high flutter"* (a nonsensical phrase) would receive the same TF-IDF score as genuinely relevant documents, because word positions are ignored.

---

### Limitation 4: Term Independence Assumption

VSM assumes all terms are mutually independent. In reality, `"heat"` and `"temperature"` are highly correlated in aerodynamics papers. This co-occurrence structure is completely ignored, causing relevant documents to be ranked below irrelevant ones that happen to match more query tokens exactly.

---

### Limitation 5: Vocabulary Mismatch (OOV / Morphological)

Even with stemming, variant spellings or compound terms cause mismatches. In the Cranfield corpus, `"aerofoil"` (British) and `"airfoil"` (American) refer to the same object but produce different stems (`aerofoil`, `airfoil`), creating a vocabulary gap.

---

## 2. The Zero-Result Problem (OOV Issue)

### What happens when a query term is Out-of-Vocabulary (OOV)?

When a query word does not appear in any document in the corpus, it has no entry in the inverted index and contributes **zero** to the TF-IDF query vector. The IDF formula `log(N / df(term))` is **undefined** for df=0, so the term is silently dropped.

**Effect on retrieval:**

| Scenario | Outcome |
|----------|---------|
| All query terms are OOV | Query vector is all zeros → cosine similarity is 0 for all docs → arbitrary ranking (or fallback to original document order) |
| Some query terms are OOV | Those terms contribute nothing; ranking is driven entirely by in-vocabulary terms |
| OOV term carries the query's main intent | The retrieval result is completely disconnected from the user's information need |

### How it affects our system

In our implementation (`informationRetrieval.py`, `rank()` method), the OOV handling is explicit:

```python
if term in df:          # only terms that exist in the corpus
    q_vec[term] = tf_val * idf_val
# OOV terms (not in corpus) contribute 0 — IDF undefined
```

If the resulting query vector `q_vec` is all zeros (all terms OOV):
```python
if q_mag == 0:
    # Return docs in original order — no meaningful ranking possible
    doc_IDs_ordered.append(list(docIDs))
    continue
```

This is the correct fallback, but the result is essentially random from a relevance standpoint.

### Concrete OOV example

**Query:** *"hypersonic rarefied gas dynamics"*

The Cranfield dataset was collected in the late 1950s–60s. Terms like `"hypersonic"` were emerging; many papers use `"supersonic"` or `"high-speed"` instead. If `"rarefied"` does not appear in any document body (appearing only in abstracts or titles that were not indexed), it becomes OOV.

**Result:** The query vector has weight only for `"gas"` and `"dynamics"`, causing it to retrieve any document that mentions these common words — including fluid mechanics papers entirely unrelated to rarefied hypersonic flow. The user gets poor results not because relevant documents don't exist, but because the query's most specific terms are not in the vocabulary.

### Why VSM cannot solve this

The VSM has no mechanism to:
- Infer that `"hypersonic"` relates to `"supersonic"` (semantic relatedness)
- Use morphological variation (`"rarefied"` → `"rare"` after stemming may help partially)
- Expand the query using synonyms or related terms

**LSA partially addresses the OOV problem** by projecting both queries and documents into a latent semantic space. Terms that frequently co-occur with OOV-like terms will contribute to the document vectors, allowing partial matches even when exact token overlap is zero.

---

## Summary Table

| Limitation | Example from Cranfield | Impact |
|------------|------------------------|--------|
| Synonymy | `drag` vs `resistance` | Miss relevant docs |
| Polysemy | `flow` (aerodynamic vs thermal) | Return irrelevant docs |
| No word order | "high speed flutter" vs "flutter high speed" | Incorrect ranking |
| Term independence | `heat` and `temperature` treated as unrelated | Poor ranking of topically related docs |
| OOV | `"rarefied"` not in vocabulary | Zero contribution to query vector |
| Morphological variants | `aerofoil` vs `airfoil` | Miss equivalent terms |
