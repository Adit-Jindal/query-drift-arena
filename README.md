# Query Drift Arena

A query reranking system exploring **language-model-based retrieval, pseudo-relevance feedback, and robustness to query drift**.

The system reranks an existing candidate set using unigram query-likelihood models, then applies relevance feedback to refine the query representation. It implements the RM1, RM2, and RM3 relevance-model approaches, with additional mechanisms for controlling how much the system trusts potentially noisy feedback documents.

## Overview

Relevance feedback can improve retrieval by expanding a query with terms drawn from documents believed to be relevant. However, when those documents contain off-topic material, the expanded query can drift away from the user's original intent.

This project investigates that trade-off by separating two parts of the retrieval process:

- **Candidate ranking:** rerank a supplied pool of documents using a unigram query-likelihood model.
- **Relevance feedback:** estimate a relevance model from a separate set of pseudo-relevant documents, then use it to rerank the candidate pool.

The feedback documents and the documents being ranked are deliberately treated as separate inputs. This makes it possible to evaluate how different feedback sets — including noisy ones — affect the final ranking.

## Retrieval methods

### Query-likelihood ranking

The base reranker scores candidate documents using a unigram language model:

- Query likelihood with collection-based smoothing
- Jelinek–Mercer and Dirichlet smoothing
- Query-dependent interpolation between smoothing methods

### Relevance-model feedback

The feedback layer estimates a distribution over terms from pseudo-relevant documents and uses it to construct an expanded query model.

Implemented approaches include:

- **RM1:** estimate a relevance model by combining document language models, weighted by their likelihood under the original query.
- **RM2:** estimate a relevance model using a uniform prior over the feedback documents.
- **RM3:** interpolate the relevance model with the original query model to limit excessive query expansion.

### Query-drift control

The implementation also explores ways to make feedback more robust when the pseudo-relevant set is unreliable:

- Adaptive feedback weighting based on seed-set coherence
- Feedback-term selection and support-based filtering
- Background-model subtraction to suppress terms common in the candidate pool
- Optional diagnostics based on model divergence and leave-one-out ranking stability

These mechanisms provide ways to regulate feedback strength rather than assuming that every pseudo-relevant document is trustworthy.

## Implementation

The retrieval pipeline is implemented in Python, with the main components separated by responsibility:

| Component | Responsibility |
|---|---|
| `submission/feedback.py` | Main retrieval entry points and ranking pipeline |
| `submission/lm_utils.py` | Tokenization, collection statistics, and smoothed language models |
| `submission/rm_utils.py` | Relevance-model estimation, feedback weighting, and query expansion |
| `harness/` | Evaluation pipeline, ranking metrics, and noise-injection utilities |
| `tests/` | Interface and correctness tests |
| `docs/` | Method references and implementation notes |

The corpus is processed once to build collection-level statistics. Document term counts are computed lazily and cached as documents are encountered.

At query time, ranking is restricted to the supplied candidate pool rather than scanning the full corpus.

## Running locally

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the test suite:

```bash
pytest tests/ -v
```

Run the end-to-end evaluation on the included toy dataset:

```bash
python -m harness.run_harness \
  --corpus data/toy/corpus.jsonl \
  --queries data/toy/queries_dev.tsv \
  --qrels data/toy/qrels_dev.txt \
  --candidates data/toy/candidates_dev.jsonl \
  --run-out runs/dev_run.trec \
  --report-out runs/dev_report.json
```

Alternatively:

```bash
bash scripts/smoke_test.sh
```

The included toy collection is intended for local testing and debugging. The repository also includes a script for downloading the larger evaluation corpus; its candidate-set data is distributed separately.

## Evaluation

The evaluation harness measures both ranking quality and robustness to noisy feedback. It includes standard information-retrieval metrics such as nDCG@10, MAP@10, MRR, and precision at different cutoffs.

The noise-injection utilities make it possible to study how feedback quality changes as pseudo-relevant sets become contaminated with off-topic documents.

The central question is not simply whether relevance feedback improves a clean ranking, but **how much of that improvement survives when the feedback signal is imperfect**.

## References

- Victor Lavrenko and W. Bruce Croft, *Relevance Based Language Models*, SIGIR 2001.
- Chengxiang Zhai and John Lafferty, *A Study of Smoothing Methods for Language Models Applied to Ad Hoc Information Retrieval*, SIGIR 2001.
- Mandar Mitra, Amit Singhal, and Chris Buckley, *Improving Automatic Query Expansion*, SIGIR 1998.
