"""
submission/feedback.py -- THE REQUIRED COMPETITION ENTRYPOINT.

The grading harness only ever imports and calls the three functions below.
Their names and signatures are fixed by the assignment (Section 5,
"Submission Interface & Conformance Checking") -- do not rename them,
change their signatures, or move them out of this file.

    prepare(corpus_path: str) -> None
        Called once, before anything else. Load the corpus and build
        whatever collection-wide statistics your unigram LM and
        relevance model need (see submission/lm_utils.py::CollectionStats
        for why this is a cheap, one-time pass and does not require
        building an index). No build/load process split this time --
        grading is in-process, so it is fine to keep everything in
        module-level state here and read it in the two functions below.

    score_candidates(query: str, candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]
        Rerank the PROVIDED candidate pool -- typically the top-100 from
        an undisclosed reference retriever (assignment Section 6) -- using
        your own unigram query-likelihood LM (Section 3.1). You are never
        asked to rank the whole corpus; candidate_doc_ids is the entire
        universe of documents you need to consider for this call. Return
        up to k (doc_id, score) pairs, sorted by score descending, drawn
        ONLY from candidate_doc_ids. This is graded directly as Track A.

    relevance_model_feedback(query: str, pseudo_relevant_doc_ids: List[str], candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]
        RM1/RM2/RM3-based reranking (Section 3.2). Two DIFFERENT lists
        come in, doing two different jobs -- do not confuse them:
          - pseudo_relevant_doc_ids: the (possibly noise-perturbed) seed
            set used to ESTIMATE the relevance model. Supplied BY THE
            HARNESS -- sometimes exactly your own score_candidates()
            top-k', sometimes a version of that with a fraction swapped
            for off-topic documents (query drift stress-testing;
            assignment Section 7, Track C). You have no legitimate way to
            tell which, and must not try to detect it -- see
            docs/SUBMISSION_INTERFACE.md, "call-order independence".
          - candidate_doc_ids: the pool to RERANK using your estimated
            model -- typically the SAME candidate pool passed to
            score_candidates() for this query, unperturbed. Your
            returned doc_ids must come from this list, not from
            pseudo_relevant_doc_ids and not from outside either list.
        Return up to k (doc_id, score) pairs, sorted by score descending.

This file ships with a trivial, fully-working baseline: score_candidates()
does real Dirichlet-smoothed query-likelihood reranking of whatever
candidate pool it's given (so it is not literally a no-op), and
relevance_model_feedback() ignores pseudo_relevant_doc_ids entirely and
just reranks candidate_doc_ids the same way score_candidates() would. It
exercises the full interface correctly end-to-end from your first commit,
including the harness's noise-injection stress test (it will score
identically at every noise level, since it never looks at its seed input
-- which is itself a legitimate, if unambitious, point on the Track C
"retention" axis: you cannot drift if you never expand). Replace the
feedback logic; keep the same function shapes.
"""
import os
from typing import Dict, List, Optional, Tuple

from submission.corpus_utils import load_corpus
from submission.lm_utils import CollectionStats, dirichlet_smoothed_log_prob, jelinek_mercer_smoothed_log_prob, Tokenizer, choose_smoothing

# TODO(you): tune this. mu is the Dirichlet smoothing parameter (Section
# 3.1) -- larger values smooth more aggressively toward the collection
# model. There is no single "correct" value; it is a real design choice.
SMOOTHING_METHOD = "dirichlet"   # "dirichlet" or "jm"
DIRICHLET_MU = 1500.0
JM_LAMBDA = 0.3
MU_SCALE = 4.0
_MU = None
_TOKENIZER: Optional[Tokenizer] = None


# ---------------------------------------------------------------------------
# Module-level state. prepare() populates this; both retrieval functions
# read it. No build/load process split this assignment (see module
# docstring) -- unlike Assignment 1, it is fine for this to just live in
# memory for the lifetime of the harness process.
# ---------------------------------------------------------------------------
_STATS: Optional[CollectionStats] = None

def _smoothed_log_prob(term_count, doc_length, p_collection):
    if SMOOTHING_METHOD == "jm":
        return jelinek_mercer_smoothed_log_prob(term_count, doc_length, p_collection, JM_LAMBDA)
    return dirichlet_smoothed_log_prob(term_count, doc_length, p_collection, DIRICHLET_MU)

def _ql_log_score(query_terms, doc_id, stats):
    """The one place 'how well does this doc match this query' gets computed."""
    doc_length = stats.doc_lengths.get(doc_id, 0)
    term_counts = stats.doc_term_counts(doc_id)
    return sum(
        _smoothed_log_prob(term_counts.get(t, 0), doc_length, stats.collection_prob(t))
        for t in query_terms
    )

def _ql_rerank(query, doc_ids, k, stats):
    query_terms = _TOKENIZER.tokenize(query)
    if not query_terms:
        return []
    scored = [(d, _ql_log_score(query_terms, d, stats)) for d in doc_ids]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]

def prepare(corpus_path: str) -> None:
    """Load the corpus and build collection-wide statistics. Called once,
    before any score_candidates()/relevance_model_feedback() calls."""
    global _STATS, _TOKENIZER, _MU
    _TOKENIZER = Tokenizer()
    corpus = load_corpus(corpus_path)
    _STATS = CollectionStats.from_corpus(corpus)
    _MU = MU_SCALE * _STATS.collection_length / len(_STATS.doc_ids)

def score_candidates(query: str, candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs from `candidate_doc_ids`,
    best first, under a Dirichlet-smoothed unigram query-likelihood model
    (Section 3.1)."""
    global SMOOTHING_METHOD
    SMOOTHING_METHOD = choose_smoothing(query)
    if _STATS is None:
        raise RuntimeError(
            "score_candidates() called before prepare(); the harness "
            "always calls prepare(corpus_path) before any retrieval "
            "calls. If you're testing manually, do the same."
        )
    return _ql_rerank(query, candidate_doc_ids, k, _STATS)

def relevance_model_feedback(
    query: str,
    pseudo_relevant_doc_ids: List[str],
    candidate_doc_ids: List[str],
    k: int = 10,
) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs from `candidate_doc_ids`,
    best first, using a relevance model estimated from
    `pseudo_relevant_doc_ids` (Section 3.2). See the module docstring --
    these are two different lists doing two different jobs.
    """
    if _STATS is None:
        raise RuntimeError(
            "relevance_model_feedback() called before prepare(); see "
            "score_candidates()'s error for the same reason."
        )

    # TODO(you): replace this with real RM1 -> RM3 feedback, e.g.:
    #
    #   relevance_model = estimate_relevance_model(query, pseudo_relevant_doc_ids, _STATS)
    #   interpolated = interpolate_with_query_model(relevance_model, query, lam=0.5)
    #   return rank_by_relevance_model(interpolated, candidate_doc_ids, _STATS, k)
    #
    # The trivial baseline below ignores pseudo_relevant_doc_ids entirely
    # and just reranks candidate_doc_ids with plain query-likelihood.
    return _ql_rerank(query, candidate_doc_ids, k, _STATS)



#--------------------#--------------------#--------------------#--------------------

"""
submission/feedback.py -- THE REQUIRED COMPETITION ENTRYPOINT.

The grading harness imports and calls exactly three functions here; their
names and signatures are fixed by the assignment:

    prepare(corpus_path)
    score_candidates(query, candidate_doc_ids, k)                              -> Track A
    relevance_model_feedback(query, pseudo_relevant_doc_ids, candidate_doc_ids, k)  -> Tracks B, C

Layout
    1. configuration   -- every tunable value, with where it was tuned
    2. module state    -- filled in by prepare()
    3. shared helpers  -- candidate-pool cleaning, smoothed log-probabilities
    4. Track A         -- unigram query-likelihood reranker
    5. Tracks B / C    -- relevance-model feedback (RM1 / RM2 / RM3 live in rm.py)

Both retrieval functions return only ids from `candidate_doc_ids`, each at most
once, best first. relevance_model_feedback() depends only on its arguments: it
never reads anything cached from score_candidates(), because the harness may
call it with a seed that has nothing to do with this module's own ranking.
"""
from typing import List, Optional, Tuple

from submission.corpus_utils import load_corpus
from submission.lm_utils import (
    CollectionStats,
    Tokenizer,
    choose_smoothing,
    dirichlet_smoothed_log_prob,
    jelinek_mercer_smoothed_log_prob,
)
from submission.rm_utils import RMConfig, build_model, clean_seed, rank_by_cross_entropy

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
# --- Track A: query likelihood ---------------------------------------------
# Dirichlet mu is derived from the corpus in prepare():  mu = MU_SCALE * avg doc length.
# choose_smoothing(query) (lm_utils) routes each query to "jm" or "dirichlet".
MU_SCALE = 4.0
JM_LAMBDA = 0.3

# --- Tracks B / C: relevance-model feedback --------------------------------
# Placeholder values -- NOT tuned yet (next step: a sweep over noise levels).
RM_MU_SCALE = 1.0    # Dirichlet mu of the document models used to ESTIMATE the
                     # relevance model, as a multiple of average doc length
RM_CONFIG = RMConfig(
    variant="rm3",       # "rm1" | "rm2" | "rm3"
    rm3_base="rm1",      # estimator RM3 interpolates
    lam=0.7,             # weight on the original query (1 = no feedback)
    n_terms=30,          # expansion terms kept
    gamma=1.0,           # RM1 document-weight sharpness
    max_docs=None,       # optional cap on seed docs used
    select="prob",       # truncation criterion
)

# ---------------------------------------------------------------------------
# 2. Module state (set by prepare(); fine to keep in memory: grading is in-process)
# ---------------------------------------------------------------------------
_STATS: Optional[CollectionStats] = None
_TOKENIZER: Optional[Tokenizer] = None
_MU: float = 0.0       # Dirichlet mu for ranking
_RM_MU: float = 0.0    # Dirichlet mu for relevance-model estimation


def prepare(corpus_path: str) -> None:
    """Load the corpus and build collection-wide statistics, once."""
    global _STATS, _TOKENIZER, _MU, _RM_MU
    _TOKENIZER = Tokenizer()
    _STATS = CollectionStats.from_corpus(load_corpus(corpus_path))
    avg_len = _STATS.collection_length / max(1, len(_STATS.doc_ids))
    _MU = MU_SCALE * avg_len
    _RM_MU = RM_MU_SCALE * avg_len


def _require_ready(caller: str) -> None:
    if _STATS is None:
        raise RuntimeError(f"{caller}() called before prepare()")


# ---------------------------------------------------------------------------
# 3. Shared helpers
# ---------------------------------------------------------------------------
def _pool(candidate_doc_ids: List[str]) -> List[str]:
    """Candidate pool with duplicates and ids unknown to the corpus removed
    (order preserved), so nothing downstream can return a duplicate id or crash."""
    return [d for d in dict.fromkeys(candidate_doc_ids) if d in _STATS.doc_lengths]


def _log_prob(method: str, term_count: int, doc_length: int, p_collection: float) -> float:
    """log P(term | D) under the smoothing method chosen for this query."""
    if method == "jm":
        return jelinek_mercer_smoothed_log_prob(term_count, doc_length, p_collection, JM_LAMBDA)
    return dirichlet_smoothed_log_prob(term_count, doc_length, p_collection, _MU)


def _ql_rerank(query: str, doc_ids: List[str], k: int) -> List[Tuple[str, float]]:
    """Unigram query-likelihood rerank of `doc_ids` (already a clean pool)."""
    terms = _TOKENIZER.tokenize(query)
    if not terms:
        return []
    method = choose_smoothing(query)  # a function of the query text only: no global state
    scored = []
    for d in doc_ids:
        counts = _STATS.doc_term_counts(d)
        dl = _STATS.doc_lengths[d]
        score = sum(
            _log_prob(method, counts.get(t, 0), dl, _STATS.collection_prob(t)) for t in terms
        )
        scored.append((d, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]


# ---------------------------------------------------------------------------
# 4. Track A
# ---------------------------------------------------------------------------
def score_candidates(query: str, candidate_doc_ids: List[str], k: int = 10) -> List[Tuple[str, float]]:
    """Rerank the provided candidate pool by unigram query likelihood and
    return up to k (doc_id, score) pairs, best first."""
    _require_ready("score_candidates")
    return _ql_rerank(query, _pool(candidate_doc_ids), k)


# ---------------------------------------------------------------------------
# 5. Tracks B / C
# ---------------------------------------------------------------------------
def _rm_rerank(
    query: str,
    seed_ids: List[str],
    candidate_ids: List[str],
    k: int,
    cfg: RMConfig,
    rm_mu: Optional[float] = None,
) -> List[Tuple[str, float]]:
    """The whole feedback pipeline for one call. `cfg` and `rm_mu` are
    parameters so a tuning script can sweep them without touching module
    globals; relevance_model_feedback() passes the configured values.

    1. estimate the relevance model from the SEED only (rm.build_model)
    2. rerank the CANDIDATE POOL by cross-entropy against that model."""
    pool = _pool(candidate_ids)
    # Terms the corpus has never seen carry no information for estimation.
    terms = [t for t in _TOKENIZER.tokenize(query) if _STATS.collection_prob(t) > 0]
    if not terms or not pool:
        return []

    seed = clean_seed(seed_ids, _STATS)
    if not seed:
        return _ql_rerank(query, pool, k)  # nothing to learn from: plain query likelihood

    model = build_model(terms, seed, _STATS, _RM_MU if rm_mu is None else rm_mu, cfg)

    method = choose_smoothing(query)  # same smoothing score_candidates() uses for this query

    def log_prob(doc_id: str, term: str) -> float:
        counts = _STATS.doc_term_counts(doc_id)
        return _log_prob(method, counts.get(term, 0), _STATS.doc_lengths[doc_id],
                         _STATS.collection_prob(term))

    return rank_by_cross_entropy(model, pool, k, log_prob)


def relevance_model_feedback(
    query: str,
    pseudo_relevant_doc_ids: List[str],
    candidate_doc_ids: List[str],
    k: int = 10,
) -> List[Tuple[str, float]]:
    """RM-based reranking of `candidate_doc_ids`, with the relevance model
    estimated from `pseudo_relevant_doc_ids` (possibly noise-perturbed; not
    necessarily related to this module's own ranking, nor a subset of the
    pool). Returns up to k (doc_id, score) pairs, best first."""
    _require_ready("relevance_model_feedback")
    return _rm_rerank(query, pseudo_relevant_doc_ids, candidate_doc_ids, k, RM_CONFIG)