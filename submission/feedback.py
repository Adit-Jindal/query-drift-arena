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
    5. Tracks B / C    -- relevance-model feedback (RM1 / RM2 / RM3 live in rm_utils.py)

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
    choose_smoothing_frac,
    dirichlet_smoothed_log_prob,
    jelinek_mercer_smoothed_log_prob,
)
from submission.rm_utils import RMConfig, build_model_ex, clean_seed

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
# --- Track A: query likelihood ---------------------------------------------
# Dirichlet mu is derived from the corpus in prepare():  mu = MU_SCALE * avg doc length.
# choose_smoothing(query) (lm_utils) routes each query to "jm" or "dirichlet".
MU_SCALE = 4.0       # TODO: set from analysis/tune_ql.py --stage dirichlet
JM_LAMBDA = 0.5      # TODO: set from analysis/tune_ql.py --stage jm

# --- Tracks B / C: relevance-model feedback --------------------------------
# Placeholder values -- NOT tuned yet (next step: a sweep over noise levels).
RM_MU_SCALE = 4.0    # Dirichlet mu of the document models used to ESTIMATE the
                     # relevance model, as a multiple of average doc length
RM_CONFIG = RMConfig(
    variant="rm3",       # "rm1" | "rm2" | "rm3"
    rm3_base="rm2",      # estimator RM3 interpolates
    lam=0.5,             # weight on the original query (1 = no feedback)
    n_terms=30,          # expansion terms kept
    gamma=0.2,           # RM1 document-weight sharpness
    max_docs=None,       # optional cap on seed docs used
    window=None,         # rerank only the base scorer's top-`window` docs (None = whole pool)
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


def _query_weights(query: str) -> List[Tuple[str, float]]:
    """Track A's query model: one unit of weight per query-token occurrence."""
    return [(t, 1.0) for t in _TOKENIZER.tokenize(query)]


def _rank(weights: List[Tuple[str, float]], doc_ids: List[str], k: int, jm_frac: str) -> List[Tuple[str, float]]:
    """THE scorer shared by every track: sum_t weight_t * log P(t | D) under the
    smoothing `method`. Track A feeds it the raw query weights; Tracks B/C feed it
    feedback-expanded weights. Same smoothing, same code path, same float order."""
    scored = []
    for d in doc_ids:
        counts = _STATS.doc_term_counts(d)
        dl = _STATS.doc_lengths[d]
        score = jm_frac * sum(w * _log_prob("jm", counts.get(t, 0), dl, _STATS.collection_prob(t)) for t, w in weights)
        score = score + (1-jm_frac) * sum(w * _log_prob("dirichlet", counts.get(t, 0), dl, _STATS.collection_prob(t)) for t, w in weights)
        scored.append((d, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]


def _ql_rerank(query: str, doc_ids: List[str], k: int) -> List[Tuple[str, float]]:
    """Unigram query-likelihood rerank of `doc_ids` (already a clean pool)."""
    weights = _query_weights(query)
    if not weights:
        return []
    return _rank(weights, doc_ids, k, choose_smoothing_frac(query))  # method: a function of the query text only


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
def _make_rank_fn(pool: List[str], jm_frac: float):
    """model -> top-10 pool doc ids by the shared scorer, with per-call caching of
    log P(t | D) (used for the leave-one-out stability signal)."""
    lp = {}
 
    def rank(model, k: int = 10) -> List[str]:
        scored = []
        for d in pool:
            counts, dl, s = _STATS.doc_term_counts(d), _STATS.doc_lengths[d], 0.0
            for t, p in model.items():
                v = lp.get((d, t))
                if v is None:
                    v = lp[(d, t)] = jm_frac * _log_prob("jm", counts.get(t, 0), dl, _STATS.collection_prob(t)) + (1-jm_frac) * _log_prob("dirichlet", counts.get(t, 0), dl, _STATS.collection_prob(t))
                s += p * v
            scored.append((s, d))
        scored.sort(key=lambda x: -x[0])
        return [d for _, d in scored[:k]]
 
    return rank
 
 
def _rm_rerank(
    query: str,
    seed_ids: List[str],
    candidate_ids: List[str],
    k: int,
    cfg: RMConfig,
    rm_mu: Optional[float] = None,
) -> List[Tuple[str, float]]:
    """The whole feedback pipeline for one call. `cfg` and `rm_mu` are parameters
    so a tuning script can sweep them without touching module globals.
 
    1. estimate the expanded query model from the SEED only (rm_utils.build_model_ex)
    2. score the CANDIDATE POOL with the SAME scorer as Track A, using the expanded
       weights  m * P_model(w)  (m = number of in-vocabulary query tokens, so the
       total query mass matches the base retriever's).
    Whenever feedback does not apply (lam = 1, empty / unusable seed, no surviving
    terms) the result is exactly score_candidates()'s list and scores."""
    pool = _pool(candidate_ids)
    if not pool:
        return []
    # Terms the corpus has never seen carry no information for estimation.
    terms = [t for t in _TOKENIZER.tokenize(query) if _STATS.collection_prob(t) > 0]
    seed = clean_seed(seed_ids, _STATS)
    if terms and seed:
        rank_fn = _make_rank_fn(pool, choose_smoothing_frac(query)) if (cfg.adaptive and cfg.w_loo > 0) else None
        model, applied = build_model_ex(terms, seed, _STATS, _RM_MU if rm_mu is None else rm_mu, cfg,
                                        pool_ids=pool, rank_fn=rank_fn)
        if applied:
            m = len(terms)
            cand = pool
            if cfg.window and k <= cfg.window < len(pool):  # feedback reorders only the base scorer's top-`window`
                cand = [d for d, _ in _ql_rerank(query, pool, cfg.window)]
            return _rank([(w, m * p) for w, p in model.items()], cand, k, choose_smoothing_frac(query))
    return _ql_rerank(query, pool, k)
 
 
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
 