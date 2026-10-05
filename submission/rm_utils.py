"""
submission/rm.py -- relevance models for pseudo-relevance feedback:
RM1, RM2 and RM3, plus cross-entropy reranking. Pure Python, stdlib only.

Layout (top to bottom)
    0. RMConfig            -- every tunable knob, validated, in one place
    1. helpers             -- seed cleaning, Dirichlet document models
    2. P(D | Q)            -- how much each seed document is trusted
    3. RM1                 -- i.i.d. sampling
    4. RM2                 -- conditional sampling
    5. term truncation     -- keep the strongest expansion terms
    6. RM3                 -- interpolate a relevance model with the query model
    7. build_model()       -- single entry point: dispatches on cfg.variant
    8. rank_by_cross_entropy()

Everything is duck-typed on a `stats` object (submission.lm_utils.CollectionStats
satisfies it), so the maths is unit-tested on tiny hand-checkable examples
(tests/test_rm.py) without the real tokenizer or corpus. `stats` provides:

    stats.doc_lengths          dict  doc_id -> token count   (membership = "known doc")
    stats.doc_term_counts(d)   dict-like  term -> count in doc d
    stats.collection_prob(t)   float  P(t | C)

Notation (Lavrenko & Croft 2001)
    F = {D_1..D_n}   the pseudo-relevant (seed) documents, prior P(D) uniform
    Q = q_1..q_m     the query terms
    P(w | D)         Dirichlet-smoothed document model:
                         (c(w, D) + mu * P(w|C)) / (|D| + mu)

    RM1 (i.i.d. sampling)
        P(w | R) = sum_D P(w | D) * P(D | Q),   P(D | Q) proportional to P(Q | D)^gamma
        gamma = 1 is exactly RM1; gamma < 1 flattens the document weights,
        gamma > 1 sharpens them toward the best-matching seed documents.

    RM2 (conditional sampling)
        P(w, Q) = P(w) * prod_i  sum_D P(q_i | D) P(D | w)
        P(w) = sum_D P(w | D) P(D),   P(D | w) = P(w | D) P(D) / P(w)
        P(w | R) = P(w, Q) / sum_w' P(w', Q)

    RM3 (interpolation with the original query)
        P_RM3(w) = lam * P(w | Q) + (1 - lam) * P(w | R)
        P(w | R) comes from RM1 or RM2 (cfg.rm3_base) after truncation to its top
        cfg.n_terms terms; P(w | Q) is the maximum-likelihood query model.
        lam = 1 ignores the seed entirely; lam = 0 is the pure relevance model.

    Ranking
        score(D) = sum_w P_model(w) * log P(w | D)
        (= -cross-entropy = -KL(P_model || P(.|D)) up to a constant across
        documents). With lam = 1 this is query likelihood up to a constant
        factor, so it reproduces score_candidates()'s ordering.
"""
import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Dist = Dict[str, float]
_LOG_FLOOR = -50.0  # same floor convention as lm_utils' smoothed log-probabilities

VARIANTS = ("rm1", "rm2", "rm3")
_ESTIMATORS = ("rm1", "rm2")
_SELECTIONS = ("prob", "kl")


# ----------------------------------------------------------------------------
# 0. Config
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class RMConfig:
    variant: str = "rm3"             # "rm1" | "rm2" | "rm3"
    rm3_base: str = "rm1"            # RM3 only: which estimator is interpolated ("rm1" | "rm2")
    lam: float = 0.5                 # RM3 only: weight on the ORIGINAL query model in [0, 1]
    n_terms: Optional[int] = 30      # keep the top-n terms of P(w|R); None = keep all
    gamma: float = 1.0               # RM1 only: document-weight sharpness (1 = textbook RM1)
    max_docs: Optional[int] = None   # cap on seed docs that shape the model; None = all
    select: str = "prob"             # truncation criterion: "prob" or "kl"

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.variant!r}")
        if self.rm3_base not in _ESTIMATORS:
            raise ValueError(f"rm3_base must be one of {_ESTIMATORS}, got {self.rm3_base!r}")
        if not 0.0 <= self.lam <= 1.0:
            raise ValueError(f"lam must be in [0, 1], got {self.lam!r}")
        if self.n_terms is not None and self.n_terms < 1:
            raise ValueError("n_terms must be None or >= 1")
        if self.gamma < 0:
            raise ValueError("gamma must be >= 0")
        if self.max_docs is not None and self.max_docs < 1:
            raise ValueError("max_docs must be None or >= 1")
        if self.select not in _SELECTIONS:
            raise ValueError(f"select must be one of {_SELECTIONS}, got {self.select!r}")


# ----------------------------------------------------------------------------
# 1. Helpers
# ----------------------------------------------------------------------------
def clean_seed(seed_ids: Sequence[str], stats) -> List[str]:
    """Drop duplicates and ids the corpus doesn't know (the seed is not
    guaranteed to be a subset of the candidate pool, nor well-formed), keeping
    first-seen order."""
    seen, out = set(), []
    for d in seed_ids:
        if d in seen or d not in stats.doc_lengths:
            continue
        seen.add(d)
        out.append(d)
    return out


def _normalize(dist: Dist) -> Dist:
    z = sum(dist.values())
    if z <= 0:
        return {}
    return {w: v / z for w, v in dist.items()}


def _p(term: str, model: Tuple[dict, int], pc: float, mu: float) -> float:
    """P(term | D), Dirichlet-smoothed; `model` = (term counts, doc length)."""
    counts, dl = model
    denom = dl + mu
    if denom <= 0:
        return 0.0
    return (counts.get(term, 0) + mu * pc) / denom


def _doc_models(doc_ids, stats) -> Dict[str, Tuple[dict, int]]:
    return {d: (stats.doc_term_counts(d), stats.doc_lengths[d]) for d in doc_ids}


def _log_ql(query_terms, model, stats, mu) -> float:
    s = 0.0
    for t in query_terms:
        p = _p(t, model, stats.collection_prob(t), mu)
        s += math.log(p) if p > 0 else _LOG_FLOOR
    return s


def _select_docs(query_terms, seed_ids, stats, mu, max_docs) -> Dict[str, float]:
    """{doc_id: log P(Q | D)} for the seed documents, optionally keeping only
    the `max_docs` best-matching ones (ties keep seed order)."""
    models = _doc_models(seed_ids, stats)
    scores = {d: _log_ql(query_terms, models[d], stats, mu) for d in seed_ids}
    if max_docs is not None and max_docs < len(scores):
        keep = set(sorted(scores, key=lambda d: -scores[d])[:max_docs])
        scores = {d: scores[d] for d in seed_ids if d in keep}
    return scores


# ----------------------------------------------------------------------------
# 2. P(D | Q)
# ----------------------------------------------------------------------------
def doc_posteriors(query_terms, seed_ids, stats, mu, gamma=1.0, max_docs=None) -> Dist:
    """P(D | Q) proportional to P(Q | D)^gamma over the seed documents,
    normalised to sum to 1 (softmax in log space for stability)."""
    scores = _select_docs(query_terms, seed_ids, stats, mu, max_docs)
    if not scores:
        return {}
    top = max(gamma * s for s in scores.values())
    return _normalize({d: math.exp(gamma * s - top) for d, s in scores.items()})


# ----------------------------------------------------------------------------
# 3. RM1
# ----------------------------------------------------------------------------
def estimate_rm1(query_terms, seed_ids, stats, mu, gamma=1.0, max_docs=None) -> Dist:
    """P(w | R) = sum_D P(w | D) P(D | Q), over the vocabulary of the seed
    documents (plus the query terms)."""
    post = doc_posteriors(query_terms, seed_ids, stats, mu, gamma, max_docs)
    if not post:
        return {}
    models = _doc_models(post, stats)
    vocab = set(query_terms)
    for d in post:
        vocab.update(models[d][0])
    rm: Dist = {}
    for w in vocab:
        pc = stats.collection_prob(w)
        rm[w] = sum(post[d] * _p(w, models[d], pc, mu) for d in post)
    return _normalize(rm)


# ----------------------------------------------------------------------------
# 4. RM2
# ----------------------------------------------------------------------------
def estimate_rm2(query_terms, seed_ids, stats, mu, max_docs=None) -> Dist:
    """RM2 with a uniform document prior P(D) = 1/n over the (optionally
    max_docs-truncated) seed. A term w gets probability zero if some query term
    has zero mass under P(. | w) (only possible when mu = 0)."""
    docs = list(_select_docs(query_terms, seed_ids, stats, mu, max_docs))
    n, m = len(docs), len(query_terms)
    if n == 0 or m == 0:
        return {}
    models = _doc_models(docs, stats)
    vocab = set(query_terms)
    for d in docs:
        vocab.update(models[d][0])

    pq = [[_p(t, models[d], stats.collection_prob(t), mu) for t in query_terms] for d in docs]

    logp: Dict[str, float] = {}
    for w in vocab:
        pc = stats.collection_prob(w)
        pw = [_p(w, models[d], pc, mu) for d in docs]  # P(w | D_j)
        tot = sum(pw)
        if tot <= 0:
            continue
        lp = math.log(tot / n)  # log P(w), uniform P(D)
        ok = True
        for i in range(m):
            # sum_D P(q_i | D) P(D | w),  with P(D_j | w) = pw[j] / tot
            s = sum(pq[j][i] * pw[j] for j in range(n)) / tot
            if s <= 0:
                ok = False
                break
            lp += math.log(s)
        if ok:
            logp[w] = lp
    if not logp:
        return {}
    top = max(logp.values())
    return _normalize({w: math.exp(v - top) for w, v in logp.items()})


# ----------------------------------------------------------------------------
# 5. Term truncation
# ----------------------------------------------------------------------------
def top_terms(dist: Dist, n_terms: Optional[int], stats=None, select: str = "prob") -> Dist:
    """Keep the `n_terms` highest-scoring terms and renormalise.
    select="prob": rank by P(w | R).
    select="kl":   rank by P(w|R) * log(P(w|R) / P(w|C)), positive part only
                   (favours terms that are probable in the feedback model but
                   not merely common in the collection); kept terms are still
                   weighted by P(w | R)."""
    if not dist:
        return {}
    if n_terms is None or (select == "prob" and n_terms >= len(dist)):
        return _normalize(dist)
    if select == "kl":
        scored = {}
        for w, p in dist.items():
            pc = stats.collection_prob(w)
            if p > 0 and pc > 0:
                s = p * math.log(p / pc)
                if s > 0:
                    scored[w] = s
        order = sorted(scored, key=lambda w: (-scored[w], w))[:n_terms]
    elif select == "prob":
        order = sorted(dist, key=lambda w: (-dist[w], w))[:n_terms]
    else:
        raise ValueError(f"unknown term selection {select!r}")
    return _normalize({w: dist[w] for w in order})


# ----------------------------------------------------------------------------
# 6. RM3
# ----------------------------------------------------------------------------
def query_model(query_terms) -> Dist:
    """Maximum-likelihood query model P(w | Q) = c(w, Q) / |Q|."""
    c = Counter(query_terms)
    n = sum(c.values())
    return {t: v / n for t, v in c.items()} if n else {}


def interpolate_with_query_model(rm: Dist, qmodel: Dist, lam: float) -> Dist:
    """RM3: P(w) = lam * P(w|Q) + (1 - lam) * P(w|R)."""
    out: Dist = {}
    for w, p in qmodel.items():
        out[w] = out.get(w, 0.0) + lam * p
    for w, p in rm.items():
        out[w] = out.get(w, 0.0) + (1.0 - lam) * p
    return _normalize(out)


# ----------------------------------------------------------------------------
# 7. Entry point
# ----------------------------------------------------------------------------
def build_model(query_terms, seed_ids, stats, mu: float, cfg: RMConfig) -> Dist:
    """The expanded query model for one query, as selected by cfg.variant:

        "rm1" / "rm2"  pure relevance model, truncated to cfg.n_terms
        "rm3"          cfg.rm3_base's relevance model, truncated, interpolated
                       with the query model using cfg.lam

    Falls back to the plain query model when the seed yields no model, so a
    degenerate seed degrades to ordinary query likelihood instead of failing."""
    qm = query_model(query_terms)
    if not qm:
        return {}
    if cfg.variant == "rm3" and cfg.lam >= 1.0:
        return qm  # lam = 1: feedback switched off

    estimator = cfg.rm3_base if cfg.variant == "rm3" else cfg.variant
    if estimator == "rm1":
        rm = estimate_rm1(query_terms, seed_ids, stats, mu, cfg.gamma, cfg.max_docs)
    else:
        rm = estimate_rm2(query_terms, seed_ids, stats, mu, cfg.max_docs)
    rm = top_terms(rm, cfg.n_terms, stats, cfg.select)
    if not rm:
        return qm
    if cfg.variant == "rm3":
        return interpolate_with_query_model(rm, qm, cfg.lam)
    return rm


# ----------------------------------------------------------------------------
# 8. Ranking
# ----------------------------------------------------------------------------
def rank_by_cross_entropy(
    model: Dist,
    candidate_ids: Sequence[str],
    k: int,
    log_prob: Callable[[str, str], float],
) -> List[Tuple[str, float]]:
    """Rank candidates by sum_w model(w) * log P(w | D), best first.
    `log_prob(doc_id, term)` supplies the smoothed document log-probability so
    the caller controls the smoothing method. Duplicate candidate ids are
    scored once; ties keep candidate order."""
    seen, scored = set(), []
    for d in candidate_ids:
        if d in seen:
            continue
        seen.add(d)
        scored.append((d, sum(p * log_prob(d, w) for w, p in model.items())))
    scored.sort(key=lambda x: -x[1])
    return scored[:k]