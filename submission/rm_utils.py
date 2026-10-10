"""
submission/rm_utils.py -- relevance models for pseudo-relevance feedback:
RM1, RM2 and RM3, plus cross-entropy reranking. Pure Python, stdlib only.

Layout (top to bottom)
    0. RMConfig            -- every tunable knob, validated, in one place
    1. helpers             -- seed cleaning, Dirichlet document models
    2. P(D | Q)            -- how much each seed document is trusted
    3. RM1                 -- i.i.d. sampling
    4. RM2                 -- conditional sampling
    5. term truncation     -- keep the strongest expansion terms
    5b. pool background    -- optional: subtract the candidate pool's own term distribution
    5c. seed coherence     -- optional: adapt lam / bg_weight to how self-consistent the seed is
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

    Pool-background subtraction (optional; cfg.bg_weight = pi > 0; pi = 0 is the textbook model)
        Only the candidate pool is ever reranked, so a term spread evenly over the
        whole pool cannot separate its documents. If some seed documents are noise
        drawn from the pool, the seed's term distribution is roughly a mixture
            P(w | R) ~ (1 - f) * theta_relevant(w) + f * P_pool(w),
        where P_pool(w) is the average document model over the pool (same Dirichlet
        smoothing as the seed documents). Subtracting pi * P_pool(w), flooring at 0,
        and renormalising removes that component. Terms absent from every pool
        document are dropped (they cannot change the ranking).

    Seed-coherence adaptation (optional; cfg.adaptive = True)
        Real feedback documents resemble each other; noise documents drawn from the
        pool resemble them less. seed_coherence() measures the mean pairwise cosine
        similarity of the seed documents (tf * surprisal vectors) and standardises it
        against the same statistic for random same-size subsets of the candidate pool
        (a null distribution that needs no outside calibration):  z = (C - mu0) / sd0.
        With s = clip((z - z_lo) / (z_hi - z_lo), 0, 1)  (s = 1: coherent seed):
            lam_eff = lam_hi - (lam_hi - lam_lo) * s    coherent -> trust feedback more
            pi_eff  = bg_max * (1 - s)                  incoherent -> subtract more pool background
        This is a SET-level statistic that only modulates how much feedback is trusted;
        it never discards individual seed documents. If z cannot be computed (seed of
        fewer than 2 documents, tiny pool) the static cfg.lam / cfg.bg_weight are used.

    Ranking
        score(D) = sum_w P_model(w) * log P(w | D)
        (= -cross-entropy = -KL(P_model || P(.|D)) up to a constant across
        documents). With lam = 1 this is query likelihood up to a constant
        factor, so it reproduces score_candidates()'s ordering.
"""
import math
import random
import zlib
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
    bg_weight: float = 0.2           # pool-background subtraction strength pi in [0, 1); 0 = off
    adaptive: bool = True           # drive lam / bg_weight from seed coherence (see seed_coherence)
    lam_lo: float = 0.3              # adaptive: lam for a fully coherent seed (strong feedback)
    lam_hi: float = 0.8              # adaptive: lam for a seed no more coherent than random pool docs
    bg_max: float = 0.0              # adaptive: pool-background weight for an incoherent seed
    z_lo: float = 0.0                # adaptive: coherence z at/below which the seed counts as incoherent
    z_hi: float = 3.0                # adaptive: coherence z at/above which the seed counts as coherent
    n_null: int = 40                 # adaptive: random pool subsets used for the null distribution
    anchor_m: int = 3                # anchor weighting (RM1 base): size of the best-matching anchor set
    anchor_sharp: float = 0.0        # anchor weighting exponent; 0 = off
    support_pow: float = 0.0         # expansion-term weight *= (share of seed docs containing it) ** this; 0 = off
    lam_cov: float = 0.0             # RM3: raise lam by up to this much when the model barely covers the query; 0 = off
    cov_lo: float = 0.05             # query-term mass of P(w|R) at/below which coverage counts as 0
    cov_hi: float = 0.30             # query-term mass of P(w|R) at/above which coverage counts as 1
    window: Optional[int] = None     # rerank only the top-`window` pool docs under the base scorer (when k <= window)
    w_coh: float = 1.0               # adaptive trust: weight of seed coherence (z)
    w_div: float = 0.0               # adaptive trust: weight of query-feedback divergence (JS)
    w_loo: float = 0.0               # adaptive trust: weight of leave-one-out ranking stability
    div_lo: float = 0.05             # JS divergence at/below which the feedback model is fully trusted
    div_hi: float = 0.40             # JS divergence at/above which it is not trusted
    loo_lo: float = 0.10             # leave-one-out instability at/below which the seed is fully trusted
    loo_hi: float = 0.60             # instability at/above which it is not trusted
    loo_max: int = 5                 # how many (highest-weight) seed docs are left out in turn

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
        if not 0.0 <= self.bg_weight < 1.0:
            raise ValueError(f"bg_weight must be in [0, 1), got {self.bg_weight!r}")
        if not (0.0 <= self.lam_lo <= self.lam_hi <= 1.0):
            raise ValueError("need 0 <= lam_lo <= lam_hi <= 1")
        if not 0.0 <= self.bg_max < 1.0:
            raise ValueError(f"bg_max must be in [0, 1), got {self.bg_max!r}")
        if not self.z_hi > self.z_lo:
            raise ValueError("need z_hi > z_lo")
        if self.n_null < 5:
            raise ValueError("n_null must be >= 5")
        if self.support_pow < 0 or not 0.0 <= self.lam_cov <= 1.0 or not 0.0 <= self.cov_lo < self.cov_hi:
            raise ValueError("need support_pow >= 0, lam_cov in [0, 1], 0 <= cov_lo < cov_hi")
        if min(self.w_coh, self.w_div, self.w_loo) < 0 or self.w_coh + self.w_div + self.w_loo <= 0:
            raise ValueError("signal weights must be >= 0 and not all zero")
        if not (self.div_hi > self.div_lo >= 0 and self.loo_hi > self.loo_lo >= 0) or self.loo_max < 1:
            raise ValueError("need div_hi > div_lo >= 0, loo_hi > loo_lo >= 0, loo_max >= 1")
        if self.window is not None and self.window < 1:
            raise ValueError("window must be None or >= 1")
        if self.anchor_m < 1 or self.anchor_sharp < 0:
            raise ValueError("need anchor_m >= 1 and anchor_sharp >= 0")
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
def doc_posteriors(query_terms, seed_ids, stats, mu, gamma=1.0, max_docs=None,
                   anchor_m=3, anchor_sharp=0.0) -> Dist:
    """P(D | Q) proportional to P(Q | D)^gamma over the seed documents,
    normalised to sum to 1 (softmax in log space for stability).

    Anchor weighting (anchor_sharp > 0; 0 = textbook): the `anchor_m` seed docs
    that best match the query form an anchor set; every seed doc's weight is
    multiplied by (mean cosine similarity to the anchor docs) ** anchor_sharp,
    so documents far from the best-matching ones count for less. Soft weights,
    nothing is discarded."""
    scores = _select_docs(query_terms, seed_ids, stats, mu, max_docs)
    if not scores:
        return {}
    logw = {d: gamma * s for d, s in scores.items()}
    if anchor_sharp > 0 and len(scores) >= 3:
        order = sorted(scores, key=lambda d: -scores[d])
        anchor = order[: min(anchor_m, len(order))]
        for d in scores:
            others = [a for a in anchor if a != d]
            sim = sum(_cosine(d, a, stats) for a in others) / len(others) if others else 1.0
            logw[d] += anchor_sharp * math.log(max(sim, 1e-3))
    top = max(logw.values())
    return _normalize({d: math.exp(v - top) for d, v in logw.items()})


def effective_seed_size(post: Dist) -> float:
    """1 / sum_D P(D|Q)^2: how many seed documents effectively shape the model."""
    return 1.0 / sum(p * p for p in post.values()) if post else 0.0


# ----------------------------------------------------------------------------
# 3. RM1
# ----------------------------------------------------------------------------
def estimate_rm1(query_terms, seed_ids, stats, mu, gamma=1.0, max_docs=None,
                 anchor_m=3, anchor_sharp=0.0) -> Dist:
    """P(w | R) = sum_D P(w | D) P(D | Q), over the vocabulary of the seed
    documents (plus the query terms)."""
    post = doc_posteriors(query_terms, seed_ids, stats, mu, gamma, max_docs, anchor_m, anchor_sharp)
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
# 5b. Pool background
# ----------------------------------------------------------------------------
def pool_background(pool_ids: Sequence[str], stats, mu: float):
    """Sufficient statistics of the average Dirichlet document model over the
    pool:   P_pool(w) = (part.get(w, 0) + coef * P(w|C)) / n
    with part[w] = sum_D c(w, D) / (|D| + mu),  coef = mu * sum_D 1 / (|D| + mu).
    One pass over the pool's tokens; returns (part, coef, n)."""
    pool = [d for d in dict.fromkeys(pool_ids) if d in stats.doc_lengths]
    part: Dict[str, float] = {}
    inv = 0.0
    for d in pool:
        denom = stats.doc_lengths[d] + mu
        if denom <= 0:
            continue
        inv += 1.0 / denom
        for w, c in stats.doc_term_counts(d).items():
            part[w] = part.get(w, 0.0) + c / denom
    return part, mu * inv, len(pool)


def subtract_background(rm: Dist, bg, stats, weight: float) -> Dist:
    """P'(w) proportional to max(0, P(w|R) - weight * P_pool(w)), over terms that
    occur in at least one pool document; renormalised ({} if nothing survives)."""
    part, coef, n = bg
    if n == 0 or weight <= 0:
        return rm
    out: Dist = {}
    for w, p in rm.items():
        if part.get(w, 0.0) <= 0:
            continue
        v = p - weight * (part[w] + coef * stats.collection_prob(w)) / n
        if v > 0:
            out[w] = v
    return _normalize(out)


# ----------------------------------------------------------------------------
# 5c. Seed coherence
# ----------------------------------------------------------------------------
def _stats_cache(stats) -> dict:
    """Per-stats cache of document vectors and pairwise cosines (reused across
    calls that share documents, e.g. every call for one query's pool)."""
    try:
        return stats.__dict__.setdefault("_rm_coh_cache", {"vec": {}, "cos": {}})
    except AttributeError:  # stats object without a __dict__: no caching
        return {"vec": {}, "cos": {}}


def _doc_vector(doc_id: str, stats) -> Dict[str, float]:
    """L2-normalised (1 + ln tf) * (-ln P(t|C)) vector: frequent terms in the
    collection count for little, rare ones for a lot."""
    cache = _stats_cache(stats)["vec"]
    v = cache.get(doc_id)
    if v is None:
        raw = {}
        for t, c in stats.doc_term_counts(doc_id).items():
            pc = stats.collection_prob(t)
            if c > 0 and pc > 0:
                raw[t] = (1.0 + math.log(c)) * (-math.log(pc))
        norm = math.sqrt(sum(x * x for x in raw.values()))
        v = {t: x / norm for t, x in raw.items()} if norm > 0 else {}
        cache[doc_id] = v
    return v


def _cosine(a: str, b: str, stats) -> float:
    cache = _stats_cache(stats)["cos"]
    key = (a, b) if a <= b else (b, a)
    c = cache.get(key)
    if c is None:
        u, v = _doc_vector(a, stats), _doc_vector(b, stats)
        if len(u) > len(v):
            u, v = v, u
        c = sum(x * v.get(t, 0.0) for t, x in u.items())
        cache[key] = c
    return c


def mean_pairwise_cosine(doc_ids: Sequence[str], stats) -> float:
    n = len(doc_ids)
    if n < 2:
        return 0.0
    tot = sum(_cosine(doc_ids[i], doc_ids[j], stats) for i in range(n) for j in range(i + 1, n))
    return tot / (n * (n - 1) / 2)


def seed_coherence(seed_ids: Sequence[str], pool_ids: Sequence[str], stats, n_null: int = 40):
    """(C, mu0, sd0, z): C = mean pairwise cosine of the seed documents; mu0 and
    sd0 = mean and standard deviation of the same statistic over `n_null` random
    subsets of the candidate pool with the seed's size; z = (C - mu0) / sd0.
    The subsets are drawn with a generator seeded from the pool's ids, so the
    result depends only on the arguments. Returns None when it cannot be
    computed (fewer than 2 seed docs, pool too small, degenerate null)."""
    seed = [d for d in dict.fromkeys(seed_ids) if d in stats.doc_lengths]
    pool = [d for d in dict.fromkeys(pool_ids) if d in stats.doc_lengths]
    k = len(seed)
    if k < 2 or len(pool) < k + 2:
        return None
    rng = random.Random(zlib.crc32("|".join(sorted(pool)).encode("utf-8")) + k)
    null = [mean_pairwise_cosine(rng.sample(pool, k), stats) for _ in range(n_null)]
    mu0 = sum(null) / len(null)
    sd0 = math.sqrt(sum((x - mu0) ** 2 for x in null) / len(null))
    if sd0 < 1e-9:
        return None
    c = mean_pairwise_cosine(seed, stats)
    return c, mu0, sd0, (c - mu0) / sd0
 
 
def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))
 
 
def adaptive_from_trust(s: float, cfg: "RMConfig"):
    """(lam_eff, bg_eff) for a trust score s in [0, 1] (1 = trust the feedback)."""
    return cfg.lam_hi - (cfg.lam_hi - cfg.lam_lo) * s, cfg.bg_max * (1.0 - s)
 
 
def adaptive_params(z: float, cfg: "RMConfig"):
    """(lam_eff, bg_eff, s) for a coherence z-score alone; s in [0, 1], 1 = coherent."""
    s = _clip01((z - cfg.z_lo) / (cfg.z_hi - cfg.z_lo))
    return (*adaptive_from_trust(s, cfg), s)
 
 
def js_divergence(p: Dist, q: Dist) -> float:
    """Jensen-Shannon divergence (natural log, in [0, ln 2])."""
    d = 0.0
    for w in set(p) | set(q):
        a, b = p.get(w, 0.0), q.get(w, 0.0)
        m = 0.5 * (a + b)
        if a > 0:
            d += 0.5 * a * math.log(a / m)
        if b > 0:
            d += 0.5 * b * math.log(b / m)
    return d
 
 
def _estimate(query_terms, seed_ids, stats, mu, cfg: "RMConfig") -> Dist:
    est = cfg.rm3_base if cfg.variant == "rm3" else cfg.variant
    if est == "rm1":
        return estimate_rm1(query_terms, seed_ids, stats, mu, cfg.gamma, cfg.max_docs, cfg.anchor_m, cfg.anchor_sharp)
    return estimate_rm2(query_terms, seed_ids, stats, mu, cfg.max_docs)
 
 
def loo_instability(query_terms, seed_ids, stats, mu, cfg: "RMConfig", base_model: Dist, rank_fn):
    """1 - mean top-10 overlap between the ranking under the full-seed model and
    under models re-estimated with one of the `loo_max` highest-weight seed docs
    left out. High = the ranking hinges on single seed documents."""
    if len(seed_ids) < 3 or rank_fn is None or not base_model:
        return None
    post = doc_posteriors(query_terms, seed_ids, stats, mu, cfg.gamma, cfg.max_docs, cfg.anchor_m, cfg.anchor_sharp)
    full = rank_fn(base_model)
    ov = []
    for d in sorted(post, key=lambda x: -post[x])[: cfg.loo_max]:
        m = top_terms(_estimate(query_terms, [x for x in seed_ids if x != d], stats, mu, cfg),
                      cfg.n_terms, stats, cfg.select)
        if m:
            ov.append(len(set(full) & set(rank_fn(m))) / max(1, len(full)))
    return 1.0 - sum(ov) / len(ov) if ov else None
 
 
def feedback_signals(query_terms, seed_ids, pool_ids, stats, mu, cfg: "RMConfig", rank_fn=None,
                     which=("z", "div", "loo"), rm: Optional[Dist] = None) -> Dict[str, Optional[float]]:
    """The three seed-quality signals (None when not computable):
    z   feedback-set coherence (seed_coherence z-score; high = coherent)
    div query-feedback divergence (JS between the query model and the truncated
        relevance model; high = feedback strays from the query)
    loo leave-one-out ranking instability (high = unstable)"""
    out: Dict[str, Optional[float]] = {}
    if "z" in which:
        c = seed_coherence(seed_ids, pool_ids, stats, cfg.n_null) if pool_ids else None
        out["z"] = None if c is None else c[3]
    if "div" in which or "loo" in which:
        qm = query_model(query_terms)
        base = top_terms(rm if rm is not None else _estimate(query_terms, seed_ids, stats, mu, cfg),
                         cfg.n_terms, stats, cfg.select)
        if "div" in which:
            out["div"] = js_divergence(qm, base) if base else None
        if "loo" in which:
            out["loo"] = loo_instability(query_terms, seed_ids, stats, mu, cfg, base, rank_fn)
    return out
 
 
def trust_score(sig: Dict[str, Optional[float]], cfg: "RMConfig") -> Optional[float]:
    """Weighted mean of the available signals mapped to [0, 1] trust; None if none available."""
    parts = []
    if cfg.w_coh > 0 and sig.get("z") is not None:
        parts.append((cfg.w_coh, _clip01((sig["z"] - cfg.z_lo) / (cfg.z_hi - cfg.z_lo))))
    if cfg.w_div > 0 and sig.get("div") is not None:
        parts.append((cfg.w_div, 1.0 - _clip01((sig["div"] - cfg.div_lo) / (cfg.div_hi - cfg.div_lo))))
    if cfg.w_loo > 0 and sig.get("loo") is not None:
        parts.append((cfg.w_loo, 1.0 - _clip01((sig["loo"] - cfg.loo_lo) / (cfg.loo_hi - cfg.loo_lo))))
    tot = sum(w for w, _ in parts)
    return sum(w * t for w, t in parts) / tot if tot > 0 else None
 
 
def apply_support(rm: Dist, query_terms, seed_ids, stats, mu, max_docs, delta: float) -> Dist:
    """Multiply P(w|R) by (fraction of the used seed docs containing w) ** delta and
    renormalise: terms backed by several seed documents beat one-document terms."""
    docs = list(_select_docs(query_terms, seed_ids, stats, mu, max_docs))
    n = len(docs)
    if n == 0:
        return rm
    df: Counter = Counter()
    for d in docs:
        df.update(stats.doc_term_counts(d).keys())
    return _normalize({w: v for w, v in ((w, p * (df.get(w, 0) / n) ** delta) for w, p in rm.items()) if v > 0})
 
 
def query_coverage(rm: Dist, query_terms) -> float:
    """Probability mass the relevance model puts on the query's own terms."""
    return sum(rm.get(t, 0.0) for t in set(query_terms))
 
 
def coverage_score(rm: Dist, query_terms, cfg: "RMConfig") -> float:
    c = query_coverage(rm, query_terms)
    return min(1.0, max(0.0, (c - cfg.cov_lo) / (cfg.cov_hi - cfg.cov_lo)))
 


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
def _build(query_terms, seed_ids, stats, mu: float, cfg: RMConfig,
           pool_ids: Optional[Sequence[str]] = None, rank_fn=None) -> Tuple[Dist, bool]:
    """Expanded query model as selected by cfg.variant (see module docstring).
    Returns (model, applied); applied is False when feedback does not apply
    (lam = 1, empty seed, no surviving terms) and the plain query model is returned.
    rank_fn(model) -> top-10 pool doc ids; only needed when cfg.adaptive and cfg.w_loo > 0."""
    qm = query_model(query_terms)
    if not qm:
        return {}, False
    lam, bg = cfg.lam, cfg.bg_weight
    if not cfg.adaptive and cfg.variant == "rm3" and lam >= 1.0:
        return qm, False  # lam = 1: feedback switched off
 
    rm = _estimate(query_terms, seed_ids, stats, mu, cfg)
    if cfg.adaptive:
        which = tuple(n for n, w in (("z", cfg.w_coh), ("div", cfg.w_div), ("loo", cfg.w_loo)) if w > 0)
        s = trust_score(feedback_signals(query_terms, seed_ids, pool_ids, stats, mu, cfg, rank_fn, which, rm), cfg)
        if s is not None:
            lam, bg = adaptive_from_trust(s, cfg)
    if cfg.variant == "rm3" and lam >= 1.0:
        return qm, False
    if cfg.variant == "rm3" and cfg.lam_cov > 0:
        lam = min(1.0, lam + cfg.lam_cov * (1.0 - coverage_score(rm, query_terms, cfg)))
        if lam >= 1.0:
            return qm, False
    if cfg.support_pow > 0:
        rm = apply_support(rm, query_terms, seed_ids, stats, mu, cfg.max_docs, cfg.support_pow)
    if bg > 0 and pool_ids:
        rm = subtract_background(rm, pool_background(pool_ids, stats, mu), stats, bg)
    rm = top_terms(rm, cfg.n_terms, stats, cfg.select)
    if not rm:
        return qm, False
    if cfg.variant == "rm3":
        return interpolate_with_query_model(rm, qm, lam), True
    return rm, True
 
 
def build_model(query_terms, seed_ids, stats, mu: float, cfg: RMConfig,
                pool_ids: Optional[Sequence[str]] = None) -> Dist:
    """Expanded query model (the plain query model when no feedback applies)."""
    return _build(query_terms, seed_ids, stats, mu, cfg, pool_ids)[0]
 
 
def build_model_ex(query_terms, seed_ids, stats, mu: float, cfg: RMConfig,
                   pool_ids: Optional[Sequence[str]] = None, rank_fn=None) -> Tuple[Dist, bool]:
    """(model, applied). applied is False when feedback is switched off or the
    seed yields nothing (lam = 1, empty seed, no surviving terms): the caller
    must then score exactly like the base retriever."""
    return _build(query_terms, seed_ids, stats, mu, cfg, pool_ids, rank_fn)
 
 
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