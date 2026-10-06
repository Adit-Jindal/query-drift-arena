"""
analysis/tune_ql.py -- staged tuning for score_candidates(), on a per-query cache.

Stages (run in this order; each takes seconds once the cache exists):

  --stage jm         tune the JM lambda on ALL queries (independent of the router)
  --stage dirichlet  tune mu = scale x average doc length on ALL queries
  --stage fusion     blend the QL score with the FIRST-PASS RANK of the candidate pool
                     (RRF and z-score variants), with a shuffled-pool stress test
  --stage router     with --lam and --mu-scale fixed from the stages above, study
                     the JM/Dirichlet split: routing counts, oracle, threshold
                     grid over (MIN_RAW_LENGTH, MIN_STOPWORD_FRAC), and a
                     cross-validated estimate of whether routing helps at all

Each method is tuned on every query first so its parameters don't depend on the
router's thresholds; only the last stage couples them.

Examples (repo root):
    python -m analysis.tune_ql --stage jm  --corpus C --queries Q --qrels R --candidates K
    python -m analysis.tune_ql --stage dirichlet --lam 0.3 ...
    python -m analysis.tune_ql --stage router --lam 0.3 --mu-scale 4 ...

The first run builds a per-query cache (the slow part: prepare() reads the whole
corpus) and pickles it. It auto-invalidates when an input file or the tokenizer
config changes; use --rebuild after editing the stemmer/stopwords in lm_utils.py
(that is not detected).

Metrics: nDCG@10 (primary, used for every selection) and capped AP@10 =
AP@10 / min(10, R) (local analysis only; NOT the leaderboard MAP@10).
Selection is by mean nDCG@10; '*' marks values statistically indistinguishable
from the best (paired difference within 1 SE), and a k-fold CV estimate shows
how optimistic the in-sample best is.
"""
import argparse
import math
import os
import pickle
import random
import sys

import submission.feedback as fb
from submission.lm_utils import (
    Tokenizer,
    dirichlet_smoothed_log_prob as dir_lp,
    jelinek_mercer_smoothed_log_prob as jm_lp,
    _raw_tokens,
    _STOPWORDS,
)
from harness.metrics import ndcg_at_k
from harness.candidates_io import read_candidates
from harness.trec_io import read_queries, read_qrels


# ----------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------
def build_cache(args):
    fb.prepare(args.corpus)
    S = fb._STATS
    avgdl = S.collection_length / len(S.doc_ids)
    qrels = read_qrels(args.qrels)
    cands = read_candidates(args.candidates)

    queries, skipped = {}, 0
    for qid, text in read_queries(args.queries):
        if qid not in cands or qid not in qrels:
            skipped += 1
            continue
        terms = fb._TOKENIZER.tokenize(text)
        pool = [d for d, _ in cands[qid]]
        raw = _raw_tokens(text)
        queries[qid] = {
            "text": text,
            "pool": pool,  # first-pass order
            "qrels": qrels[qid],
            "pc": [S.collection_prob(t) for t in terms],
            "lens": [S.doc_lengths[d] for d in pool],
            "counts": [[S.doc_term_counts(d).get(t, 0) for t in terms] for d in pool],
            "raw_len": len(raw),
            "sw_frac": (sum(t in _STOPWORDS for t in raw) / len(raw)) if raw else 0.0,
        }
    if skipped:
        print(f"[cache] skipped {skipped} queries with no candidates or no qrels")
    return {"avgdl": avgdl, "queries": queries}


def load_or_build(args):
    paths = [args.corpus, args.queries, args.qrels, args.candidates]
    key = (tuple((p, os.path.getmtime(p)) for p in paths), Tokenizer().config)
    if os.path.exists(args.cache) and not args.rebuild:
        with open(args.cache, "rb") as f:
            cache = pickle.load(f)
        if cache.get("key") == key:
            print(f"[cache] loaded {args.cache}")
            return cache
        print("[cache] stale (inputs or tokenizer config changed); rebuilding")
    cache = build_cache(args)
    cache["key"] = key
    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
    with open(args.cache, "wb") as f:
        pickle.dump(cache, f)
    print(f"[cache] built and saved to {args.cache}")
    return cache


# ----------------------------------------------------------------------------
# Scoring + metrics from cache
# ----------------------------------------------------------------------------
def rank_ids(q, method, param):
    """method: 'first' (candidate order), 'D' (Dirichlet, param=mu), 'JM' (param=lambda)."""
    if method == "first":
        return list(q["pool"])
    f = dir_lp if method == "D" else jm_lp
    sc = [
        sum(f(c, L, p, param) for c, p in zip(counts, q["pc"]))
        for L, counts in zip(q["lens"], q["counts"])
    ]
    order = sorted(range(len(sc)), key=lambda i: -sc[i])  # stable: ties keep pool order
    return [q["pool"][i] for i in order]


def capped_ap_at_10(ranked, qrels):
    """AP over the top 10 divided by min(10, R). Self-contained (does not use
    harness.metrics.average_precision). Always in [0, 1]."""
    R = sum(v > 0 for v in qrels.values())
    if not R:
        return 0.0
    hits, s = 0, 0.0
    for i, d in enumerate(ranked[:10], start=1):
        if qrels.get(d, 0) > 0:
            hits += 1
            s += hits / i
    return s / min(10, R)


class Ev:
    """Memoised per-query (nDCG@10, capped AP@10), aligned to sorted qids."""

    def __init__(self, Q):
        self.Q, self.qids, self._memo = Q, sorted(Q), {}

    def per_query(self, method, param):
        key = (method, param)
        if key not in self._memo:
            out = []
            for qid in self.qids:
                q = self.Q[qid]
                top = rank_ids(q, method, param)[:10]
                out.append((ndcg_at_k(top, q["qrels"], 10), capped_ap_at_10(top, q["qrels"])))
            self._memo[key] = out
        return self._memo[key]

    def vec(self, method, param, idx=0):
        return [x[idx] for x in self.per_query(method, param)]


# ----------------------------------------------------------------------------
# Small stats helpers
# ----------------------------------------------------------------------------
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def paired_diff(a, b):
    """mean(a - b) and its standard error."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = mean(d)
    var = sum((x - m) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    return m, (var / n) ** 0.5


def wtl(a, b, eps=1e-9):
    w = sum(x - y > eps for x, y in zip(a, b))
    l = sum(y - x > eps for x, y in zip(a, b))
    return w, len(a) - w - l, l


def quantile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def make_folds(n, k):
    return [list(range(i, n, k)) for i in range(min(k, n))]


def is_verbose(q, min_len, sw_frac):
    return q["raw_len"] >= min_len and q["sw_frac"] >= sw_frac


# ----------------------------------------------------------------------------
# Stages 1 & 2: single-parameter sweep (JM lambda, Dirichlet mu)
# ----------------------------------------------------------------------------
def sweep(ev, title, method, grid, label, refs, k_folds):
    n = len(ev.qids)
    vecs = {p: ev.vec(method, p) for p in grid}
    aps = {p: ev.vec(method, p, 1) for p in grid}
    first = ev.vec("first", 0.0)

    best = max(grid, key=lambda p: mean(vecs[p]))
    within = []
    for p in grid:
        m, se = paired_diff(vecs[best], vecs[p])
        if m <= se:
            within.append(p)

    print(f"\n== {title} ==  ({n} queries, all of them)")
    print(f"{'config':<26}{'nDCG@10':>9}{'capAP@10':>10}{'vs 1st-pass W/T/L':>20}")
    for name, m, p in refs:
        v = ev.vec(m, p)
        print(f"{name:<26}{mean(v):>9.4f}{mean(ev.vec(m, p, 1)):>10.4f}{'':>20}")
    for p in grid:
        w, t, l = wtl(vecs[p], first)
        tag = "  <- best" if p == best else ("  *" if p in within else "")
        print(f"{label(p):<26}{mean(vecs[p]):>9.4f}{mean(aps[p]):>10.4f}{f'{w}/{t}/{l}':>20}{tag}")

    # k-fold CV: pick the best param on the other folds, score on the held-out fold
    chosen, held = [], [0.0] * n
    for fold in make_folds(n, k_folds):
        fs = set(fold)
        train = [i for i in range(n) if i not in fs]
        pb = max(grid, key=lambda p: mean(vecs[p][i] for i in train))
        chosen.append(pb)
        for i in fold:
            held[i] = vecs[pb][i]
    print(f"\nper-fold choice ({k_folds}-fold): " + ", ".join(label(p) for p in chosen))
    print(f"in-sample best nDCG@10: {mean(vecs[best]):.4f}    CV estimate: {mean(held):.4f}"
          f"    (gap = optimism of picking the max)")

    # plateau = contiguous run of within-1-SE grid points around the best one
    order = sorted(grid)
    bi = order.index(best)
    lo = hi = bi
    while lo > 0 and order[lo - 1] in within:
        lo -= 1
    while hi < len(order) - 1 and order[hi + 1] in within:
        hi += 1
    plateau = order[lo:hi + 1]
    rec = plateau[len(plateau) // 2]
    print(f"within 1 SE of best (*): {', '.join(label(p) for p in sorted(within))}")
    print(f"plateau around best: {label(plateau[0])} .. {label(plateau[-1])}")
    print(f"recommended (middle of the plateau): {label(rec)}")
    return best, rec


def jm_stage(ev, cache, args):
    grid = [float(x) for x in args.lambdas.split(",")]
    mu_ref = cache["avgdl"] * (args.mu_scale if args.mu_scale is not None else 1.0)
    refs = [("first-pass order", "first", 0.0), (f"Dirichlet mu={mu_ref:.0f}", "D", mu_ref)]
    best, rec = sweep(ev, "Stage 1: JM lambda", "JM", grid, lambda p: f"JM lambda={p}", refs, args.folds)
    print(f"\nnext: --stage dirichlet --lam {rec}")


def dirichlet_stage(ev, cache, args):
    avgdl = cache["avgdl"]
    scales = [float(x) for x in args.mu_scales.split(",")]
    grid = [s * avgdl for s in scales]
    label = lambda p: f"mu={p:.0f} ({p / avgdl:.2f}x avgdl)"
    refs = [("first-pass order", "first", 0.0)]
    if args.lam is not None:
        refs.append((f"JM lambda={args.lam}", "JM", args.lam))
    print(f"avg doc length = {avgdl:.1f} tokens")
    best, rec = sweep(ev, "Stage 2: Dirichlet mu", "D", grid, label, refs, args.folds)
    print(f"\nnext: --stage router --lam <JM lambda> --mu-scale {rec / avgdl:.3g}")


# ----------------------------------------------------------------------------
# Stage 3: router
# ----------------------------------------------------------------------------
def router_stage(ev, cache, args):
    if args.lam is None or args.mu_scale is None:
        sys.exit("router stage needs --lam and --mu-scale (take them from the jm / dirichlet stages)")
    Q, qids = ev.Q, ev.qids
    n = len(qids)
    mu = cache["avgdl"] * args.mu_scale
    vD, vJ = ev.vec("D", mu), ev.vec("JM", args.lam)
    oracle = mean(max(a, b) for a, b in zip(vD, vJ))

    print(f"\n== Stage 3: router ==  ({n} queries; Dirichlet mu={mu:.0f}, JM lambda={args.lam})")
    print(f"Dirichlet only {mean(vD):.4f}   JM only {mean(vJ):.4f}   per-query oracle {oracle:.4f}")
    print("(the oracle is an optimistic bound: a per-query max over two noisy systems "
          "beats both even for a random router)")

    # -- split at the current thresholds --------------------------------------
    use = [is_verbose(Q[q], args.min_len, args.sw_frac) for q in qids]
    jm_idx = [i for i, u in enumerate(use) if u]
    d_idx = [i for i, u in enumerate(use) if not u]
    lens = [Q[q]["raw_len"] for q in qids]
    fracs = [Q[q]["sw_frac"] for q in qids]
    print(f"\n-- split at min_len={args.min_len}, sw_frac>={args.sw_frac} --")
    print(f"routed to JM: {len(jm_idx)}   routed to Dirichlet: {len(d_idx)}")
    print(f"raw query length  min/median/max: {min(lens)}/{quantile(lens, .5)}/{max(lens)}")
    print(f"stopword fraction q25/median/q75: "
          f"{quantile(fracs, .25):.2f}/{quantile(fracs, .5):.2f}/{quantile(fracs, .75):.2f}")
    sub = lambda v, idx: mean(v[i] for i in idx) if idx else float("nan")
    print(f"{'':<14}{'JM-routed':>11}{'D-routed':>10}")
    print(f"{'Dirichlet':<14}{sub(vD, jm_idx):>11.4f}{sub(vD, d_idx):>10.4f}")
    print(f"{'JM':<14}{sub(vJ, jm_idx):>11.4f}{sub(vJ, d_idx):>10.4f}")

    # -- threshold grid (data-driven) ----------------------------------------
    len_grid = sorted({0, max(lens) + 1, *[quantile(lens, p) for p in (.2, .4, .6, .8)]})
    frac_grid = sorted({0.0, round(max(fracs) + 0.01, 2),
                        *[round(quantile(fracs, p), 2) for p in (.2, .4, .6, .8)]})
    cells = {}
    for ml in len_grid:
        for fr in frac_grid:
            u = [is_verbose(Q[q], ml, fr) for q in qids]
            cells[(ml, fr)] = ([vJ[i] if x else vD[i] for i, x in enumerate(u)], sum(u))

    print("\n-- threshold grid: nDCG@10 (#routed to JM) --")
    print("   min_len=0,frac=0.0 is always-JM; the largest values are always-Dirichlet")
    print(f"{'min_len':>8}" + "".join(f"{'frac>=' + str(f):>16}" for f in frac_grid))
    for ml in len_grid:
        row = f"{ml:>8}"
        for fr in frac_grid:
            v, nj = cells[(ml, fr)]
            row += f"{mean(v):>10.4f} ({nj:>3})"
        print(row)

    # -- CV: does tuning thresholds generalise? ------------------------------
    chosen, held = [], [0.0] * n
    for fold in make_folds(n, args.folds):
        fs = set(fold)
        train = [i for i in range(n) if i not in fs]
        # best train mean; ties -> fewer queries routed to JM
        cb = max(cells, key=lambda c: (mean(cells[c][0][i] for i in train), -cells[c][1]))
        chosen.append(cb)
        for i in fold:
            held[i] = cells[cb][0][i]
    best_cell = max(cells, key=lambda c: (mean(cells[c][0]), -cells[c][1]))
    print(f"\nin-sample best cell: min_len={best_cell[0]}, frac>={best_cell[1]} "
          f"-> {mean(cells[best_cell][0]):.4f} ({cells[best_cell][1]} to JM)")
    print(f"per-fold choices: " + "; ".join(f"({a},{b})" for a, b in chosen))
    cv = mean(held)
    single = max(mean(vD), mean(vJ))
    print(f"CV estimate of a tuned router: {cv:.4f}   best single method: {single:.4f}")
    if cv <= single:
        print("=> tuning the thresholds does NOT beat the best single method out-of-sample; "
              "prefer one method, or find a better routing feature.")
    else:
        print("=> the tuned router beats the best single method out-of-sample; "
              "choose thresholds from a stable plateau, not the single best cell.")


# ----------------------------------------------------------------------------
# Stage: first-pass-rank fusion (a seed-independent signal)
# ----------------------------------------------------------------------------
def base_scores(q, method, param):
    """Raw query-likelihood scores aligned to q['pool'] (first-pass order)."""
    f = dir_lp if method == "D" else jm_lp
    return [
        sum(f(c, L, p, param) for c, p in zip(counts, q["pc"]))
        for L, counts in zip(q["lens"], q["counts"])
    ]


def _ranks_desc(scores):
    """1-based rank of each item under descending score (ties: earlier pool position first)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    r = [0] * len(scores)
    for pos, i in enumerate(order, start=1):
        r[i] = pos
    return r


def _z(xs):
    m = mean(xs)
    sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
    return [0.0] * len(xs) if sd < 1e-12 else [(x - m) / sd for x in xs]


def fuse(scores, fp_rank, mode, w, k0):
    """Blend QL scores with the first-pass rank of each pool document.
    rrf: 1/(k0 + rank_QL) + w/(k0 + rank_firstpass)
    z:   z(QL log-score) + w * z(-ln rank_firstpass)"""
    if mode == "rrf":
        rq = _ranks_desc(scores)
        return [1.0 / (k0 + a) + w / (k0 + b) for a, b in zip(rq, fp_rank)]
    zq = _z(scores)
    zp = _z([-math.log(r) for r in fp_rank])
    return [a + w * b for a, b in zip(zq, zp)]


def fusion_stage(ev, cache, args):
    Q, qids = ev.Q, ev.qids
    n = len(qids)
    mu = cache["avgdl"] * (args.mu_scale if args.mu_scale is not None else 1.0)
    lam = args.lam if args.lam is not None else 0.5

    def base(q):
        if args.base == "D":
            return base_scores(q, "D", mu)
        if args.base == "JM":
            return base_scores(q, "JM", lam)
        use_jm = is_verbose(q, args.min_len, args.sw_frac)
        return base_scores(q, "JM", lam) if use_jm else base_scores(q, "D", mu)

    S = {qid: base(Q[qid]) for qid in qids}
    base_desc = {"D": f"Dirichlet mu={mu:.0f}", "JM": f"JM lambda={lam}",
                 "router": f"router (JM {lam} / D mu={mu:.0f})"}[args.base]

    def run(mode, w, k0, shuffle_seed=None):
        """Per-query (nDCG, capAP) vectors. mode None = plain QL; 'first' = first-pass order only.
        shuffle_seed: randomise the pool order the fusion sees (stress test: a grader
        that does not preserve first-pass order)."""
        nd, ap = [], []
        for qid in qids:
            q, sc = Q[qid], S[qid]
            m = len(sc)
            fp = list(range(1, m + 1))
            if shuffle_seed is not None:
                random.Random(f"{shuffle_seed}-{qid}").shuffle(fp)
            if mode is None:
                fs = sc
            elif mode == "first":
                fs = [-r for r in fp]
            else:
                fs = fuse(sc, fp, mode, w, k0)
            order = sorted(range(m), key=lambda i: -fs[i])
            top = [q["pool"][i] for i in order[:10]]
            nd.append(ndcg_at_k(top, q["qrels"], 10))
            ap.append(capped_ap_at_10(top, q["qrels"]))
        return nd, ap

    grid = [("rrf", w, k0) for k0 in (5, 20, 60) for w in (0.25, 0.5, 1.0, 2.0)]
    grid += [("z", w, 0) for w in (0.1, 0.25, 0.5, 1.0, 2.0)]
    label = lambda c: (f"rrf k0={c[2]} w={c[1]}" if c[0] == "rrf" else f"z w={c[1]}")

    ql_nd, ql_ap = run(None, 0, 0)
    fp_nd, fp_ap = run("first", 0, 0)
    res, shuf = {}, {}
    for c in grid:
        res[c] = run(*c)
        sh = [run(*c, shuffle_seed=s)[0] for s in range(args.shuffles)]
        shuf[c] = [mean(sh[j][i] for j in range(len(sh))) for i in range(n)]

    print(f"\n== Fusion with first-pass rank ==  ({n} queries; base = {base_desc})")
    print(f"{'config':<20}{'nDCG@10':>9}{'capAP':>8}{'dnDCG vs QL (+-SE)':>22}{'W/T/L':>10}"
          f"{'shuffled':>10}{'dShuf':>8}")
    print(f"{'QL (baseline)':<20}{mean(ql_nd):>9.4f}{mean(ql_ap):>8.4f}")
    print(f"{'first-pass order':<20}{mean(fp_nd):>9.4f}{mean(fp_ap):>8.4f}")
    best = max(grid, key=lambda c: mean(res[c][0]))
    for c in grid:
        nd, ap = res[c]
        d, se = paired_diff(nd, ql_nd)
        w_, t_, l_ = wtl(nd, ql_nd)
        ds = mean(shuf[c]) - mean(ql_nd)
        tag = ("  <- best" if c == best else "") + ("  +" if d > se and c != best else "")
        print(f"{label(c):<20}{mean(nd):>9.4f}{mean(ap):>8.4f}{f'{d:+.4f} +-{se:.4f}':>22}"
              f"{f'{w_}/{t_}/{l_}':>10}{mean(shuf[c]):>10.4f}{ds:>+8.3f}{tag}")
    print("'+' = gain over QL larger than its paired SE.  'shuffled' = same blend when the pool order "
          f"is random ({args.shuffles} draws): the downside if the grader does not preserve first-pass order.")

    # cross-validated estimate of picking the best blend
    held = [0.0] * n
    chosen = []
    for fold in make_folds(n, args.folds):
        fs_ = set(fold)
        train = [i for i in range(n) if i not in fs_]
        cb = max(grid, key=lambda c: mean(res[c][0][i] for i in train))
        chosen.append(cb)
        for i in fold:
            held[i] = res[cb][0][i]
    d, se = paired_diff(held, ql_nd)
    print(f"\nper-fold choice: " + "; ".join(label(c) for c in chosen))
    print(f"CV estimate of the tuned blend: {mean(held):.4f}   QL: {mean(ql_nd):.4f}   "
          f"gain {d:+.4f} (+-{se:.4f})")
    print("Keep it only if the CV gain beats its SE AND the shuffled downside is something you can live with.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["jm", "dirichlet", "router", "fusion"], default="jm")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--cache", default=None, help="pickle path (default: analysis/.cache_<queries file>.pkl)")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lambdas", default="0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95",
                    help="JM lambda grid (stage jm)")
    ap.add_argument("--mu-scales", default="0.25,0.5,1,2,4,8,13,20",
                    help="Dirichlet mu = scale x avg doc length (stage dirichlet)")
    ap.add_argument("--lam", type=float, default=None, help="fixed JM lambda (stages dirichlet/router)")
    ap.add_argument("--mu-scale", type=float, default=None, help="fixed mu scale (stages jm ref row / router)")
    ap.add_argument("--base", choices=["D", "JM", "router"], default="D", help="base scorer for the fusion stage")
    ap.add_argument("--shuffles", type=int, default=5, help="pool-shuffle draws for the fusion stress test")
    ap.add_argument("--min-len", type=int, default=5, help="MIN_RAW_LENGTH for the split report (router)")
    ap.add_argument("--sw-frac", type=float, default=0.3, help="MIN_STOPWORD_FRAC for the split report (router)")
    args = ap.parse_args()
    if args.cache is None:
        args.cache = os.path.join("analysis", f".cache_{os.path.basename(args.queries)}.pkl")

    cache = load_or_build(args)
    ev = Ev(cache["queries"])
    print(f"queries: {len(ev.qids)}   avg doc length: {cache['avgdl']:.1f} tokens")
    {"jm": jm_stage, "dirichlet": dirichlet_stage, "router": router_stage, "fusion": fusion_stage}[args.stage](ev, cache, args)


if __name__ == "__main__":
    main()