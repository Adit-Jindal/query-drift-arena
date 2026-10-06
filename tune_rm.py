"""
analysis/tune_rm.py -- sweep relevance-model settings across clean and noisy
pseudo-relevant seeds (Tracks B and C), and produce the numbers/plot the report
needs.

Run from the repo root (reads the Track A constants already set in feedback.py):

    python -m analysis.tune_rm --preset lambda \
        --corpus data/.../corpus.jsonl --queries data/.../queries_dev.tsv \
        --qrels data/.../qrels_dev.txt --candidates data/.../candidates_dev.jsonl \
        --csv analysis/lambda.csv --plot analysis/lambda.png

    python -m analysis.tune_rm --preset bg --rm3-base rm1 ...     # pool-background idea
    python -m analysis.tune_rm --preset refine --lam 0.4 ...

Presets
    lambda   pure RM1, pure RM2, and RM3 over both bases for lam = 0, 0.1 .. 1.0
             (lam = 1 must reproduce the Track A numbers: a built-in sanity check).
             This is the data behind the report's "nDCG@10 vs lambda" plot.
    bg       the pool-background idea: for each lam in --bg-lams, sweep
             bg_weight in --bg-weights (0 = textbook v1), with paired differences
             against the bg_weight = 0 row at the same lam, plus an oracle-seed row.
    refine   one-at-a-time sweeps around a base config: lam, n_terms, gamma,
             max_docs, select, bg_weight, and the estimation mu (--rm-mu-scale).

What is measured, per configuration (all nDCG@10, macro-averaged over queries)
    clean       seed = the top-PRF_DEPTH of score_candidates()   (Track B)
    noisy@L     seed perturbed at noise fraction L, averaged over --noise-seeds
                independent draws per query                       (Track C input)
    retention   mean over levels of noisy nDCG / clean nDCG, clamped to [0, 1]
                (the leaderboard's definition; the grading levels are undisclosed,
                so extra levels such as 0.75 are included on purpose)
    J           a transparent stand-in for the leaderboard weighting: min-max
                normalise clean and retention within the table, then
                (0.25 * clean + 0.35 * retention) / 0.60.  The real score is a
                class percentile, which no single team can compute -- use J to
                shortlist and '#' (Pareto-optimal in clean vs retention) to see
                the real trade-off, then decide.
    flags       '!' = some noisy score is below the QL baseline (feedback is
                hurting you relative to ignoring the seed).

Noise: harness.noise_injection (public practice recipe) with
    --noise-mode uniform   replacement docs drawn uniformly from the candidate pool
    --noise-mode near      drawn only from ranks PRF_DEPTH+1 .. 3*PRF_DEPTH of the
                           pool under score_candidates(): "plausible but wrong"
                           contamination, harder than uniform.

Speed: relevance-model estimates and pool backgrounds are memoised, so sweeping
lam / n_terms / select reuses them. The run still pays one prepare() corpus
pass up front.
"""
import argparse
import csv
import dataclasses
import random
import sys
import time
from typing import Dict, List, Optional

import submission.feedback as fb
from submission import rm_utils
from submission.rm_utils import RMConfig
from harness import noise_injection
from harness.candidates_io import read_candidates
from harness.metrics import ndcg_at_k
from harness.trec_io import read_queries, read_qrels

W_CLEAN, W_RET = 0.25, 0.35  # leaderboard weights of Track B and Track C


# ----------------------------------------------------------------------------
# Memoise the expensive parts (relevance-model estimation, pool background)
# ----------------------------------------------------------------------------
def install_memo():
    def memoize(fn):
        cache = {}

        def wrapped(query_terms, seed_ids, stats, mu, *args):
            key = (tuple(query_terms), tuple(seed_ids), mu, args)
            if key not in cache:
                cache[key] = fn(query_terms, seed_ids, stats, mu, *args)
            return cache[key]

        return wrapped

    rm_utils.estimate_rm1 = memoize(rm_utils.estimate_rm1)
    rm_utils.estimate_rm2 = memoize(rm_utils.estimate_rm2)

    orig_pb, pb_cache = rm_utils.pool_background, {}

    def pool_background(pool_ids, stats, mu):
        key = (tuple(pool_ids), mu)
        if key not in pb_cache:
            pb_cache[key] = orig_pb(pool_ids, stats, mu)
        return pb_cache[key]

    rm_utils.pool_background = pool_background


# ----------------------------------------------------------------------------
# Workload: pools, qrels, clean / noisy / oracle seeds, built once
# ----------------------------------------------------------------------------
@dataclasses.dataclass
class QueryWork:
    qid: str
    text: str
    pool: List[str]
    qrels: Dict[str, int]
    clean: List[str]
    noisy: Dict[float, List[List[str]]]
    oracle: List[str]


def build_workload(args, levels) -> List[QueryWork]:
    qrels = read_qrels(args.qrels)
    cands = read_candidates(args.candidates)
    work = []
    for qid, text in read_queries(args.queries):
        if qid not in cands or qid not in qrels:
            continue
        pool = [d for d, _ in cands[qid]]
        ranked = [d for d, _ in fb.score_candidates(text, pool, len(pool))]
        clean = ranked[: args.prf_depth]
        if args.noise_mode == "near":
            draw_from = ranked[args.prf_depth: 3 * args.prf_depth] or pool
        else:
            draw_from = pool
        noisy = {}
        for lvl in levels:
            noisy[lvl] = [
                noise_injection.perturb_pseudo_relevant_set(
                    clean, draw_from, lvl,
                    random.Random(noise_injection.stable_seed(qid, base_seed=s)),
                )
                for s in range(args.noise_seeds)
            ]
        q = qrels[qid]
        pos = {d: i for i, d in enumerate(pool)}
        rel = sorted((d for d in pool if q.get(d, 0) > 0), key=lambda d: (-q[d], pos[d]))
        work.append(QueryWork(qid, text, pool, q, clean, noisy, rel[: args.prf_depth]))
    return work


# ----------------------------------------------------------------------------
# Evaluation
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


@dataclasses.dataclass
class Row:
    label: str
    cfg: RMConfig
    mu_scale: float
    clean: float
    noisy: Dict[float, float]
    retention: float
    clean_q: List[float]
    noisy_q: Dict[float, List[float]]

    def avg_noisy_q(self):
        lv = list(self.noisy_q)
        return [mean(self.noisy_q[l][i] for l in lv) for i in range(len(self.clean_q))]


class Evaluator:
    def __init__(self, work, levels, avgdl):
        self.work, self.levels, self.avgdl = work, levels, avgdl
        self._memo = {}

    def ql(self) -> float:
        return mean(
            ndcg_at_k([d for d, _ in fb.score_candidates(w.text, w.pool, 10)], w.qrels, 10)
            for w in self.work
        )

    def _ndcg(self, w, seed, cfg, mu):
        res = fb._rm_rerank(w.text, seed, w.pool, 10, cfg, mu)
        return ndcg_at_k([d for d, _ in res], w.qrels, 10)

    def run(self, cfg: RMConfig, mu_scale: float, label: str) -> Row:
        key = (cfg, mu_scale)
        if key not in self._memo:
            mu = mu_scale * self.avgdl
            clean_q = [self._ndcg(w, w.clean, cfg, mu) for w in self.work]
            noisy_q = {
                lvl: [mean(self._ndcg(w, s, cfg, mu) for s in w.noisy[lvl]) for w in self.work]
                for lvl in self.levels
            }
            clean = mean(clean_q)
            noisy = {lvl: mean(v) for lvl, v in noisy_q.items()}
            ret = 0.0
            if clean > 0 and noisy:
                ret = max(0.0, min(1.0, mean(noisy.values()) / clean))
            self._memo[key] = Row(label, cfg, mu_scale, clean, noisy, ret, clean_q, noisy_q)
        return dataclasses.replace(self._memo[key], label=label)

    def oracle(self, cfg: RMConfig, mu_scale: float) -> float:
        """nDCG@10 when the seed is the relevant docs of the pool (qrels): the
        ceiling of what this estimator could do with a perfect seed."""
        mu = mu_scale * self.avgdl
        return mean(self._ndcg(w, w.oracle, cfg, mu) for w in self.work)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def scalarize(rows: List[Row]) -> List[float]:
    def norm(vals):
        lo, hi = min(vals), max(vals)
        return [0.5] * len(vals) if hi - lo < 1e-12 else [(v - lo) / (hi - lo) for v in vals]

    c, r = norm([x.clean for x in rows]), norm([x.retention for x in rows])
    return [(W_CLEAN * a + W_RET * b) / (W_CLEAN + W_RET) for a, b in zip(c, r)]


def pareto_flags(rows: List[Row]) -> List[bool]:
    pts = [(round(r.clean, 4), round(r.retention, 4)) for r in rows]
    flags = []
    for i, (c, t) in enumerate(pts):
        dominated = any(
            (c2 >= c and t2 >= t) and (c2 > c or t2 > t) for j, (c2, t2) in enumerate(pts) if j != i
        )
        flags.append(not dominated)
    return flags


def print_table(title, rows, levels, ql, base_label=None):
    J, P = scalarize(rows), pareto_flags(rows)
    print(f"\n== {title} ==")
    head = f"{'config':<34}{'clean':>8}" + "".join(f"{'n@' + format(l, 'g'):>8}" for l in levels)
    print(head + f"{'retent.':>9}{'J':>7}  flags")
    print(f"{'QL baseline (score_candidates)':<34}{ql:>8.4f}" + "".join(f"{ql:>8.4f}" for _ in levels)
          + f"{1.0:>9.4f}{'':>7}  (ignores the seed)")
    best_j = max(range(len(rows)), key=lambda i: J[i])
    for r, j, p, i in zip(rows, J, P, range(len(rows))):
        below = any(r.noisy[l] < ql - 1e-9 for l in levels)
        flags = ("#" if p else " ") + ("J" if i == best_j else " ") + ("!" if below else " ") \
            + ("<base" if r.label == base_label else "")
        print(f"{r.label:<34}{r.clean:>8.4f}" + "".join(f"{r.noisy[l]:>8.4f}" for l in levels)
              + f"{r.retention:>9.4f}{j:>7.3f}  {flags}")
    print("flags: # Pareto-optimal (clean vs retention) | J best weighted score | "
          "! some noisy score is below the QL baseline")


def print_paired(rows, ref, levels):
    """Paired per-query differences of each row against `ref` (clean and mean-over-levels noisy)."""
    print(f"   paired vs {ref.label!r}:   dclean (+-SE)      dnoisy-avg (+-SE)    "
          f"dretention")
    ref_n = ref.avg_noisy_q()
    for r in rows:
        if r.label == ref.label:
            continue
        dc, sc = paired_diff(r.clean_q, ref.clean_q)
        dn, sn = paired_diff(r.avg_noisy_q(), ref_n)
        sig = lambda d, s: "*" if abs(d) > s else " "
        print(f"   {r.label:<30}{dc:>+8.4f} +-{sc:.4f}{sig(dc, sc)}  {dn:>+8.4f} +-{sn:.4f}{sig(dn, sn)}"
              f"  {r.retention - ref.retention:>+8.4f}")
    print("   (* = difference larger than its paired standard error)")


def write_csv(path, tables, levels):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "label", "variant", "rm3_base", "lam", "n_terms", "gamma", "max_docs",
                    "select", "bg_weight", "rm_mu_scale", "clean"]
                   + [f"noisy_{l:g}" for l in levels] + ["retention", "J"])
        for title, rows in tables:
            for r, j in zip(rows, scalarize(rows)):
                c = r.cfg
                w.writerow([title, r.label, c.variant, c.rm3_base, c.lam, c.n_terms, c.gamma,
                            c.max_docs, c.select, c.bg_weight, r.mu_scale, f"{r.clean:.6f}"]
                           + [f"{r.noisy[l]:.6f}" for l in levels] + [f"{r.retention:.6f}", f"{j:.4f}"])
    print(f"[csv] wrote {path}")

# ----------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------
def base_cfg(args, **over):
    kw = dict(variant=args.variant, rm3_base=args.rm3_base, lam=args.lam, n_terms=args.n_terms,
              gamma=args.gamma, max_docs=args.max_docs, select=args.select, bg_weight=args.bg_weight)
    kw.update(over)
    return RMConfig(**kw)


def preset_lambda(ev, levels, args):
    tables, rows_by_base = [], {}
    lams = [round(0.1 * i, 1) for i in range(11)]
    rows = [
        ev.run(RMConfig(variant="rm1", n_terms=args.n_terms, bg_weight=args.bg_weight),
               args.rm_mu_scale, "RM1 (pure)"),
        ev.run(RMConfig(variant="rm2", n_terms=args.n_terms, bg_weight=args.bg_weight),
               args.rm_mu_scale, "RM2 (pure)"),
    ]
    for base in ("rm1", "rm2"):
        rr = [
            ev.run(RMConfig(variant="rm3", rm3_base=base, lam=l, n_terms=args.n_terms, gamma=args.gamma,
                            max_docs=args.max_docs, select=args.select, bg_weight=args.bg_weight),
                   args.rm_mu_scale, f"RM3[{base}] lam={l}")
            for l in lams
        ]
        rows_by_base[base] = rr
        rows += rr
    tables.append((f"lambda sweep (n_terms={args.n_terms}, gamma={args.gamma}, bg={args.bg_weight}, "
                   f"mu x{args.rm_mu_scale})", rows))

    ql = ev.ql()
    lam1 = rows_by_base["rm1"][-1].clean
    ok = abs(lam1 - ql) < 1e-9
    print(f"[sanity] RM3 lam=1 clean nDCG@10 = {lam1:.6f}, score_candidates() = {ql:.6f} -> "
          + ("OK" if ok else "MISMATCH: feedback is not reducing to Track A at lam=1"))
    return tables, rows_by_base, []


def preset_bg(ev, levels, args):
    lams = [float(x) for x in args.bg_lams.split(",")]
    bgs = [float(x) for x in args.bg_weights.split(",")]
    if 0.0 not in bgs:
        bgs = [0.0] + bgs
    tables, pairs = [], []
    for lam in lams:
        rows = [
            ev.run(base_cfg(args, variant="rm3", lam=lam, bg_weight=b), args.rm_mu_scale,
                   f"lam={lam} bg={b}" + (" (v1)" if b == 0.0 else ""))
            for b in bgs
        ]
        tables.append((f"pool-background sweep at lam={lam} (rm3/{args.rm3_base}, n_terms={args.n_terms}, "
                       f"gamma={args.gamma}, mu x{args.rm_mu_scale})", rows))
        pairs.append((rows, next(r for r in rows if r.cfg.bg_weight == 0.0)))
    orc = {b: ev.oracle(base_cfg(args, variant="rm3", lam=lams[0], bg_weight=b), args.rm_mu_scale)
           for b in (0.0, bgs[-1] if len(bgs) > 1 else 0.0)}
    print(f"[oracle seed] relevant-docs seed at lam={lams[0]}: "
          + ", ".join(f"bg={b}: {v:.4f}" for b, v in orc.items())
          + "   (the ceiling for this estimator with a perfect seed)")
    return tables, None, pairs


def preset_refine(ev, levels, args):
    base = base_cfg(args)
    mu0 = args.rm_mu_scale
    sweeps = [
        ("lam", [round(0.1 * i, 1) for i in range(1, 10)],
         lambda v: (dataclasses.replace(base, lam=v), mu0)),
        ("n_terms", [5, 10, 20, 30, 50, 100, None],
         lambda v: (dataclasses.replace(base, n_terms=v), mu0)),
        ("gamma", [0.0, 0.5, 1.0, 2.0, 4.0],
         lambda v: (dataclasses.replace(base, gamma=v), mu0)),
        ("max_docs", [None, 3, 5, 7],
         lambda v: (dataclasses.replace(base, max_docs=v), mu0)),
        ("select", ["prob", "kl"],
         lambda v: (dataclasses.replace(base, select=v), mu0)),
        ("bg_weight", [0.0, 0.1, 0.25, 0.5, 0.75, 0.9],
         lambda v: (dataclasses.replace(base, bg_weight=v), mu0)),
        ("rm_mu_scale", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 13.0],
         lambda v: (base, v)),
    ]
    tables = []
    for name, values, make in sweeps:
        if name == "gamma" and (base.variant == "rm2" or (base.variant == "rm3" and base.rm3_base == "rm2")):
            continue  # gamma only affects RM1-based estimates
        rows = []
        for v in values:
            cfg, mu = make(v)
            rows.append(ev.run(cfg, mu, f"{name}={'all' if v is None else v}"))
        tables.append((f"refine: {name}  (base: {args.variant}/{args.rm3_base} lam={args.lam} "
                       f"n_terms={args.n_terms} gamma={args.gamma} max_docs={args.max_docs} "
                       f"select={args.select} bg={args.bg_weight} mu x{mu0})", rows))
    return tables, None, []


# ----------------------------------------------------------------------------
def opt_int(s):
    return None if str(s).lower() in ("none", "all") else int(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=["lambda", "bg", "refine"], default="lambda")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--qrels", required=True)
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--levels", default="0.25,0.5,0.75", help="noise fractions to evaluate")
    ap.add_argument("--noise-seeds", type=int, default=3, help="independent noise draws per query and level")
    ap.add_argument("--noise-mode", choices=["uniform", "near"], default="uniform")
    ap.add_argument("--prf-depth", type=int, default=10, help="seed size (the harness uses 10)")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--plot", default=None, help="PNG path (lambda preset only; needs matplotlib)")
    # base configuration
    ap.add_argument("--variant", default="rm3", choices=["rm1", "rm2", "rm3"])
    ap.add_argument("--rm3-base", default="rm1", choices=["rm1", "rm2"])
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--n-terms", type=opt_int, default=30)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--max-docs", type=opt_int, default=None)
    ap.add_argument("--select", default="prob", choices=["prob", "kl"])
    ap.add_argument("--bg-weight", type=float, default=0.0, help="pool-background subtraction (0 = v1)")
    ap.add_argument("--rm-mu-scale", type=float, default=1.0, help="estimation mu = scale x avg doc length")
    # bg preset grids
    ap.add_argument("--bg-lams", default="0.3,0.5,0.7", help="lambdas to sweep in the bg preset")
    ap.add_argument("--bg-weights", default="0,0.25,0.5,0.75,0.9", help="bg_weight grid in the bg preset")
    args = ap.parse_args()

    levels = [float(x) for x in args.levels.split(",")]
    t0 = time.perf_counter()
    fb.prepare(args.corpus)
    install_memo()
    avgdl = fb._STATS.collection_length / max(1, len(fb._STATS.doc_ids))
    work = build_workload(args, levels)
    if not work:
        sys.exit("no queries with both candidates and qrels")
    ev = Evaluator(work, levels, avgdl)
    ql = ev.ql()
    print(f"queries: {len(work)}   seed size: {args.prf_depth}   noise: {args.noise_mode}, "
          f"{args.noise_seeds} draws/level   levels: {levels}   avg doc length: {avgdl:.1f}")
    print(f"prepare + workload: {time.perf_counter() - t0:.1f}s   QL baseline nDCG@10: {ql:.4f}")
    nonrel = sum(
        mean(1.0 if w.qrels.get(d, 0) > 0 else 0.0 for d in w.pool if d not in set(w.clean)) for w in work
    ) / len(work)
    print(f"pool precision outside the clean seed (chance that a swapped-in 'noise' doc is relevant): {nonrel:.3f}")

    preset = {"lambda": preset_lambda, "bg": preset_bg, "refine": preset_refine}[args.preset]
    tables, rows_by_base, pairs = preset(ev, levels, args)

    paired_by_title = {t: p for (t, _), p in zip(tables, pairs)} if pairs else {}
    for title, rows in tables:
        print_table(title, rows, levels, ql)
        if title in paired_by_title:
            r_rows, ref = paired_by_title[title]
            print_paired(r_rows, ref, levels)
    if args.preset == "bg":
        print("\nDecision rule for keeping the pool-background idea (set before seeing results):\n"
              "  keep a bg_weight > 0 only if, at the lambda you would actually use, clean is not worse\n"
              "  than v1 beyond its SE AND the noisy average improves by more than its SE, with no new\n"
              "  '!' flags; prefer a flat region of bg_weight over a single best value.")
    if args.csv:
        write_csv(args.csv, tables, levels)
    print(f"\ntotal: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()