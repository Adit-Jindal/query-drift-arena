"""
analysis/tune_rm.py -- sweep relevance-model settings across clean and noisy
pseudo-relevant seeds (Tracks B and C), and produce the numbers/plot the report
needs.

Run from the repo root (reads the Track A constants already set in feedback.py):

    python -m analysis.tune_rm --preset lambda \
        --corpus data/.../corpus.jsonl --queries data/.../queries_dev.tsv \
        --qrels data/.../qrels_dev.txt --candidates data/.../candidates_dev.jsonl \
        --csv analysis/lambda.csv --plot analysis/lambda.png

    python -m analysis.tune_rm --preset refine --lam 0.4 --rm3-base rm1 ...

Presets
    lambda   pure RM1, pure RM2, and RM3 over both bases for lam = 0, 0.1 .. 1.0
             (lam = 1 must reproduce the Track A numbers: a built-in sanity check).
             This is the data behind the report's "nDCG@10 vs lambda" plot.
    refine   one-at-a-time sweeps around a base config: lam, n_terms, gamma,
             max_docs, select, and the estimation mu (--rm-mu-scale).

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

Noise: harness.noise_injection (public practice recipe) with
    --noise-mode uniform   replacement docs drawn uniformly from the candidate pool
    --noise-mode near      drawn only from ranks PRF_DEPTH+1 .. 3*PRF_DEPTH of the
                           pool under score_candidates(): "plausible but wrong"
                           contamination, harder than uniform.

Speed: relevance-model estimates are memoised per (query, seed, estimator,
gamma, max_docs, mu), so sweeping lam / n_terms / select reuses them. The run
still pays one prepare() corpus pass up front.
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
# Memoise the expensive part (relevance-model estimation)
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


# ----------------------------------------------------------------------------
# Workload: pools, qrels, clean and noisy seeds, built once
# ----------------------------------------------------------------------------
@dataclasses.dataclass
class QueryWork:
    qid: str
    text: str
    pool: List[str]
    qrels: Dict[str, int]
    clean: List[str]
    noisy: Dict[float, List[List[str]]]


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
        work.append(QueryWork(qid, text, pool, qrels[qid], clean, noisy))
    return work


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


@dataclasses.dataclass
class Row:
    label: str
    cfg: RMConfig
    mu_scale: float
    clean: float
    noisy: Dict[float, float]
    retention: float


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
            clean = mean(self._ndcg(w, w.clean, cfg, mu) for w in self.work)
            noisy = {
                lvl: mean(mean(self._ndcg(w, s, cfg, mu) for s in w.noisy[lvl]) for w in self.work)
                for lvl in self.levels
            }
            ret = 0.0
            if clean > 0 and noisy:
                ret = max(0.0, min(1.0, mean(noisy.values()) / clean))
            self._memo[key] = Row(label, cfg, mu_scale, clean, noisy, ret)
        r = self._memo[key]
        return dataclasses.replace(r, label=label)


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
        flags = ("#" if p else " ") + ("J" if i == best_j else " ") + ("<base" if r.label == base_label else "")
        print(f"{r.label:<34}{r.clean:>8.4f}" + "".join(f"{r.noisy[l]:>8.4f}" for l in levels)
              + f"{r.retention:>9.4f}{j:>7.3f}  {flags}")
    print("flags: # = Pareto-optimal (clean vs retention), J = best by the weighted score")


def write_csv(path, tables, levels):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "label", "variant", "rm3_base", "lam", "n_terms", "gamma", "max_docs",
                    "select", "rm_mu_scale", "clean"] + [f"noisy_{l:g}" for l in levels] + ["retention", "J"])
        for title, rows in tables:
            for r, j in zip(rows, scalarize(rows)):
                c = r.cfg
                w.writerow([title, r.label, c.variant, c.rm3_base, c.lam, c.n_terms, c.gamma,
                            c.max_docs, c.select, r.mu_scale, f"{r.clean:.6f}"]
                           + [f"{r.noisy[l]:.6f}" for l in levels] + [f"{r.retention:.6f}", f"{j:.4f}"])
    print(f"[csv] wrote {path}")


def plot_lambda(rows_by_base, levels, ql, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot] matplotlib not installed; skipping (the CSV has the same data)")
        return
    hi = max(levels)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for base, rows in rows_by_base.items():
        lams = [r.cfg.lam for r in rows]
        a1.plot(lams, [r.clean for r in rows], marker="o", label=f"RM3[{base}] clean (0% noise)")
        a1.plot(lams, [r.noisy[hi] for r in rows], marker="s", ls="--", label=f"RM3[{base}] noise {hi:g}")
        a2.plot(lams, [r.retention for r in rows], marker="o", label=f"RM3[{base}]")
    a1.axhline(ql, color="gray", ls=":", label="QL baseline")
    a1.set_xlabel("lambda (weight on original query)"); a1.set_ylabel("nDCG@10"); a1.legend(fontsize=8)
    a1.set_title("nDCG@10 vs lambda")
    a2.set_xlabel("lambda"); a2.set_ylabel("retention"); a2.legend(fontsize=8)
    a2.set_title("Retention (mean noisy / clean)")
    fig.tight_layout(); fig.savefig(path, dpi=150)
    print(f"[plot] wrote {path}")


# ----------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------
def preset_lambda(ev, levels, args):
    tables, rows_by_base = [], {}
    lams = [round(0.1 * i, 1) for i in range(11)]
    rows = [
        ev.run(RMConfig(variant="rm1", n_terms=args.n_terms), args.rm_mu_scale, "RM1 (pure)"),
        ev.run(RMConfig(variant="rm2", n_terms=args.n_terms), args.rm_mu_scale, "RM2 (pure)"),
    ]
    for base in ("rm1", "rm2"):
        rr = [
            ev.run(RMConfig(variant="rm3", rm3_base=base, lam=l, n_terms=args.n_terms,
                            gamma=args.gamma, max_docs=args.max_docs, select=args.select),
                   args.rm_mu_scale, f"RM3[{base}] lam={l}")
            for l in lams
        ]
        rows_by_base[base] = rr
        rows += rr
    tables.append((f"lambda sweep (n_terms={args.n_terms}, gamma={args.gamma}, mu x{args.rm_mu_scale})", rows))

    # sanity: lam = 1 must reproduce Track A
    ql = ev.ql()
    lam1 = rows_by_base["rm1"][-1].clean
    ok = abs(lam1 - ql) < 1e-9
    print(f"[sanity] RM3 lam=1 clean nDCG@10 = {lam1:.6f}, score_candidates() = {ql:.6f} -> "
          + ("OK" if ok else "MISMATCH: feedback is not reducing to Track A at lam=1"))
    return tables, rows_by_base


def preset_refine(ev, levels, args):
    base = RMConfig(variant=args.variant, rm3_base=args.rm3_base, lam=args.lam, n_terms=args.n_terms,
                    gamma=args.gamma, max_docs=args.max_docs, select=args.select)
    mu0 = args.rm_mu_scale
    base_label = "base"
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
        cur = getattr(base, name, None) if name != "rm_mu_scale" else mu0
        tables.append((f"refine: {name}  (base: {args.variant}/{args.rm3_base} lam={args.lam} "
                       f"n_terms={args.n_terms} gamma={args.gamma} max_docs={args.max_docs} "
                       f"select={args.select} mu x{mu0})", rows))
    return tables


# ----------------------------------------------------------------------------
def opt_int(s):
    return None if str(s).lower() in ("none", "all") else int(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=["lambda", "refine"], default="lambda")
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
    # base configuration (used by refine; n_terms/gamma/max_docs/select/mu also by lambda)
    ap.add_argument("--variant", default="rm3", choices=["rm1", "rm2", "rm3"])
    ap.add_argument("--rm3-base", default="rm1", choices=["rm1", "rm2"])
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--n-terms", type=opt_int, default=30)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--max-docs", type=opt_int, default=None)
    ap.add_argument("--select", default="prob", choices=["prob", "kl"])
    ap.add_argument("--rm-mu-scale", type=float, default=1.0, help="estimation mu = scale x avg doc length")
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

    tables, rows_by_base = [], None
    if args.preset == "lambda":
        tables, rows_by_base = preset_lambda(ev, levels, args)
    else:
        tables = preset_refine(ev, levels, args)

    base_label = None
    for title, rows in tables:
        t1 = time.perf_counter()
        print_table(title, rows, levels, ql, base_label)
    if args.csv:
        write_csv(args.csv, tables, levels)
    if args.plot and rows_by_base:
        plot_lambda(rows_by_base, levels, ql, args.plot)
    print(f"\ntotal: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()