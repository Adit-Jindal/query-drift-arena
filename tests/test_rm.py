"""
tests/test_rm.py -- hand-checkable tests for submission/rm_utils.py.

Run from the repo root:   python -m unittest tests.test_rm -v

Worked example used throughout (mu = 0, i.e. maximum-likelihood document models,
so every number below can be verified on paper):

    D1 = {a:2, b:2}  (|D1| = 4)        D2 = {a:1, c:3}  (|D2| = 4)

Query [a]:   P(a|D1) = 1/2, P(a|D2) = 1/4  ->  P(D1|Q) = 2/3, P(D2|Q) = 1/3
RM1:   P(a|R) = 2/3*1/2 + 1/3*1/4 = 5/12
       P(b|R) = 2/3*1/2           = 1/3
       P(c|R) = 1/3*3/4           = 1/4

Query [a, b] under RM2 (derivation in test_rm2_two_term_query_hand):
       P(a|R) = 5/11,  P(b|R) = 6/11,  P(c|R) = 0
"""
import math
import unittest
from collections import Counter

from submission import rm_utils
from submission.rm_utils import RMConfig


class FakeStats:
    def __init__(self, docs):
        self._c = {d: Counter(c) for d, c in docs.items()}
        self.doc_lengths = {d: sum(c.values()) for d, c in self._c.items()}
        total = Counter()
        for c in self._c.values():
            total.update(c)
        self._total, self._n = total, sum(total.values())

    def doc_term_counts(self, d):
        return self._c[d]

    def collection_prob(self, t):
        return self._total.get(t, 0) / self._n


def stats_example():
    return FakeStats({"D1": {"a": 2, "b": 2}, "D2": {"a": 1, "c": 3}})


class Base(unittest.TestCase):
    def assertDist(self, got, want, places=9):
        for w, p in want.items():
            self.assertAlmostEqual(got.get(w, 0.0), p, places=places, msg=f"term {w!r}")
        for w in set(got) - set(want):
            self.assertAlmostEqual(got[w], 0.0, places=places, msg=f"unexpected mass on {w!r}")


class TestDocumentWeights(Base):
    def test_hand(self):
        post = rm_utils.doc_posteriors(["a"], ["D1", "D2"], stats_example(), mu=0.0)
        self.assertDist(post, {"D1": 2 / 3, "D2": 1 / 3})

    def test_gamma_zero_is_uniform(self):
        post = rm_utils.doc_posteriors(["a"], ["D1", "D2"], stats_example(), mu=0.0, gamma=0.0)
        self.assertDist(post, {"D1": 0.5, "D2": 0.5})

    def test_max_docs_keeps_best_matching(self):
        post = rm_utils.doc_posteriors(["a"], ["D1", "D2"], stats_example(), mu=0.0, max_docs=1)
        self.assertDist(post, {"D1": 1.0})

    def test_off_topic_seed_doc_is_downweighted(self):
        s = FakeStats({"on1": {"a": 3, "b": 1}, "on2": {"a": 2, "b": 2},
                       "off": {"x": 3, "y": 3, "a": 1}})
        post = rm_utils.doc_posteriors(["a"], ["on1", "on2", "off"], s, mu=2.0)
        self.assertLess(post["off"], min(post["on1"], post["on2"]))


class TestRM1RM2(Base):
    def test_rm1_hand(self):
        got = rm_utils.estimate_rm1(["a"], ["D1", "D2"], stats_example(), mu=0.0)
        self.assertDist(got, {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4})

    def test_rm2_equals_rm1_for_single_term_query(self):
        s = stats_example()
        self.assertDist(rm_utils.estimate_rm2(["a"], ["D1", "D2"], s, mu=0.0),
                        rm_utils.estimate_rm1(["a"], ["D1", "D2"], s, mu=0.0))

    def test_rm2_two_term_query_hand(self):
        # P(w) = mean of P(w|D): a .375, b .25, c .375.  P(D|w): a (2/3,1/3), b (1,0), c (0,1).
        # P(w,Q) = P(w) * prod_i sum_D P(q_i|D) P(D|w):
        #   a: .375 * (5/12) * (1/3) = .0520833     b: .25 * .5 * .25 = .0625
        #   c: 0 (P(b|.) has no mass under P(.|c)).  Normalise: 5/11, 6/11, 0.
        got = rm_utils.estimate_rm2(["a", "b"], ["D1", "D2"], stats_example(), mu=0.0)
        self.assertDist(got, {"a": 5 / 11, "b": 6 / 11, "c": 0.0})

    def test_relevance_models_are_distributions(self):
        s = stats_example()
        for q in (["a"], ["a", "b"], ["c", "a"]):
            for est in (rm_utils.estimate_rm1, rm_utils.estimate_rm2):
                got = est(q, ["D1", "D2"], s, 5.0)
                self.assertAlmostEqual(sum(got.values()), 1.0, places=9)
                self.assertTrue(all(p >= 0 for p in got.values()))


class TestRM3(Base):
    def test_interpolation_hand(self):
        r = {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4}
        got = rm_utils.interpolate_with_query_model(r, {"a": 1.0}, lam=0.4)
        self.assertDist(got, {"a": 0.65, "b": 0.2, "c": 0.15})

    def test_truncation_hand(self):
        r = {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4}
        self.assertDist(rm_utils.top_terms(r, 2), {"a": 5 / 9, "b": 4 / 9})

    def test_rm3_over_rm1(self):
        cfg = RMConfig(variant="rm3", rm3_base="rm1", lam=0.4, n_terms=None)
        got = rm_utils.build_model(["a"], ["D1", "D2"], stats_example(), 0.0, cfg)
        self.assertDist(got, {"a": 0.65, "b": 0.2, "c": 0.15})

    def test_rm3_over_rm2(self):
        # query [a, b]: query model (1/2, 1/2); RM2 = (5/11, 6/11); lam = 1/2
        cfg = RMConfig(variant="rm3", rm3_base="rm2", lam=0.5, n_terms=None)
        got = rm_utils.build_model(["a", "b"], ["D1", "D2"], stats_example(), 0.0, cfg)
        self.assertDist(got, {"a": 0.25 + 0.5 * 5 / 11, "b": 0.25 + 0.5 * 6 / 11})

    def test_lam_one_ignores_seed(self):
        cfg = RMConfig(variant="rm3", lam=1.0)
        got = rm_utils.build_model(["a"], ["D1", "D2"], stats_example(), 0.0, cfg)
        self.assertDist(got, {"a": 1.0})


class TestVariants(Base):
    def test_pure_rm1_and_rm2_have_no_query_interpolation(self):
        s = stats_example()
        got1 = rm_utils.build_model(["a"], ["D1", "D2"], s, 0.0, RMConfig(variant="rm1", n_terms=None))
        self.assertDist(got1, {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4})
        got2 = rm_utils.build_model(["a", "b"], ["D1", "D2"], s, 0.0, RMConfig(variant="rm2", n_terms=None))
        self.assertDist(got2, {"a": 5 / 11, "b": 6 / 11})

    def test_config_validation(self):
        for bad in (dict(variant="rm4"), dict(rm3_base="rm3"), dict(lam=1.5), dict(lam=-0.1),
                    dict(n_terms=0), dict(gamma=-1), dict(max_docs=0), dict(select="x")):
            with self.assertRaises(ValueError, msg=str(bad)):
                RMConfig(**bad)


class TestRobustness(Base):
    def test_seed_order_and_duplicates_do_not_matter(self):
        s = stats_example()
        cfg = RMConfig(n_terms=10)
        a = rm_utils.build_model(["a"], rm_utils.clean_seed(["D1", "D2"], s), s, 3.0, cfg)
        b = rm_utils.build_model(["a"], rm_utils.clean_seed(["D2", "D1", "D1", "nope"], s), s, 3.0, cfg)
        self.assertDist(a, b)

    def test_clean_seed_drops_unknown_and_duplicates(self):
        self.assertEqual(rm_utils.clean_seed(["zzz", "D1", "D1", "D2"], stats_example()), ["D1", "D2"])

    def test_empty_seed_falls_back_to_query_model(self):
        got = rm_utils.build_model(["a", "a", "b"], [], stats_example(), 1.0, RMConfig())
        self.assertDist(got, {"a": 2 / 3, "b": 1 / 3})


class TestRanking(Base):
    def _logprob(self, s, mu):
        def f(d, w):
            p = (s.doc_term_counts(d).get(w, 0) + mu * s.collection_prob(w)) / (s.doc_lengths[d] + mu)
            return math.log(p)
        return f

    def test_lam_one_reproduces_query_likelihood_order(self):
        s = FakeStats({"d1": {"a": 3, "b": 1}, "d2": {"a": 1, "b": 3}, "d3": {"a": 2, "c": 2},
                       "d4": {"b": 2, "c": 2}})
        mu, query = 2.0, ["a", "a", "b"]
        lp = self._logprob(s, mu)
        pool = ["d1", "d2", "d3", "d4"]
        ql = sorted(pool, key=lambda d: -sum(lp(d, t) for t in query))
        model = rm_utils.build_model(query, ["d1", "d3"], s, mu, RMConfig(variant="rm3", lam=1.0))
        got = [d for d, _ in rm_utils.rank_by_cross_entropy(model, pool, 4, lp)]
        self.assertEqual(got, ql)

    def test_only_candidates_no_duplicates_respects_k(self):
        s = FakeStats({"D1": {"a": 2, "b": 2}, "D2": {"a": 1, "c": 3}, "D3": {"b": 4}})
        model = rm_utils.build_model(["a"], ["D1", "D2"], s, 1.0, RMConfig())
        lp = self._logprob(s, 1.0)
        out = rm_utils.rank_by_cross_entropy(model, ["D3", "D1", "D3"], 10, lp)
        ids = [d for d, _ in out]
        self.assertEqual(sorted(ids), ["D1", "D3"])
        self.assertEqual(len(rm_utils.rank_by_cross_entropy(model, ["D1", "D2", "D3"], 2, lp)), 2)


if __name__ == "__main__":
    unittest.main()