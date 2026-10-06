"""
tests/test_rm.py -- hand-checkable tests for submission/rm.py.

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

Pool-background subtraction, pool = {D1, D2}, mu = 0:  P_pool = (a .375, b .25, c .375).
With pi = 1/2 and the RM1 model above:  (5/12 - 3/16, 1/3 - 1/8, 1/4 - 3/16) = (11, 10, 3)/48,
normalised to (11/24, 5/12, 1/8).
"""
import math
import unittest
from collections import Counter

from submission import rm
from submission.rm import RMConfig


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
        post = rm.doc_posteriors(["a"], ["D1", "D2"], stats_example(), mu=0.0)
        self.assertDist(post, {"D1": 2 / 3, "D2": 1 / 3})

    def test_gamma_zero_is_uniform(self):
        post = rm.doc_posteriors(["a"], ["D1", "D2"], stats_example(), mu=0.0, gamma=0.0)
        self.assertDist(post, {"D1": 0.5, "D2": 0.5})

    def test_max_docs_keeps_best_matching(self):
        post = rm.doc_posteriors(["a"], ["D1", "D2"], stats_example(), mu=0.0, max_docs=1)
        self.assertDist(post, {"D1": 1.0})

    def test_off_topic_seed_doc_is_downweighted(self):
        s = FakeStats({"on1": {"a": 3, "b": 1}, "on2": {"a": 2, "b": 2},
                       "off": {"x": 3, "y": 3, "a": 1}})
        post = rm.doc_posteriors(["a"], ["on1", "on2", "off"], s, mu=2.0)
        self.assertLess(post["off"], min(post["on1"], post["on2"]))


class TestRM1RM2(Base):
    def test_rm1_hand(self):
        got = rm.estimate_rm1(["a"], ["D1", "D2"], stats_example(), mu=0.0)
        self.assertDist(got, {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4})

    def test_rm2_equals_rm1_for_single_term_query(self):
        s = stats_example()
        self.assertDist(rm.estimate_rm2(["a"], ["D1", "D2"], s, mu=0.0),
                        rm.estimate_rm1(["a"], ["D1", "D2"], s, mu=0.0))

    def test_rm2_two_term_query_hand(self):
        # P(w) = mean of P(w|D): a .375, b .25, c .375.  P(D|w): a (2/3,1/3), b (1,0), c (0,1).
        # P(w,Q) = P(w) * prod_i sum_D P(q_i|D) P(D|w):
        #   a: .375 * (5/12) * (1/3) = .0520833     b: .25 * .5 * .25 = .0625
        #   c: 0 (P(b|.) has no mass under P(.|c)).  Normalise: 5/11, 6/11, 0.
        got = rm.estimate_rm2(["a", "b"], ["D1", "D2"], stats_example(), mu=0.0)
        self.assertDist(got, {"a": 5 / 11, "b": 6 / 11, "c": 0.0})

    def test_relevance_models_are_distributions(self):
        s = stats_example()
        for q in (["a"], ["a", "b"], ["c", "a"]):
            for est in (rm.estimate_rm1, rm.estimate_rm2):
                got = est(q, ["D1", "D2"], s, 5.0)
                self.assertAlmostEqual(sum(got.values()), 1.0, places=9)
                self.assertTrue(all(p >= 0 for p in got.values()))


class TestRM3(Base):
    def test_interpolation_hand(self):
        r = {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4}
        got = rm.interpolate_with_query_model(r, {"a": 1.0}, lam=0.4)
        self.assertDist(got, {"a": 0.65, "b": 0.2, "c": 0.15})

    def test_truncation_hand(self):
        r = {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4}
        self.assertDist(rm.top_terms(r, 2), {"a": 5 / 9, "b": 4 / 9})

    def test_rm3_over_rm1(self):
        cfg = RMConfig(variant="rm3", rm3_base="rm1", lam=0.4, n_terms=None)
        got = rm.build_model(["a"], ["D1", "D2"], stats_example(), 0.0, cfg)
        self.assertDist(got, {"a": 0.65, "b": 0.2, "c": 0.15})

    def test_rm3_over_rm2(self):
        # query [a, b]: query model (1/2, 1/2); RM2 = (5/11, 6/11); lam = 1/2
        cfg = RMConfig(variant="rm3", rm3_base="rm2", lam=0.5, n_terms=None)
        got = rm.build_model(["a", "b"], ["D1", "D2"], stats_example(), 0.0, cfg)
        self.assertDist(got, {"a": 0.25 + 0.5 * 5 / 11, "b": 0.25 + 0.5 * 6 / 11})

    def test_lam_one_ignores_seed(self):
        cfg = RMConfig(variant="rm3", lam=1.0)
        got = rm.build_model(["a"], ["D1", "D2"], stats_example(), 0.0, cfg)
        self.assertDist(got, {"a": 1.0})


class TestVariants(Base):
    def test_pure_rm1_and_rm2_have_no_query_interpolation(self):
        s = stats_example()
        got1 = rm.build_model(["a"], ["D1", "D2"], s, 0.0, RMConfig(variant="rm1", n_terms=None))
        self.assertDist(got1, {"a": 5 / 12, "b": 1 / 3, "c": 1 / 4})
        got2 = rm.build_model(["a", "b"], ["D1", "D2"], s, 0.0, RMConfig(variant="rm2", n_terms=None))
        self.assertDist(got2, {"a": 5 / 11, "b": 6 / 11})

    def test_config_validation(self):
        for bad in (dict(variant="rm4"), dict(rm3_base="rm3"), dict(lam=1.5), dict(lam=-0.1),
                    dict(n_terms=0), dict(gamma=-1), dict(max_docs=0), dict(select="x"),
                    dict(bg_weight=1.0), dict(bg_weight=-0.1)):
            with self.assertRaises(ValueError, msg=str(bad)):
                RMConfig(**bad)


class TestPoolBackground(Base):
    def test_zero_weight_is_textbook(self):
        s = stats_example()
        a = rm.build_model(["a"], ["D1", "D2"], s, 0.0, RMConfig(variant="rm1", n_terms=None))
        b = rm.build_model(["a"], ["D1", "D2"], s, 0.0, RMConfig(variant="rm1", n_terms=None, bg_weight=0.0),
                           pool_ids=["D1", "D2"])
        self.assertDist(a, b)

    def test_pool_background_hand(self):
        part, coef, n = rm.pool_background(["D1", "D2"], stats_example(), mu=0.0)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(coef, 0.0)
        self.assertAlmostEqual(part["a"] / n, 0.375)
        self.assertAlmostEqual(part["b"] / n, 0.25)
        self.assertAlmostEqual(part["c"] / n, 0.375)

    def test_subtraction_hand(self):
        cfg = RMConfig(variant="rm1", n_terms=None, bg_weight=0.5)
        got = rm.build_model(["a"], ["D1", "D2"], stats_example(), 0.0, cfg, pool_ids=["D1", "D2"])
        self.assertDist(got, {"a": 11 / 24, "b": 5 / 12, "c": 1 / 8})

    def test_pool_background_matches_average_document_model(self):
        s = FakeStats({"D1": {"a": 2, "b": 2}, "D2": {"a": 1, "c": 3}, "D3": {"b": 1, "c": 1}})
        mu, pool = 3.0, ["D1", "D2", "D3"]
        part, coef, n = rm.pool_background(pool, s, mu)
        for w in ("a", "b", "c"):
            direct = sum((s.doc_term_counts(d).get(w, 0) + mu * s.collection_prob(w))
                         / (s.doc_lengths[d] + mu) for d in pool) / n
            self.assertAlmostEqual((part.get(w, 0.0) + coef * s.collection_prob(w)) / n, direct, places=12)

    def test_terms_absent_from_the_pool_are_dropped(self):
        s = FakeStats({"D1": {"a": 2, "b": 2}, "D2": {"a": 1, "c": 3}, "D3": {"a": 1, "z": 4}})
        cfg = RMConfig(variant="rm1", n_terms=None, bg_weight=0.3)
        got = rm.build_model(["a"], ["D1", "D3"], s, 1.0, cfg, pool_ids=["D1", "D2"])
        self.assertNotIn("z", got)

    def test_no_surviving_terms_falls_back_to_query_model(self):
        # every term of the seed doc (including the query term q) is absent from the pool
        s = FakeStats({"D1": {"a": 2, "b": 2}, "D2": {"a": 1, "c": 3}, "D3": {"q": 3, "z": 2}})
        cfg = RMConfig(variant="rm3", lam=0.5, n_terms=None, bg_weight=0.5)
        got = rm.build_model(["q"], ["D3"], s, 1.0, cfg, pool_ids=["D1", "D2"])
        self.assertDist(got, {"q": 1.0})

    def test_reduces_mass_on_noise_topic_terms(self):
        docs = {"T1": {"a": 3, "b": 3, "c": 2}, "T2": {"a": 2, "b": 2, "c": 1, "d": 1},
                "T3": {"a": 2, "b": 3, "c": 3},
                "N1": {"a": 1, "x": 4, "y": 4, "z": 1}, "N2": {"a": 1, "x": 3, "y": 3, "w": 3},
                "REL": {"a": 2, "b": 2, "c": 2, "d": 1}, "OFF": {"a": 1, "x": 3, "y": 3, "w": 1},
                "MISC": {"a": 1, "e": 4, "f": 4}}
        s, pool, noisy_seed = FakeStats(docs), list(docs), ["T1", "T2", "N1"]  # one of three is noise

        def noise_mass(bg):
            cfg = RMConfig(variant="rm1", n_terms=None, bg_weight=bg)
            m = rm.build_model(["a"], noisy_seed, s, 0.0, cfg, pool_ids=pool)
            return sum(m.get(w, 0.0) for w in ("x", "y", "z", "w"))

        self.assertLess(noise_mass(0.25), noise_mass(0.0))
        self.assertLess(noise_mass(0.5), noise_mass(0.25))


class TestRobustness(Base):
    def test_seed_order_and_duplicates_do_not_matter(self):
        s = stats_example()
        cfg = RMConfig(n_terms=10)
        a = rm.build_model(["a"], rm.clean_seed(["D1", "D2"], s), s, 3.0, cfg)
        b = rm.build_model(["a"], rm.clean_seed(["D2", "D1", "D1", "nope"], s), s, 3.0, cfg)
        self.assertDist(a, b)

    def test_clean_seed_drops_unknown_and_duplicates(self):
        self.assertEqual(rm.clean_seed(["zzz", "D1", "D1", "D2"], stats_example()), ["D1", "D2"])

    def test_empty_seed_falls_back_to_query_model(self):
        got = rm.build_model(["a", "a", "b"], [], stats_example(), 1.0, RMConfig())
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
        model = rm.build_model(query, ["d1", "d3"], s, mu, RMConfig(variant="rm3", lam=1.0))
        got = [d for d, _ in rm.rank_by_cross_entropy(model, pool, 4, lp)]
        self.assertEqual(got, ql)

    def test_only_candidates_no_duplicates_respects_k(self):
        s = FakeStats({"D1": {"a": 2, "b": 2}, "D2": {"a": 1, "c": 3}, "D3": {"b": 4}})
        model = rm.build_model(["a"], ["D1", "D2"], s, 1.0, RMConfig())
        lp = self._logprob(s, 1.0)
        out = rm.rank_by_cross_entropy(model, ["D3", "D1", "D3"], 10, lp)
        ids = [d for d, _ in out]
        self.assertEqual(sorted(ids), ["D1", "D3"])
        self.assertEqual(len(rm.rank_by_cross_entropy(model, ["D1", "D2", "D3"], 2, lp)), 2)


if __name__ == "__main__":
    unittest.main()