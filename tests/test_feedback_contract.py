"""
tests/test_feedback_contract.py -- checks the rules the assignment enforces on
submission/feedback.py, on the toy dataset (skipped if data/toy is absent).

Run from the repo root:   python -m unittest tests.test_feedback_contract -v
"""
import dataclasses
import os
import unittest

from harness.candidates_io import read_candidates
from harness.trec_io import read_queries
import submission.feedback as fb
from submission.rm_utils import RMConfig

TOY = "data/toy"
CORPUS = os.path.join(TOY, "corpus.jsonl")
QUERIES = os.path.join(TOY, "queries_dev.tsv")
CANDS = os.path.join(TOY, "candidates_dev.jsonl")


@unittest.skipUnless(all(os.path.exists(p) for p in (CORPUS, QUERIES, CANDS)), "toy data not found")
class TestContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fb.prepare(CORPUS)
        cls.queries = read_queries(QUERIES)
        cands = read_candidates(CANDS)
        cls.items = [(q, text, [d for d, _ in cands[q]]) for q, text in cls.queries if q in cands]

    def check_list(self, res, pool, k):
        ids = [d for d, _ in res]
        self.assertLessEqual(len(ids), k)
        self.assertEqual(len(ids), len(set(ids)), "duplicate doc_id returned")
        self.assertTrue(set(ids) <= set(pool), "returned a doc_id outside the candidate pool")
        scores = [s for _, s in res]
        self.assertEqual(scores, sorted(scores, reverse=True), "not sorted best-first")

    def seed_for(self, text, pool, n=3):
        return [d for d, _ in fb.score_candidates(text, pool, n)]

    def test_score_candidates_contract(self):
        for _q, text, pool in self.items:
            self.check_list(fb.score_candidates(text, pool, 10), pool, 10)

    def test_feedback_contract_clean_and_odd_seeds(self):
        for _q, text, pool in self.items:
            for seed in (self.seed_for(text, pool), pool[-3:], [], ["no-such-doc"], pool[:2] + pool[:2]):
                self.check_list(fb.relevance_model_feedback(text, seed, pool, 10), pool, 10)

    def test_feedback_does_not_depend_on_prior_score_candidates_calls(self):
        first = {}
        for q, text, pool in self.items:
            first[q] = fb.relevance_model_feedback(text, pool[-3:], pool, 10)  # no score_candidates yet for this seed
        for _q, text, pool in self.items:
            fb.score_candidates(text, pool, 10)  # warm anything that might be cached
        for q, text, pool in self.items:
            self.assertEqual(first[q], fb.relevance_model_feedback(text, pool[-3:], pool, 10))

    def test_feedback_off_is_exactly_track_a(self):
        """Ids AND scores identical to score_candidates() whenever feedback does not apply."""
        off_cfg = RMConfig(variant="rm3", lam=1.0)
        for _q, text, pool in self.items:
            want = fb.score_candidates(text, pool, 10)
            seed = self.seed_for(text, pool)
            self.assertEqual(fb._rm_rerank(text, seed, pool, 10, off_cfg), want)          # lam = 1
            self.assertEqual(fb.relevance_model_feedback(text, [], pool, 10), want)       # empty seed
            self.assertEqual(fb.relevance_model_feedback(text, ["no-such-doc"], pool, 10), want)  # unusable seed
            full = fb.score_candidates(text, pool, len(pool))
            self.assertEqual(fb._rm_rerank(text, seed, pool, len(pool), off_cfg), full)

    def test_seed_actually_matters(self):
        cfg = RMConfig(variant="rm3", lam=0.2, n_terms=30)
        differs = 0
        for _q, text, pool in self.items:
            a = fb._rm_rerank(text, self.seed_for(text, pool, 3), pool, 10, cfg)
            b = fb._rm_rerank(text, pool[-3:], pool, 10, cfg)
            differs += [d for d, _ in a] != [d for d, _ in b]
        self.assertGreater(differs, 0, "feedback ignores its seed")

    def test_every_variant_runs(self):
        for variant in ("rm1", "rm2", "rm3"):
            for base in ("rm1", "rm2"):
                cfg = dataclasses.replace(fb.RM_CONFIG, variant=variant, rm3_base=base)
                for _q, text, pool in self.items:
                    self.check_list(fb._rm_rerank(text, self.seed_for(text, pool), pool, 10, cfg), pool, 10)


if __name__ == "__main__":
    unittest.main()