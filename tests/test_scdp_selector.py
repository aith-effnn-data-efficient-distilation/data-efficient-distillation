import json
import random
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from sklearn.feature_extraction.text import TfidfVectorizer
import torch

from methods.scdp_selector import _distances, sample, scores


CFG = dict(n_strata=100, eps=1e-5, max_iter=1000, upper_factor=1.0001)
TEXTS = ["red green blue", "red red blue", "green yellow", "black white", "red green", ""]


def dense_reference(texts, eps=1e-5):
    matrix = TfidfVectorizer().fit_transform(texts).toarray()
    center = matrix.mean(axis=0)
    for _ in range(1000):
        distance = cdist(matrix, [center]).ravel()
        nonzero = distance != 0
        zeros = len(matrix) - nonzero.sum()
        if zeros == len(matrix):
            return distance
        inverse = 1 / distance[nonzero]
        target = np.sum((inverse / inverse.sum())[:, None] * matrix[nonzero], axis=0)
        if zeros:
            residual = np.linalg.norm((target - center) * inverse.sum())
            ratio = 0 if residual == 0 else zeros / residual
            target = max(0, 1 - ratio) * target + min(1, ratio) * center
        if np.linalg.norm(center - target) < eps:
            return cdist(matrix, [target]).ravel()
        center = target
    raise AssertionError("Dense fixture failed to converge")


def sampling_reference(values, budget, seed, cfg):
    # Literal equal-width masks and allocation from official coreset.py, with
    # stable ascending ties and an isolated generator instead of the global RNG.
    values = torch.tensor(values, dtype=torch.float64)
    low, high = values.min(), values.max() * cfg["upper_factor"]
    step = (high - low) / cfg["n_strata"]
    pools = [torch.arange(len(values))[(values >= low + i * step)
             & (values < low + (i + 1) * step)] for i in range(cfg["n_strata"])]
    counts = torch.tensor([len(pool) for pool in pools])
    order = torch.argsort(counts, stable=True)
    quotas = [0] * len(counts)
    for i, group in enumerate(order.tolist()):
        quotas[group] = min(counts[group].item(), budget // (len(counts) - i))
        budget -= quotas[group]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected = []
    for pool, quota in zip(pools, quotas):
        selected.extend(pool[torch.randperm(len(pool), generator=generator)][:quota].tolist())
    return selected, counts.tolist(), quotas


class SCDPSelectorTests(unittest.TestCase):
    def test_sparse_distances_match_dense_reference(self):
        expected = dense_reference(TEXTS)
        with patch.object(csr_matrix, "toarray", side_effect=AssertionError("dense conversion")), \
                patch.object(csr_matrix, "todense", side_effect=AssertionError("dense conversion")):
            actual, details = scores(TEXTS, CFG)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, (len(TEXTS),))
        self.assertTrue(details["converged"])
        self.assertEqual(details["n_features"], 6)
        json.dumps(details, allow_nan=False)

    def test_degenerate_texts_and_near_zero_distance(self):
        for texts in (["same words"], ["same words"] * 8, ["", "", "some words"]):
            actual, details = scores(texts, CFG)
            np.testing.assert_allclose(actual, dense_reference(texts), atol=1e-10)
            self.assertTrue(details["converged"])
        matrix = csr_matrix([[0.6, 0.8], [0.6, 0.8 + 1e-12], [0, 0]])
        center = np.array([0.6, 0.8])
        norms = np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
        actual = _distances(matrix, center, norms)
        np.testing.assert_allclose(actual, np.linalg.norm(matrix.toarray() - center, axis=1), atol=1e-20)
        self.assertEqual(actual[0], 0)

    def test_iteration_cap_and_invalid_inputs(self):
        _, details = scores(TEXTS, dict(CFG, max_iter=1))
        self.assertFalse(details["converged"])
        self.assertEqual(details["iterations"], 1)
        for texts in ([], ["", "a !"], [None]):
            with self.subTest(texts=texts), self.assertRaises(ValueError):
                scores(texts, CFG)
        for change in (dict(eps=0), dict(eps=float("nan")), dict(max_iter=0),
                       dict(n_strata=0), dict(n_strata=1.5), dict(upper_factor=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                scores(TEXTS, dict(CFG, **change))

    def test_sampling_matches_official_reference_with_empty_bins_and_ties(self):
        fixtures = [([0] * 8 + [5] * 2 + [10, 11], 6, 3),
                    ([0, 1, 2, 3, 4, 5, 6], 3, 4),
                    ([0] * 10 + [1] * 3 + [3] * 2, 9, 100)]
        for values, budget, strata in fixtures:
            cfg = dict(CFG, n_strata=strata)
            expected, counts, quotas = sampling_reference(values, budget, 42, cfg)
            selected, details = sample(values, budget, 42, cfg)
            self.assertEqual(selected, expected)
            self.assertEqual(details["counts"], counts)
            self.assertEqual(details["quotas"], quotas)
            self.assertEqual(len(set(selected)), budget)
            json.dumps(details, allow_nan=False)
        # Smallest-capacity allocation includes the two small strata in full.
        self.assertEqual(sample(fixtures[0][0], 6, 42, dict(CFG, n_strata=3))[1]["quotas"], [2, 2, 2])

    def test_boundaries_degenerate_full_and_zero_budgets(self):
        for values in ([], [0] * 20, [2] * 20, [0, 0.250025, 0.50005, 0.750075, 1]):
            for budget in range(len(values) + 1):
                selected, details = sample(values, budget, 7, dict(CFG, n_strata=4))
                self.assertEqual(len(set(selected)), budget)
                self.assertEqual(sum(details["counts"]), len(values))
                self.assertEqual(sum(details["quotas"]), budget)
                self.assertEqual(len(details["counts"]), 4)
                self.assertTrue(all(0 <= i < len(values) for i in selected))
        _, details = sample([0] * 20, 7, 7, CFG)
        self.assertEqual(details["counts"], [20] + [0] * 99)
        self.assertEqual(details["quotas"], [7] + [0] * 99)
        for values, budget in (([-1], 1), ([float("nan")], 1), ([[1]], 1), ([1], 2), ([1], -1), ([1], 0.5)):
            with self.subTest(values=values, budget=budget), self.assertRaises(ValueError):
                sample(values, budget, 42, CFG)

    def test_zero_rows_come_from_features_not_zero_distance(self):
        cfg = dict(CFG, n_strata=4, zero_policy="separate")
        values, diagnostics = scores(["red", "!!", "green", "a", "yellow", "green red"], cfg)
        zeros = diagnostics["zero_rows"]
        self.assertEqual(zeros, [1, 3])
        self.assertTrue((values[zeros] > 0).all())
        # The first bin contains only those two IDs, even when their distances
        # coincide with the distances of nonzero rows.
        ids, info = sample([0.1, 0.1, 0.4, 0.1, 0.5, 0.8], 6, 44, cfg, zero_rows=zeros)
        self.assertEqual(set(ids[:2]), set(zeros))
        self.assertEqual(info["min_distance"], 0.1)
        self.assertEqual(info["counts"], [2, 1, 2, 1])
        selected, info = sample([0.1, 0.9, 0.91, 0.92, 0.93], 4, 44, cfg, zero_rows=[0])
        self.assertEqual(info["min_distance"], 0.9)
        self.assertEqual(info["counts"], [1, 2, 1, 1])
        self.assertEqual(info["quotas"], [1, 1, 1, 1])
        self.assertIn(0, selected)

    def test_zero_policy_fallback_and_invalid_masks(self):
        cfg = dict(CFG, zero_policy="separate")
        values = [0.1, 0.2, 0.2, 0.9]
        self.assertEqual(sample(values, 3, 42, cfg, zero_rows=[]), sample(values, 3, 42, CFG))
        for invalid in (None, [0, 0], [-1], [4], [False], [2, 1]):
            with self.assertRaises(ValueError):
                sample(values, 3, 42, cfg, zero_rows=invalid)
        with self.assertRaises(ValueError):
            sample(values, 2, 42, dict(cfg, n_strata=1), zero_rows=[1])

    def test_reproducible_and_isolated_randomness(self):
        random.seed(912)
        np.random.seed(912)
        torch.manual_seed(912)
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()
        first = sample([0] * 100, 20, 42, CFG)
        scores(TEXTS, CFG)
        self.assertEqual(first, sample([0] * 100, 20, 42, CFG))
        self.assertNotEqual(first[0], sample([0] * 100, 20, 43, CFG)[0])
        self.assertEqual(python_state, random.getstate())
        current = np.random.get_state()
        self.assertEqual(numpy_state[0], current[0])
        np.testing.assert_array_equal(numpy_state[1], current[1])
        self.assertEqual(numpy_state[2:], current[2:])
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
