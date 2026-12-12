import unittest

from methods.el2n.trimmed import make_selection, trimmed_random


class TrimmedRandomTests(unittest.TestCase):
    def test_budget_order_exclusion_and_reproducibility(self):
        train = list(range(30))
        ranked = [7, 3, 9, 1, 15, 12, 20, 11, 5, 8]
        result = trimmed_random(train, ranked, 42, 0.2)
        self.assertEqual(result[:8], ranked[2:])
        self.assertEqual(len(result), 10)
        self.assertEqual(len(set(result)), 10)
        self.assertTrue(set(result[8:]).isdisjoint(ranked))
        self.assertEqual(result, trimmed_random(train, ranked, 42, 0.2))
        self.assertNotEqual(result, trimmed_random(train, ranked, 43, 0.2))

    def test_invalid_inputs(self):
        for fraction in (0, 1, -0.1, float("nan"), 0.01):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                trimmed_random(range(10), [1, 2, 3, 4], 42, fraction)
        for train, ranked in (([1, 1, 2], [1, 2]), ([1, 2, 3], [1, 1]), ([1, 2], [1, 3])):
            with self.subTest(train=train, ranked=ranked), self.assertRaises(ValueError):
                trimmed_random(train, ranked, 42, 0.5)

    def test_report_keeps_reference_provenance_and_actual_counts(self):
        train = {"idx": list(range(20)), "label": [idx % 2 for idx in range(20)]}
        reference = {"split": "train", "train_size": 20, "k": 5, "fraction": 0.25,
                     "input_ids_sha256": "input-hash", "input_label_counts": {"0": 10, "1": 10},
                     "config": {"dataset": "sst2"}, "limit": None, "cohort_seed": None,
                     "selected_ids": [0, 1, 2, 3, 4], "score_s": 12.5}
        report = make_selection(train, reference, 42, 0.2, "reference-hash")
        self.assertEqual(report["selected_ids"][:4], [1, 2, 3, 4])
        self.assertEqual(report["removed_count"], 1)
        self.assertEqual(report["reference_sha256"], "reference-hash")
        self.assertEqual(report["reference_score_s"], 12.5)
        self.assertEqual(report["selected_label_counts"], {
            str(label): sum(idx % 2 == label for idx in report["selected_ids"])
            for label in (0, 1)
        })


if __name__ == "__main__":
    unittest.main()
