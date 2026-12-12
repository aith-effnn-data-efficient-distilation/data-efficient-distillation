import unittest
from collections import Counter

from methods.el2n.control import control_ids, make_control
from methods.el2n.run import input_ids_sha256


class ControlTest(unittest.TestCase):
    def test_same_added_ids_budget_and_removed_class_counts(self):
        ids = list(range(30))
        labels = [idx % 2 for idx in ids]
        ranked = list(range(10))
        hybrid = ranked[4:] + [20, 21, 22, 23]
        result, removed, added = control_ids(ids, labels, ranked, hybrid, 42)
        self.assertEqual(added, [20, 21, 22, 23])
        self.assertEqual(Counter(labels[i] for i in removed), Counter(labels[i] for i in ranked[:4]))
        self.assertEqual(len(result), 10)
        self.assertEqual(len(set(result)), 10)
        self.assertTrue(set(result) <= set(ids))
        self.assertEqual((result, removed, added), control_ids(ids, labels, ranked, hybrid, 42))
        self.assertNotEqual(removed, control_ids(ids, labels, ranked, hybrid, 43)[1])

    def test_rejects_invalid_hybrid(self):
        with self.assertRaises(ValueError):
            control_ids(range(10), [0, 1] * 5, [0, 1, 2, 3], [0, 2, 3, 8], 42)

    def test_provenance_and_class_counts(self):
        ids = list(range(20))
        labels = [i % 2 for i in ids]
        config = {"dataset": "d", "subset": "s", "dataset_revision": "r", "fraction": 0.5}
        base = {"seed": 42, "split": "train", "train_size": 20, "k": 10, "fraction": 0.5,
                "input_ids_sha256": input_ids_sha256(ids), "limit": None, "cohort_seed": None,
                "config": config}
        original = base | {"method": "el2n", "selected_ids": ids[:10], "score_s": 4.0}
        hybrid = base | {"method": "el2n-trimmed-random", "selected_ids": ids[2:10] + [10, 11],
                         "reference_sha256": "original", "removed_count": 2, "removed_fraction": 0.2,
                         "selected_label_counts": {"0": 5, "1": 5}}
        report = make_control({"idx": ids, "label": labels}, original, hybrid, 42, "original", "hybrid", config)
        self.assertEqual(report["added_ids"], [10, 11])
        self.assertEqual(report["hybrid_sha256"], "hybrid")
        self.assertEqual(report["selected_label_counts"], hybrid["selected_label_counts"])
        with self.assertRaises(ValueError):
            make_control({"idx": ids, "label": labels}, original, hybrid, 42, "wrong", "hybrid", config)


if __name__ == "__main__":
    unittest.main()
