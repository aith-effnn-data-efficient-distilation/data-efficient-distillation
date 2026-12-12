import unittest

import numpy as np

from methods.el2n.audit import input_hash, summarize


class AuditTest(unittest.TestCase):
    def test_composition_and_random_rule(self):
        rows = [
            {"idx": 10, "label": 0, "sentence": "bad movie"},
            {"idx": 20, "label": 1, "sentence": "bad movie"},
            {"idx": 30, "label": 1, "sentence": "a good film"},
        ]
        selected = np.random.default_rng(42).choice([10, 20, 30], size=2, replace=False).tolist()
        by_id = {row["idx"]: row for row in rows}
        counts = {str(label): sum(by_id[idx]["label"] == label for idx in selected)
                  for label in (0, 1)}
        counts = {label: count for label, count in counts.items() if count}
        report = {"method": "random", "seed": 42, "k": 2, "selected_ids": selected,
                  "selected_label_counts": counts, "input_label_counts": {"0": 1, "1": 2},
                  "input_ids_sha256": input_hash([10, 20, 30])}
        result = summarize(rows, report)
        self.assertTrue(result["matches_random_rule"])
        self.assertEqual(result["train"]["rows_with_text_in_both_classes"], 2)
        self.assertEqual(result["selected"]["at_most_3_words"], 2)
        report["input_ids_sha256"] = input_hash([30, 20, 10])
        with self.assertRaises(ValueError):
            summarize(rows, report)


if __name__ == "__main__":
    unittest.main()
