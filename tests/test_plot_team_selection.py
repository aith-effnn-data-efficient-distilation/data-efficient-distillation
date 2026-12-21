"""Coverage and units for the stored full-model chart observations."""

import csv
import io
import unittest
from statistics import mean
from unittest.mock import Mock

from scripts.plot_team_selection import RESULTS, full_modernbert_points


class FullModernbertPointsTest(unittest.TestCase):
    def setUp(self):
        with (RESULTS / "report/pairs.csv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            self.fields = reader.fieldnames
            self.rows = list(reader)

    def points(self, rows):
        data = io.StringIO()
        writer = csv.DictWriter(data, fieldnames=self.fields)
        writer.writeheader()
        writer.writerows(rows)
        path = Mock()
        path.open.return_value = io.StringIO(data.getvalue())
        return full_modernbert_points(path)

    def test_stored_means_units_and_forgetting_epoch(self):
        points = full_modernbert_points()
        self.assertEqual(points[0][4], (5,))
        self.assertAlmostEqual(points[0][3][0], -3.2110091743119256)
        for point, method in zip(points, ("forgetting", "semdedup", "gradmatch-unweighted")):
            for epoch, value in zip(point[4], point[3]):
                deltas = [float(row["delta_acc"]) for row in self.rows
                          if (row["series"], row["method"], row["effect"], row["control"],
                              int(row["epoch"]))
                          == ("main-full", method, "selection", "random", epoch)]
                self.assertAlmostEqual(value, mean(deltas))

    def test_coverage_missing_duplicate_and_extra_seed_are_rejected(self):
        selected = next(row for row in self.rows if row["method"] == "semdedup"
                        and row["series"] == "main-full")
        with self.assertRaisesRegex(ValueError, "coverage.*semdedup"):
            self.points([row for row in self.rows if row is not selected])
        with self.assertRaisesRegex(ValueError, "Duplicate.*semdedup"):
            self.points([*self.rows, selected])
        with self.assertRaisesRegex(ValueError, "coverage.*semdedup"):
            self.points([*self.rows, dict(selected, seed="47")])

    def test_filters_exclude_other_protocols_effects_and_controls(self):
        selected = next(row for row in self.rows if row["method"] == "semdedup"
                        and row["series"] == "main-full")
        ignored = [dict(selected, **{field: "other"}, delta_acc="1000")
                   for field in ("series", "effect", "control")]
        self.assertEqual(self.points([*self.rows, *ignored]), full_modernbert_points())


if __name__ == "__main__":
    unittest.main()
