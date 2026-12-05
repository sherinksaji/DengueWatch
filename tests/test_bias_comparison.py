"""Checks for estate labels and the matched top-five validation comparison."""

import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
import unittest

import pandas as pd
from fairness import bias_audit
from fairness.compare_model_baseline import compute_comparison

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "fairness" / "results" / "model_audit"


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class EstateAndBaselineUnitTests(unittest.TestCase):
    def test_estate_parser_recognises_required_aliases(self):
        self.assertEqual(bias_audit.clean_estate("Mainly private"), "Mainly private")
        self.assertEqual(bias_audit.clean_estate("PRIVATE"), "Mainly private")
        self.assertEqual(bias_audit.clean_estate("Non-mature"), "Non-mature")
        with self.assertRaises(bias_audit.AuditError):
            bias_audit.clean_estate("not a category")

    def example(self):
        areas = list("ABCDEFG")
        target = pd.Timestamp("2019-01-07")
        x = pd.DataFrame(
            {
                "planning_area": areas,
                "target_week": [target] * 7,
                "y_true": [0, 0, 1, 0, 0, 0, 1],
                "y_pred": [1, 1, 1, 1, 1, 0, 0],
                "y_score": [0.2] * 7,
                "ura_region": ["East"] * 7,
                "burden_group": ["Low"] * 7,
                "hdb_estate_type": ["Mainly private"] * 7,
            }
        )
        h = pd.DataFrame(
            {
                "planning_area": areas,
                "week_start": [target - pd.Timedelta(days=7)] * 7,
                "n_localities": [0, 0, 2, 1, 0, 0, 0],
            }
        )
        return x, h

    def test_baseline_picks_five_with_alphabetical_tie_break_including_zero(self):
        x, h = self.example()
        rows, info = compute_comparison(x, h)
        chosen = set(rows.loc[rows.baseline_flag == 1, "planning_area"])
        self.assertEqual(chosen, {"A", "B", "C", "D", "E"})
        self.assertEqual(info["weeks_with_cutoff_ties"], 1)
        self.assertEqual(info["weeks_with_zero_cutoff"], 1)

    def test_missing_previous_week_is_not_treated_as_zero(self):
        x, h = self.example()
        with self.assertRaisesRegex(
            bias_audit.AuditError, "previous-week locality count"
        ):
            compute_comparison(x, h.iloc[:-1])


class SuppliedDataIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictions = read_rows(ROOT / "fairness" / "data" / "predictions_val.csv")
        cls.history = read_rows(ROOT / "fairness" / "data" / "area_week_sgcharts.csv")
        cls.groups = read_rows(ROOT / "fairness" / "data" / "area_groups.csv")
        cls.rows = read_rows(OUT / "comparison_rows.csv")
        cls.summary = read_rows(OUT / "comparison_table.csv")

    def test_provided_mapping_covers_35_areas_and_exact_nine_private(self):
        expected = {
            "TANGLIN",
            "RIVER VALLEY",
            "DOWNTOWN CORE",
            "SINGAPORE RIVER",
            "BUKIT TIMAH",
            "NOVENA",
            "CHANGI",
            "NEWTON",
            "ORCHARD",
        }
        self.assertEqual(len(self.groups), 35)
        self.assertEqual(len({r["planning_area"] for r in self.groups}), 35)
        self.assertEqual(
            {
                r["planning_area"]
                for r in self.groups
                if r["hdb_estate_type"] == "Mainly private"
            },
            expected,
        )
        self.assertFalse(any(not r["hdb_estate_type"] for r in self.groups))

    def test_each_input_row_and_flag_survives_and_baseline_matches_independent_sort(
        self,
    ):
        key = lambda r: (r["planning_area"], r["target_week"])
        predictions = {key(r): r for r in self.predictions}
        self.assertEqual(len(predictions), 1940)
        self.assertEqual(set(map(key, self.rows)), set(predictions))
        last = {
            (r["planning_area"], r["week_start"]): int(r["n_localities"])
            for r in self.history
            if r["n_localities"] != ""
        }
        by_week = defaultdict(list)
        for row in self.rows:
            old = predictions[key(row)]
            self.assertTrue("2018-01-01" <= row["target_week"] <= "2019-12-31")
            self.assertEqual(int(float(row["y_true"])), int(float(old["y_next"])))
            self.assertEqual(int(float(row["y_pred"])), int(old["flag"]))
            self.assertAlmostEqual(float(row["y_score"]), float(old["prob"]), places=12)
            previous = (
                date.fromisoformat(row["target_week"]) - timedelta(days=7)
            ).isoformat()
            self.assertEqual(
                int(float(row["previous_week_localities"])),
                last[(row["planning_area"], previous)],
            )
            by_week[row["target_week"]].append(row)
        self.assertEqual(len(by_week), 83)
        for week_rows in by_week.values():
            expected = {
                r["planning_area"]
                for r in sorted(
                    week_rows,
                    key=lambda r: (
                        -int(float(r["previous_week_localities"])),
                        r["planning_area"],
                    ),
                )[:5]
            }
            actual = {
                r["planning_area"] for r in week_rows if int(r["baseline_flag"]) == 1
            }
            self.assertEqual(actual, expected)
            self.assertEqual(sum(int(float(r["y_pred"])) for r in week_rows), 5)

    def test_reported_counts_and_group_flags(self):
        actual = [r for r in self.rows if int(float(r["y_true"])) == 1]
        self.assertEqual(len(actual), 102)
        self.assertEqual(sum(int(float(r["y_pred"])) for r in actual), 64)
        self.assertEqual(sum(int(r["baseline_flag"]) for r in actual), 58)
        self.assertEqual(
            sum(
                int(float(r["y_pred"])) == 0 and int(r["baseline_flag"]) == 0
                for r in actual
            ),
            28,
        )
        labels = {(r["dimension"], r["group"]): r for r in self.summary}
        ne = labels[("URA region", "North-East")]
        self.assertEqual(
            (
                ne["new_hotspots"],
                ne["model_caught"],
                ne["baseline_caught"],
                ne["both_missed"],
            ),
            ("11", "4", "4", "7"),
        )
        self.assertEqual(ne["more_than_10pp_below_overall"], "True")
        self.assertEqual(ne["fewer_than_20_hotspots"], "True")
        for dim in ["URA region", "Historical dengue burden", "Estate group"]:
            part = [r for r in self.summary if r["dimension"] == dim]
            self.assertEqual(sum(int(r["new_hotspots"]) for r in part), 102)
            self.assertEqual(sum(int(r["model_caught"]) for r in part), 64)
            self.assertEqual(sum(int(r["baseline_caught"]) for r in part), 58)


if __name__ == "__main__":
    unittest.main()
