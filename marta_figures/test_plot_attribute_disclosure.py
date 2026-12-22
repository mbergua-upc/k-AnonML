import unittest

import matplotlib.pyplot as plt
import pandas as pd

from marta_figures import plot_attribute_disclosure as plot


class PlotAttributeDisclosureTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame([
            {"dataset": "adult", "method": "original", "k": 1,
             "suppressed_pct": 0, "disclosure": 0.9, "prior": 0.5},
            {"dataset": "adult", "method": "mondrian", "k": 2,
             "suppressed_pct": 0, "disclosure": 0.7, "prior": 0.5},
            {"dataset": "adult", "method": "mondrian", "k": 3,
             "suppressed_pct": 80, "disclosure": 0.1, "prior": 0.5},
        ])
        self.fig, self.ax = plt.subplots()
        self.addCleanup(plt.close, self.fig)

    def test_y_limits_include_references_and_exclude_hidden_values(self):
        plot.draw(self.ax, {"k-anonymity": self.data}, "adult", "disclosure", set())
        low, high = self.ax.get_ylim()
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.9)
        self.assertGreater(low, 0.1)
        self.assertEqual(self.ax.lines[0].get_marker(), "^")

    def test_only_marta_series_has_no_markers(self):
        series = {"k-anonymity": self.data, "l-diversity (distinct)": self.data}
        plot.draw(self.ax, series, "adult", "disclosure", {"k-anonymity"})
        self.assertEqual(self.ax.lines[0].get_marker(), "None")
        self.assertEqual(self.ax.lines[1].get_marker(), "^")
        self.assertEqual(self.ax.lines[0].get_linestyle(), "-")
        self.assertEqual(self.ax.lines[1].get_linestyle(), "--")

    def test_normalized_mutual_information_uses_its_own_original_reference(self):
        self.data["norm_mutual_info"] = [0.8, 0.3, 0.2]
        plot.draw(self.ax, {"k-anonymity": self.data}, "adult", "norm_mutual_info", set())
        self.assertAlmostEqual(self.ax.lines[0].get_ydata()[0], 0.3)
        self.assertTrue(pd.isna(self.ax.lines[0].get_ydata()[1]))
        self.assertEqual(list(self.ax.lines[1].get_ydata()), [0.8, 0.8])
        self.assertEqual(len(self.ax.lines), 2)


if __name__ == "__main__":
    unittest.main()
