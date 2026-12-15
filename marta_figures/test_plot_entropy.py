import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from marta_figures import plot_entropy


class PlotEntropyTests(unittest.TestCase):
    def test_entropy_input_is_converted_from_nats_to_bits(self):
        data = pd.DataFrame({
            "dataset": ["adult"],
            "method": ["mondrian"],
            "k": [2],
            "min_entropy_no_suppressed": [math.log(2)],
        })
        with patch.object(plot_entropy, "FOLDERS", {"test": ("test", "-")}), \
                patch("pathlib.Path.is_file", return_value=True), \
                patch.object(plot_entropy.pd, "read_csv", return_value=data):
            groups = plot_entropy.load()
        self.assertAlmostEqual(groups["test"]["data"]["min_entropy_no_suppressed"].iloc[0], 1)

    def test_threshold_and_secondary_axis_use_base_two(self):
        self.assertAlmostEqual(plot_entropy.threshold_for("min_entropy_no_suppressed", "mgm"),
                               math.log2(1.6))
        forward, inverse, _ = plot_entropy.SECONDARY_AXIS["min_entropy_no_suppressed"]
        self.assertAlmostEqual(forward(1), 2)
        self.assertAlmostEqual(inverse(np.array([2]))[0], 1)


if __name__ == "__main__":
    unittest.main()
