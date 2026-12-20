import unittest

import numpy as np
import pandas as pd

from ranking.repeat_context import current_context, repeat_context


class RepeatContextTest(unittest.TestCase):
    def test_strictly_earlier_shared_items(self):
        frame = pd.DataFrame({
            "day": [3] * 6,
            "search_id": ["a", "a", "b", "b", "c", "c"],
            "item_id": ["i", "j"] * 3,
            "item_age_days": [1, 2, 1.1, 2.1, 1.1, 2.1],
            "pctr": [0.2, 0.3, 0.25, 0.4, 0.9, 0.1],
            "pctr_zscore": [-1, 1, -1, 1, 1, -1],
            "pctr_percentile": [0.5, 1, 0.5, 1, 1, 0.5],
            "price": [10, 20] * 3,
            "query_title_pretrained_cosine": [0.5, 0.8] * 3,
            "query_title_bm25": [1, 2] * 3,
        })
        result = repeat_context(frame, current_context(frame))
        np.testing.assert_array_equal(result["repeat_prior_count"], [0, 0, 1, 1, 1, 1])
        self.assertAlmostEqual(result.loc[2, "repeat_prev_pctr"], 0.2)
        self.assertAlmostEqual(result.loc[2, "repeat_best_relative_pctr_delta"], -0.05)
        self.assertEqual(result.loc[2, "repeat_best_overlap"], 2)
        prefix = frame.iloc[:4].copy()
        pd.testing.assert_frame_equal(result.iloc[:4], repeat_context(prefix, current_context(prefix)))
        shuffled = frame.sample(frac=1, random_state=5)
        pd.testing.assert_frame_equal(result, repeat_context(shuffled, current_context(shuffled)).sort_index())
        advanced = repeat_context(frame, current_context(frame), advanced=True)
        pd.testing.assert_frame_equal(advanced.iloc[:4], repeat_context(prefix, current_context(prefix), advanced=True))
        pd.testing.assert_frame_equal(advanced, repeat_context(shuffled, current_context(shuffled), advanced=True).sort_index())


if __name__ == "__main__":
    unittest.main()
