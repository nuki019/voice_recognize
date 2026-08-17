from __future__ import annotations

import math
import unittest

from src.v32c_bsrnn_tse_full_external_train import selection_score


class V32CFullExternalTrainTests(unittest.TestCase):
    def test_selection_rejects_insufficient_negative_attenuation(self) -> None:
        metrics = {"negative_attenuation_db_mean": 5.9, "overlap_si_sdr_improvement_db_mean": 10.0, "overlap_target_attribution_accuracy": 1.0, "composite_loss": 0.1}
        self.assertEqual(selection_score(metrics)[0], -math.inf)

    def test_selection_prefers_target_metric_not_lower_loss(self) -> None:
        lower_loss = {"negative_attenuation_db_mean": 10.0, "overlap_si_sdr_improvement_db_mean": 0.0, "overlap_target_attribution_accuracy": 0.6, "composite_loss": 0.1}
        better_target = {"negative_attenuation_db_mean": 10.0, "overlap_si_sdr_improvement_db_mean": 1.0, "overlap_target_attribution_accuracy": 0.8, "composite_loss": 1.0}
        self.assertGreater(selection_score(better_target), selection_score(lower_loss))


if __name__ == "__main__": unittest.main()
