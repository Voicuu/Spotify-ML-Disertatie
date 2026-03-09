from __future__ import annotations

import unittest

from spotify_ml.recommender.evaluation import (
    build_implicit_ground_truth,
    evaluate_system,
    evaluate_with_baselines,
)
from spotify_ml.recommender.index import load_index
from spotify_ml.recommender.recommend import RecommendConfig


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.art = load_index()

    def test_implicit_ground_truth_not_empty(self) -> None:
        gt = build_implicit_ground_truth(self.art, year_window=3)
        self.assertGreater(len(gt), 0)

    def test_evaluate_system_with_ground_truth_has_relevance_metrics(self) -> None:
        gt = build_implicit_ground_truth(self.art, year_window=3)
        metrics = evaluate_system(
            self.art,
            cfg=RecommendConfig(k=10),
            n_queries=25,
            ground_truth=gt,
        )
        for key in ["precision_at_k", "recall_at_k", "f1_at_k", "hit_rate_at_k", "ndcg_at_k"]:
            self.assertIn(key, metrics)

    def test_baselines_table_has_expected_variants(self) -> None:
        df = evaluate_with_baselines(
            self.art,
            cfg=RecommendConfig(k=10),
            n_queries=25,
            year_window=3,
        )
        expected = {"your_system", "pure_cosine", "diversity_focus", "popularity_only", "no_ann", "random"}
        self.assertTrue(expected.issubset(set(df.index.astype(str))))


if __name__ == "__main__":
    unittest.main()
