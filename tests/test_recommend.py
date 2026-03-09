from __future__ import annotations

import unittest

from spotify_ml.recommender.index import load_index
from spotify_ml.recommender.recommend import RecommendConfig, recommend_by_id


class RecommendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.art = load_index()
        cls.sample_id = str(cls.art.meta.iloc[0]["id"])

    def test_recommend_returns_at_most_k_and_excludes_query(self) -> None:
        cfg = RecommendConfig(k=10, use_ann=True)
        recs = recommend_by_id(self.art, self.sample_id, cfg)
        self.assertLessEqual(len(recs), 10)
        if not recs.empty:
            self.assertNotIn(self.sample_id, set(recs["id"].astype(str)))

    def test_ann_vs_bruteforce_overlap_reasonable(self) -> None:
        cfg_ann = RecommendConfig(k=10, use_ann=True, mmr_diversity=False, prefer_popular=False)
        cfg_brute = RecommendConfig(k=10, use_ann=False, mmr_diversity=False, prefer_popular=False)

        recs_ann = recommend_by_id(self.art, self.sample_id, cfg_ann)
        recs_brute = recommend_by_id(self.art, self.sample_id, cfg_brute)

        top_ann = set(recs_ann.head(5)["id"].astype(str))
        top_brute = set(recs_brute.head(5)["id"].astype(str))
        self.assertGreaterEqual(len(top_ann.intersection(top_brute)), 2)

    def test_invalid_track_id_returns_empty(self) -> None:
        cfg = RecommendConfig(k=5)
        recs = recommend_by_id(self.art, "non-existent-track-id", cfg)
        self.assertTrue(recs.empty)


if __name__ == "__main__":
    unittest.main()
