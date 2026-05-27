from __future__ import annotations

import unittest

from spotify_ml.recommender.index import load_index
from spotify_ml.recommender.recommend import (
    RecommendConfig,
    _dedupe_signature,
    _normalize_artists,
    _normalize_track_name,
    recommend_by_id,
)


class NormalizationTests(unittest.TestCase):
    def test_normalize_strips_remaster_suffix(self) -> None:
        a = _normalize_track_name("Bohemian Rhapsody")
        b = _normalize_track_name("Bohemian Rhapsody - Remastered 2011")
        c = _normalize_track_name("Bohemian Rhapsody (Live)")
        self.assertEqual(a, b)
        self.assertEqual(a, c)

    def test_normalize_handles_accents_and_case(self) -> None:
        self.assertEqual(
            _normalize_track_name("Über Cool Song"),
            _normalize_track_name("uber cool song"),
        )

    def test_normalize_artists_is_order_invariant(self) -> None:
        s1 = _normalize_artists(["Queen", "David Bowie"])
        s2 = _normalize_artists(["David Bowie", "Queen"])
        self.assertEqual(s1, s2)

    def test_dedupe_signature_distinguishes_different_songs(self) -> None:
        import pandas as pd

        row_a = pd.Series({"name": "Imagine", "artists": ["John Lennon"]})
        row_b = pd.Series({"name": "Yesterday", "artists": ["The Beatles"]})
        self.assertNotEqual(_dedupe_signature(row_a), _dedupe_signature(row_b))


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

    def test_dedupe_removes_duplicate_name_artist_pairs_when_enabled(self) -> None:
        # Dedupe is opt-in (default False); this test explicitly turns it on.
        cfg = RecommendConfig(
            k=10,
            mmr_diversity=False,
            prefer_popular=False,
            dedupe_by_name_artist=True,
            exclude_same_artist=False,
        )
        recs = recommend_by_id(self.art, self.sample_id, cfg)
        if recs.empty:
            return
        signatures = {
            (_normalize_track_name(row["name"]), _normalize_artists(row.get("artists")))
            for _, row in recs.iterrows()
        }
        self.assertEqual(len(signatures), len(recs))


if __name__ == "__main__":
    unittest.main()
