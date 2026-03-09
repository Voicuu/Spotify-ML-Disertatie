from __future__ import annotations

import unittest

from spotify_ml.recommender.index import load_index
from spotify_ml.recommender.search import search_tracks


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.art = load_index()
        cls.meta = cls.art.meta

    def test_artist_scope_returns_relevant_artist(self) -> None:
        hits = search_tracks(self.meta, "radiohead", limit=8, scope="artist")
        self.assertFalse(hits.empty)
        artists = hits["artists_str"].astype(str).str.lower().tolist()
        self.assertTrue(all("radiohead" in a for a in artists[:5]))

    def test_track_scope_prioritizes_track_name(self) -> None:
        hits = search_tracks(self.meta, "karma", limit=8, scope="track")
        self.assertFalse(hits.empty)
        names = hits["name"].astype(str).str.lower().tolist()
        self.assertTrue(any("karma" in n for n in names[:3]))

    def test_empty_query_returns_popular_slice(self) -> None:
        hits = search_tracks(self.meta, "", limit=5, scope="both")
        self.assertEqual(len(hits), 5)


if __name__ == "__main__":
    unittest.main()
