from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import hnswlib


def build_hnsw_index(
    X: np.ndarray,
    out_path: Path,
    ef_construction: int = 200,
    M: int = 16,
    ef_search: int = 100,
) -> None:
    """
    Builds an HNSW approximate nearest neighbor index for cosine similarity.
    """
    dim = int(X.shape[1])
    index = hnswlib.Index(space="cosine", dim=dim)
    index.init_index(max_elements=len(X), ef_construction=ef_construction, M=M)
    index.add_items(X, np.arange(len(X)))
    index.set_ef(ef_search)
    index.save_index(str(out_path))


def load_hnsw_index(path: Path, dim: int, ef_search: int = 100) -> hnswlib.Index:
    return _load_hnsw_index_cached(str(path), int(dim), int(ef_search))


@lru_cache(maxsize=4)
def _load_hnsw_index_cached(path: str, dim: int, ef_search: int = 100) -> hnswlib.Index:
    index = hnswlib.Index(space="cosine", dim=int(dim))
    index.load_index(path)
    index.set_ef(int(ef_search))
    return index
