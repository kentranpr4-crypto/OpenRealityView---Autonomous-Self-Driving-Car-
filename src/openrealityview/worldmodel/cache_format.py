"""Feature-cache format constants and readers. Neutral module: no oracle, simulator or training imports.

Layout written by ``scripts/p6_cache_features.py``::

    CACHE_DIR/cache_manifest.json      (format CACHE_FORMAT; see the script for every field)
    CACHE_DIR/<scene_id>.npz           feats float16 (T, 6, K, D_enc), nav float32 (T, 11), frame_ids int64 (T,),
                                       split (0-d str). NO supervision targets: those are joined at training time
                                       from the dataset (worldmodel.data), never stored here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Union

__all__ = ["CACHE_FORMAT", "CACHE_MANIFEST_NAME", "CACHE_GRID", "CACHE_DTYPES", "sha256_file", "read_cache_manifest"]

CACHE_FORMAT = "orv-p6-feature-cache-v1"
CACHE_MANIFEST_NAME = "cache_manifest.json"
#: The cached token grid is fixed. Profiles may pool it at load time, never change the stored format.
CACHE_GRID = (2, 4)
CACHE_DTYPES = ("float16", "float32")


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def read_cache_manifest(cache_dir: Union[str, Path]) -> dict:
    path = Path(cache_dir) / CACHE_MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != CACHE_FORMAT:
        raise ValueError(f"{path}: unknown cache format {manifest.get('format')!r}, expected {CACHE_FORMAT!r}")
    return manifest
