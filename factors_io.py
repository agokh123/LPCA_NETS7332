
from __future__ import annotations

from pathlib import Path
import numpy as np


def try_load_factors(npz_path, x_key, y_key):

    if "_try_load_factors" not in globals():
        raise NameError("_try_load_factors not found in notebook export.")
    return _try_load_factors(npz_path, x_key, y_key)


def embed_from_factors(X, Y, mode="lpca"):

    if "_embed_from_factors" not in globals():
        raise NameError("_embed_from_factors not found in notebook export.")
    return _embed_from_factors(X, Y, mode=mode)


def _try_load_factors(npz_path, x_key, y_key):
    p = Path(npz_path)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=True) as data:
        if (x_key not in data.files) or (y_key not in data.files):
            print(f"    available keys in {p.name}: {data.files}")
            return None
        return data[x_key], data[y_key]

def _embed_from_factors(X, Y, mode="lpca"):
    return np.asarray(X, dtype=np.float32)
