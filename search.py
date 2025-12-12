from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .lpca_torch import lpca_graph_blockwise_torch


def find_efd_torch_lpca(
    A01: np.ndarray,
    *,
    max_k: int = 256,
    step: int = 16,
    **lpca_kwargs: Any,
) -> Tuple[Optional[int], Dict[int, dict]]:

    results: Dict[int, dict] = {}
    for k in range(step, max_k + 1, step):
        _, _, info = lpca_graph_blockwise_torch(A01, k, **lpca_kwargs)
        results[k] = info
        if info.get("exact_factorization", False):
            return k, results
    return None, results
