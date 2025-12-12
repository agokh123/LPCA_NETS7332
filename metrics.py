from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import expit


def expected_degrees_from_factors(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    block_size: int = 1024,
    transform: str = "sigmoid",
) -> np.ndarray:

    n = X.shape[0]
    deg = np.zeros(n, dtype=np.float64)
    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        Xi = X[i0:i1, :]
        row_sum = np.zeros(i1 - i0, dtype=np.float64)
        for j0 in range(0, n, block_size):
            j1 = min(n, j0 + block_size)
            S = Xi @ Y[j0:j1, :].T
            if transform == "sigmoid":
                Pblk = expit(S)
            elif transform == "clip":
                Pblk = np.clip(S, 0.0, 1.0)
       
            row_sum += Pblk.sum(axis=1)
        deg[i0:i1] = row_sum
    return deg


def true_degrees(A) -> np.ndarray:

    if sp.issparse(A):
        return np.asarray(A.sum(axis=1)).ravel()
    return np.asarray(A).sum(axis=1)


def stats_table(A) -> dict:

    deg = true_degrees(A).astype(np.float64, copy=False)
    return {
        "n": int(A.shape[0]),
        "mean_degree": float(deg.mean()),
        "deg_p95": float(np.percentile(deg, 95)),
        "deg": deg,
    }


def plot_sorted_degrees(A, curves, *, logy: bool = True, title: str | None = None):

    import matplotlib.pyplot as plt 

    deg_true = true_degrees(A)

    plt.figure()
    plt.plot(np.sort(deg_true), label="True")

    for label, deg in curves:
        plt.plot(np.sort(deg), label=label)

    if logy:
        plt.yscale("log")
    plt.xlabel("Sorted Index")
    plt.ylabel("Degree")
    if title:
        plt.title(title)
    plt.legend()
    plt.show()
