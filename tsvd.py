from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def tsvd_graph(
    A,
    k: int,
    *,
    symmetrize: bool = True,
    remove_self_loops: bool = True,
    return_scores: bool = False,
    dtype=np.float64,
):

    if sp.issparse(A):
        A = A.tocsr().astype(dtype)
        n, m = A.shape
    else:
        A = np.asarray(A, dtype=dtype)
        n, m = A.shape

    if remove_self_loops:
        if sp.issparse(A):
            A = A.copy()
            A.setdiag(0)
            A.eliminate_zeros()
        else:
            A = A.copy()
            np.fill_diagonal(A, 0)

    if symmetrize:
        if sp.issparse(A):
            A = ((A + A.T) > 0).astype(dtype).tocsr()
        else:
            A = ((A + A.T) > 0).astype(dtype)

    if sp.issparse(A):
        evals, evecs = eigsh(A, k=k, which="LM")  
    else:
        evals_all, evecs_all = np.linalg.eigh(A)
        idx = np.argsort(np.abs(evals_all))[::-1][:k]
        evals, evecs = evals_all[idx], evecs_all[:, idx]

    idx = np.argsort(np.abs(evals))[::-1]
    evals = evals[idx]
    Z = evecs[:, idx]

    sgn = np.sign(evals)
    sqrt_abs = np.sqrt(np.abs(evals))

    X = Z * (sgn * sqrt_abs)[None, :]
    Y = Z * (sqrt_abs)[None, :]

    info = {"eigenvalues": evals}

    if return_scores:
        S = X @ Y.T
        P = np.clip(S, 0.0, 1.0)
        return X, Y, P, info
    return X, Y, None, info
