from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numpy.random import default_rng


def preprocess_binary_noloops(A):

    A = (A != 0).astype(np.int8)
    if sp.issparse(A):
        A = A.tocsr()
        A.setdiag(0)
        A.eliminate_zeros()
    else:
        np.fill_diagonal(A, 0)
    return A


def gen_expected_degree_random_matrices(A_in, n_reps: int = 3, seeds=(0, 1, 2)):

    A = preprocess_binary_noloops(A_in)
    A_dense = A.toarray().astype(np.int8) if sp.issparse(A) else np.asarray(A, dtype=np.int8)
    n = A_dense.shape[0]

    is_sym = np.array_equal(A_dense, A_dense.T)
    mats = []

    if is_sym:
        deg = A_dense.sum(axis=1).astype(np.float64)
        m = int(deg.sum() // 2)
        p = deg / deg.sum()

        for s in seeds[:n_reps]:
            rng = default_rng(s)
            stubs = rng.choice(n, size=2 * m, replace=True, p=p)
            u = stubs[0::2]
            v = stubs[1::2]
            Ar = np.zeros((n, n), dtype=np.int8)
            Ar[u, v] = 1
            Ar[v, u] = 1
            np.fill_diagonal(Ar, 0)
            mats.append(Ar)

    else:
        outdeg = A_dense.sum(axis=1).astype(np.float64)
        indeg = A_dense.sum(axis=0).astype(np.float64)
        m = int(outdeg.sum())
        p_out = outdeg / outdeg.sum()
        p_in = indeg / indeg.sum()

        for s in seeds[:n_reps]:
            rng = default_rng(s)
            u = rng.choice(n, size=m, replace=True, p=p_out)
            v = rng.choice(n, size=m, replace=True, p=p_in)
            Ar = np.zeros((n, n), dtype=np.int8)
            Ar[u, v] = 1
            np.fill_diagonal(Ar, 0)
            mats.append(Ar)

    return mats


def gen_erdos_renyi_random_matrices(A_in, n_reps: int = 1, seeds=(0, 1, 2)):

    A = preprocess_binary_noloops(A_in)
    A_dense = A.toarray().astype(np.int8) if sp.issparse(A) else np.asarray(A, dtype=np.int8)
    n = A_dense.shape[0]
    is_sym = np.array_equal(A_dense, A_dense.T)

    mats = []
    if is_sym:
        m = int(A_dense.sum() // 2)
        p = (2.0 * m) / (n * (n - 1))
        iu, ju = np.triu_indices(n, k=1)

        for s in seeds[:n_reps]:
            rng = default_rng(s)
            x = (rng.random(len(iu)) < p).astype(np.int8)
            Ar = np.zeros((n, n), dtype=np.int8)
            Ar[iu, ju] = x
            Ar[ju, iu] = x
            np.fill_diagonal(Ar, 0)
            mats.append(Ar)

    else:
        m = int(A_dense.sum())
        p = m / (n * (n - 1))

        for s in seeds[:n_reps]:
            rng = default_rng(s)
            Ar = (rng.random((n, n)) < p).astype(np.int8)
            np.fill_diagonal(Ar, 0)
            mats.append(Ar)

    if n_reps == 1:
        return mats[0]
    return mats
