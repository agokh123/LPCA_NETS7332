

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

def to_undirected_simple_csr(A):
    if sp.issparse(A):
        A = A.tocsr()
        A = (A != 0).astype(np.int8)
    else:
        A = sp.csr_matrix((np.asarray(A) != 0).astype(np.int8))
    A = ((A + A.T) != 0).astype(np.int8).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A

def row_normalize_csr(A_csr):
    d = np.asarray(A_csr.sum(axis=1)).ravel().astype(np.float64)
    invd = np.zeros_like(d)
    invd[d > 0] = 1.0 / d[d > 0]
    Dinv = sp.diags(invd, format="csr")
    return (Dinv @ A_csr).tocsr()

def ppr_power(A_rw_T, source, alpha=0.15, n_iter=30):

    n = A_rw_T.shape[0]
    r = np.zeros(n, dtype=np.float32)
    r[source] = 1.0
    e = np.zeros(n, dtype=np.float32)
    e[source] = 1.0
    for _ in range(n_iter):
        r = alpha * e + (1.0 - alpha) * (A_rw_T @ r)
    return r
