

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

def eval_dotprod(Z, u, v):
    return np.einsum("ik,ik->i", Z[u], Z[v])

def eval_hadamard_lr(Z, u_tr, v_tr, y_tr, u_te, v_te):
    Xtr = Z[u_tr] * Z[v_tr]
    Xte = Z[u_te] * Z[v_te]
    clf = LogisticRegression(max_iter=2000, n_jobs=-1, solver="lbfgs")
    clf.fit(Xtr, y_tr)
    return clf.predict_proba(Xte)[:, 1]
