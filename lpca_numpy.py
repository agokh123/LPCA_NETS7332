
from __future__ import annotations

import numpy as np
from numpy.random import default_rng
from scipy.optimize import minimize
from scipy.special import expit  # sigmoid

def lpca_graph_numpy(
    A01: np.ndarray,
    k: int,
    *,
    maxiter: int = 2000,
    seed: int = 0,
    l2: float = 0.0,
    ignore_diag: bool = True,
    n_restarts: int = 1,
):

    A01 = np.asarray(A01)

    n = A01.shape[0]
    A01 = A01.astype(np.float64)


    Atilde = 2.0 * A01 - 1.0

    mask = np.ones((n, n), dtype=bool)
    if ignore_diag:
        np.fill_diagonal(mask, False)

    def pack(X, Y):
        return np.concatenate([X.ravel(), Y.ravel()])

    def unpack(theta):
        X = theta[: n * k].reshape(n, k)
        Y = theta[n * k :].reshape(n, k)
        return X, Y

    def loss_and_grad(theta):
        X, Y = unpack(theta)
        S = X @ Y.T                        
        Z = Atilde * S

        L = np.logaddexp(0.0, -Z)
        loss = L[mask].sum()

    
        G = -Atilde * expit(-Z)
        G *= mask

        gradX = G @ Y
        gradY = G.T @ X

        if l2 > 0:
            loss += 0.5 * l2 * (np.sum(X * X) + np.sum(Y * Y))
            gradX += l2 * X
            gradY += l2 * Y

        return loss, pack(gradX, gradY)

    rng = default_rng(seed)
    best = None

    for r in range(n_restarts):
        X0 = rng.uniform(-1.0, 1.0, size=(n, k))
        Y0 = rng.uniform(-1.0, 1.0, size=(n, k))
        theta0 = pack(X0, Y0)

        res = minimize(
            fun=lambda th: loss_and_grad(th)[0],
            x0=theta0,
            jac=lambda th: loss_and_grad(th)[1],
            method="L-BFGS-B",
            options={"maxiter": maxiter},
        )

        X, Y = unpack(res.x)
        S = X @ Y.T

        cond = np.ones((n, n), dtype=bool)
        cond[A01 == 1] = (S[A01 == 1] >= 1.0)
        cond[A01 == 0] = (S[A01 == 0] <= 0.0)
        if ignore_diag:
            np.fill_diagonal(cond, True)

        cand = {
            "X": X,
            "Y": Y,
            "loss": float(res.fun),
            "exact": bool(cond.all()),
            "restart": r,
            "opt_result": res,
        }
        if best is None or cand["loss"] < best["loss"]:
            best = cand

    info = {
        "loss": best["loss"],
        "exact_factorization": best["exact"],
        "restart_used": best["restart"],
        "scipy_result": best["opt_result"],
    }
    return best["X"], best["Y"], info
