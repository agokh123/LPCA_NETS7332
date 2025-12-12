from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def lpca_graph_blockwise_torch(
    A01: np.ndarray,
    k: int,
    *,
    block_size: int = 1024,
    maxiter: int = 2000,
    seed: int = 0,
    l2: float = 0.0,
    ignore_diag: bool = False,
    n_restarts: int = 1,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
):

    A01 = np.asarray(A01)


    n = A01.shape[0]


    Atilde = torch.from_numpy((2 * A01.astype(np.int8) - 1).astype(np.int8)).to(device)
    Atilde = Atilde.to(dtype)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    best = None

    def _diag_zero_(mat: torch.Tensor, i0: int, j0: int) -> None:
      
        bi, bj = mat.shape
        d0 = max(i0, j0)
        d1 = min(i0 + bi, j0 + bj)
        if d0 >= d1:
            return
        ii = torch.arange(d0, d1, device=mat.device) - i0
        jj = torch.arange(d0, d1, device=mat.device) - j0
        mat[ii, jj] = 0

    for r in range(n_restarts):
        X = (2 * torch.rand((n, k), generator=gen, device=device, dtype=dtype) - 1).requires_grad_(False)
        Y = (2 * torch.rand((n, k), generator=gen, device=device, dtype=dtype) - 1).requires_grad_(False)

        Xp = torch.nn.Parameter(X)
        Yp = torch.nn.Parameter(Y)

        opt = torch.optim.LBFGS([Xp, Yp], max_iter=maxiter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(set_to_none=True)

            loss = torch.zeros((), device=device, dtype=dtype)
            gX = torch.zeros_like(Xp)
            gY = torch.zeros_like(Yp)

            for i0 in range(0, n, block_size):
                i1 = min(n, i0 + block_size)
                Xi = Xp[i0:i1, :]
                for j0 in range(0, n, block_size):
                    j1 = min(n, j0 + block_size)
                    Yj = Yp[j0:j1, :]

                    Ablk = Atilde[i0:i1, j0:j1]  
                    S = Xi @ Yj.T                
                    Z = Ablk * S

                    Lb = F.softplus(-Z)

                    if ignore_diag:
                        _diag_zero_(Lb, i0, j0)

                    loss = loss + Lb.sum()
                    Gb = -Ablk * torch.sigmoid(-Z)

                    if ignore_diag:
                        _diag_zero_(Gb, i0, j0)

                    gX[i0:i1, :] += Gb @ Yj
                    gY[j0:j1, :] += Gb.T @ Xi

            if l2 > 0:
                loss = loss + 0.5 * l2 * (Xp.square().sum() + Yp.square().sum())
                gX = gX + l2 * Xp
                gY = gY + l2 * Yp

            Xp.grad = gX
            Yp.grad = gY
            return loss

        final_loss = float(opt.step(closure).item())

        with torch.no_grad():
            exact = True
            for i0 in range(0, n, block_size):
                i1 = min(n, i0 + block_size)
                Xi = Xp[i0:i1, :]
                for j0 in range(0, n, block_size):
                    j1 = min(n, j0 + block_size)
                    Yj = Yp[j0:j1, :]

                    Ablk = Atilde[i0:i1, j0:j1]
                    S = Xi @ Yj.T
                    ok = torch.ones_like(S, dtype=torch.bool)

                    ok[Ablk == 1] = S[Ablk == 1] >= 1.0
                    ok[Ablk == -1] = S[Ablk == -1] <= 0.0

                    if ignore_diag:
                        bi, bj = ok.shape
                        d0 = max(i0, j0)
                        d1 = min(i0 + bi, j0 + bj)
                        if d0 < d1:
                            ii = torch.arange(d0, d1, device=device) - i0
                            jj = torch.arange(d0, d1, device=device) - j0
                            ok[ii, jj] = True

                    if not bool(ok.all().item()):
                        exact = False
                        break
                if not exact:
                    break

        cand = {
            "X": Xp.detach().cpu().numpy(),
            "Y": Yp.detach().cpu().numpy(),
            "loss": final_loss,
            "exact": exact,
            "restart": r,
        }
        if best is None or cand["loss"] < best["loss"]:
            best = cand

    info = {
        "loss": best["loss"],
        "exact_factorization": best["exact"],
        "restart_used": best["restart"],
    }
    return best["X"], best["Y"], info
