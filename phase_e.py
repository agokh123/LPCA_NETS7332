

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

def build_lr_structural_dataset(A_csr, deg, labels, anchors, alpha=0.15, ppr_iters=30):
    Xs = []
    ys = []
    pair_u = []
    pair_v = []

    for v in tqdm(anchors):
        Nv = A_csr.indices[A_csr.indptr[v]:A_csr.indptr[v+1]]
        Nv_ind = np.zeros(n, dtype=np.float32)
        Nv_ind[Nv] = 1.0


        c_v = (A_csr @ Nv_ind).astype(np.float32)
        cut_v = (A_csr @ c_v).astype(np.float32)


        dv = float(deg[v]) if deg[v] > 0 else 1.0
        denom = np.sqrt(np.maximum(deg, 1.0) * dv).astype(np.float32)
        cos_v = (c_v / denom).astype(np.float32)


        ppr_v = ppr_power(A_rw_T, int(v), alpha=alpha, n_iter=ppr_iters).astype(np.float32)


        ppr_u_to_v = np.zeros(n, dtype=np.float32)
        ok = deg > 0
        ppr_u_to_v[ok] = (dv / deg[ok]).astype(np.float32) * ppr_v[ok]
        y = (labels == labels[v]).astype(np.int8)
        mask = np.ones(n, dtype=bool)
        mask[v] = False

        feats = np.stack(
            [ppr_u_to_v[mask], ppr_v[mask], cos_v[mask], cut_v[mask]],
            axis=1
        ).astype(np.float32)

        Xs.append(feats)
        ys.append(y[mask])

        uu = np.arange(n, dtype=np.int64)[mask]
        vv = np.full(mask.sum(), int(v), dtype=np.int64)
        pair_u.append(uu); pair_v.append(vv)

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    u = np.concatenate(pair_u, axis=0)
    v = np.concatenate(pair_v, axis=0)
    return X, y, u, v

def triangles_at_u(u, Nu_set):

    s = 0
    for x in Nu_set:
        s += len(nbr_sets[x] & Nu_set)
    return 0.5 * s

def precompute_anchor_quantities(v):

    Nv = A_csr.indices[A_csr.indptr[v]:A_csr.indptr[v+1]]
    Nv_set = set(map(int, Nv))

    Nv_ind = np.zeros(n, dtype=np.float32)
    Nv_ind[list(Nv_set)] = 1.0
    c_v = (A_csr @ Nv_ind).astype(np.float32)  

    dv = float(deg[v]) if deg[v] > 0 else 1.0
    ppr_v = ppr_power(A_rw_T, int(v), alpha=0.15, n_iter=30).astype(np.float32)

    return Nv_set, c_v, dv, ppr_v

def score_pair_prob(u, v, common_uv, cut_uv, dv, ppr_v):
    du = float(deg[u]) if deg[u] > 0 else 1.0

    p_vu = float(ppr_v[u])

    p_uv = float((dv / du) * p_vu) if du > 0 else 0.0
    cos_uv = float(common_uv) / float(np.sqrt(max(du, 1.0) * max(dv, 1.0)))
    x = np.array([[p_uv, p_vu, cos_uv, float(cut_uv)]], dtype=np.float32)
    return float(clf_struct.predict_proba(x)[0, 1])

def greedy_swap_to_flip(
    u,
    v,
    *,
    max_steps=10,
    add_pool_size=300,
    remove_pool_size=80,
    tri_lambda=0.05,       
    target="flip",   
    threshold=0.5,
    seed=0,
):
    rng = np.random.default_rng(seed)

    Nv_set, c_v, dv, ppr_v = precompute_anchor_quantities(v)

    Nu = set(nbr_sets[u]) 
    if len(Nu) == 0:
        return {"success": False, "steps": 0, "p0": None, "pT": None, "tri0": 0.0, "triT": 0.0}


    common_uv = sum((1 if x in Nv_set else 0) for x in Nu)
    cut_uv = float(sum(float(c_v[x]) for x in Nu))

    tri0 = triangles_at_u(u, Nu)
    p0 = score_pair_prob(u, v, common_uv, cut_uv, dv, ppr_v)

    def want_stop(p):
        if target == "flip":
            return (p < threshold) 
        else:
            return (p >= threshold) 
    if want_stop(p0):
        return {"success": True, "steps": 0, "p0": p0, "pT": p0, "tri0": tri0, "triT": tri0}


    twohop = set()
    for x in Nu:
        twohop |= nbr_sets[x]
    twohop.discard(u)
    twohop -= Nu
    if len(twohop) == 0:

        twohop = set(range(n)) - Nu - {u}

    if len(twohop) > add_pool_size:
        cand_add = rng.choice(np.fromiter(twohop, dtype=np.int64), size=add_pool_size, replace=False)
        cand_add = list(map(int, cand_add))
    else:
        cand_add = list(map(int, twohop))


    Nu_list = list(Nu)
    if len(Nu_list) > remove_pool_size:
        cand_rem = list(map(int, rng.choice(np.array(Nu_list, dtype=np.int64), size=remove_pool_size, replace=False)))
    else:
        cand_rem = Nu_list

    p = p0
    common = common_uv
    cut = cut_uv
    for step in range(1, max_steps + 1):
        best = None
        best_obj = None

        Nu_now = Nu

        for r in cand_rem:
            if r not in Nu_now:
                continue

           
            tri_loss = len(nbr_sets[r] & (Nu_now - {r}))

            dr_common = 1 if r in Nv_set else 0

            for a in cand_add:
                if a == u or a in Nu_now:
                    continue

        
                da_common = 1 if a in Nv_set else 0
                new_common = common - dr_common + da_common
                new_cut = cut - float(c_v[r]) + float(c_v[a])


                tri_gain = len(nbr_sets[a] & (Nu_now - {r}))
                delta_tri = (tri_gain - tri_loss)

                p_new = score_pair_prob(u, v, new_common, new_cut, dv, ppr_v)

                
                if target == "flip":
                    obj = p_new + tri_lambda * abs(delta_tri)
                    better = (best_obj is None) or (obj < best_obj)
                else:
                    obj = (-p_new) + tri_lambda * abs(delta_tri)  
                    better = (best_obj is None) or (obj < best_obj)

                if better:
                    best_obj = obj
                    best = (r, a, new_common, new_cut, p_new, delta_tri)

        if best is None:
            break


        r, a, common, cut, p, delta_tri = best
        Nu.remove(r)
        Nu.add(a)

        if want_stop(p):
            triT = triangles_at_u(u, Nu)
            return {"success": True, "steps": step, "p0": p0, "pT": p, "tri0": tri0, "triT": triT}

    triT = triangles_at_u(u, Nu)
    return {"success": False, "steps": max_steps, "p0": p0, "pT": p, "tri0": tri0, "triT": triT}

def summarize(stats, name):
    ok = [s for s in stats if s["p0"] is not None]
    succ = [s for s in ok if s["success"]]
    rate = (len(succ) / max(len(ok), 1))
    med_steps = np.median([s["steps"] for s in succ]) if succ else np.nan
    tri_change = np.median([abs(s["triT"] - s["tri0"]) for s in succ]) if succ else np.nan
    print(f"\n[Phase E] {name}")
    print(f"  runs: {len(ok)}  success_rate: {rate:.3f}")
    print(f"  median_steps(success only): {med_steps}")
    print(f"  median |Δtriangles_at_u|(success only): {tri_change}")
