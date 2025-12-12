

from __future__ import annotations

import numpy as np

def sample_pairs_same_label(labels, n_pos, n_neg, seed=0):
    rng = np.random.default_rng(seed)
    n = len(labels)

    from collections import defaultdict
    buckets = defaultdict(list)
    for i, lab in enumerate(labels):
        buckets[int(lab)].append(i)
    labs = [lab for lab, nodes in buckets.items() if len(nodes) >= 2]
    if len(labs) == 0:
        raise RuntimeError("Not enough multi-node communities to sample positive pairs.")

    pos_u, pos_v = [], []
    while len(pos_u) < n_pos:
        lab = rng.choice(labs)
        nodes = buckets[lab]
        u, v = rng.choice(nodes, size=2, replace=False)
        pos_u.append(u); pos_v.append(v)

    neg_u, neg_v = [], []
    while len(neg_u) < n_neg:
        u, v = rng.integers(0, n, size=2)
        if labels[u] == labels[v]:
            continue
        neg_u.append(u); neg_v.append(v)

    u = np.array(pos_u + neg_u, dtype=np.int64)
    v = np.array(pos_v + neg_v, dtype=np.int64)
    y = np.array([1]*n_pos + [0]*n_neg, dtype=np.int8)

    perm = rng.permutation(len(y))
    return u[perm], v[perm], y[perm]
