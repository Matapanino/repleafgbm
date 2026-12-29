"""Optimiser screen: how a round moves the model, with the tree learners of c1 left alone.

One tree is one step of gradient descent in function space, so the tools of neural-network
optimisers have direct counterparts. Bases ``S`` and ``L`` as in c1, seeds 1 and 2.
"""
from arms_c1 import S, L

STEP = {
    "mom": dict(momentum=0.8, lr=0.01),   # Nesterov look-ahead at the same effective rate
    "decay": dict(decay=0.02),            # decoupled weight decay, in function space
    "avg": dict(avg=8),                   # averaged iterates
    "anneal": dict(anneal=0.3),           # back to the best round and a lower rate when validation stalls
    "rec1": dict(recycle=1), "rec3": dict(recycle=3),  # more steps on structures already found
}
RATES = {"lr025": dict(lr=0.025), "lr10": dict(lr=0.10)}  # controls: is it only a different rate?
CLIP = dict(clip=3)
OPT = {**CLIP, **STEP["avg"], **STEP["rec1"]}
ARMS = [(f"{b}_{k}" if k else b, "lab", dict(p, **v)) for b, p in (("S", S), ("L", L))
        for k, v in {"": {}, **RATES, **STEP, "clip": CLIP, "opt": OPT}.items()]
ARMS += [("S_snr", "lab", dict(S, leaf_snr=1.0)), ("S_norm", "lab", dict(S, sym_norm=1))]
