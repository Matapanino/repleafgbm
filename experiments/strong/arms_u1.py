"""Refit on training + validation rows, and half the rate, on the cells of i1/i2, where 20 CatBoost trials exist: the same two treatments for both sides.

``C_*`` start from the trial with the lowest validation loss of its cell (``chosen_catboost.json``, written by ``choose_u1.py``).
"""
import json
from pathlib import Path

from arms_k1 import BASE, IDEAS

SLOW = {**BASE, **IDEAS["slow"]}
CELLS = json.loads((Path(__file__).parent / "chosen_catboost.json").read_text())
HALF = {c: {**p, "learning_rate": p.get("learning_rate", 0.05) / 2, "iterations": 6000, "od_wait": 200} for c, p in CELLS.items()}
E, H, C, D, L = ["lab", BASE], ["lab", SLOW], ["catboost", {"@cells": CELLS}], ["catboost", {"@cells": HALF}], ["repleaf", {}]
again = lambda m: ("refit", {"member": m, "stretch": 1.2})
ARMS = [("E_base", *E), ("E_refit", *again(E)), ("E_slow", *H), ("E_slow_refit", *again(H)), ("C_tuned", *C), ("C_tuned_refit", *again(C)),
        ("C_tuned_slow", *D), ("C_tuned_slow_refit", *again(D)), ("L_shipped", *L), ("L_shipped_refit", *again(L))]
