"""Soft labels: is a tree model better when its target is half the label and half the prediction of models that did not see the row? Two classes and regression only."""
from arms_k1 import BASE, IDEAS

R = ["lab", BASE]
ARMS = [("D_base", *R), ("D_slow", "lab", {**BASE, **IDEAS["slow"]}), ("D_half", "student", {"member": R, "folds": 5, "share": 0.5}), ("D_full", "student", {"member": R, "folds": 5, "share": 1.0}),
        ("D_teachers", "student", {"member": R, "folds": 5, "share": None})]
