"""Can one switch of LightGBM do what the recipe does? 20 settings of LightGBM with a line in every leaf (`linear_tree`), and 20 without,
on the cells of u1, where the recipe and the best of 20 CatBoost settings are already fitted. Search and treatment as in the final comparison."""
from arms_rivals_tuned import LIGHTGBM, N_TRIALS
from arms_wave1 import LGB_TD

SPACE = {**LIGHTGBM, "learning_rate": ("log", 0.005, 0.1)}
LINES = {**SPACE, "linear_tree": True, "linear_lambda": ("log", 1e-3, 10.0)}
SEARCH = dict(key="@key", family="lightgbm", n=N_TRIALS, rounds=10000)
SETS = {"G_lin": dict(first=[{"linear_tree": True}, {**LGB_TD, "linear_tree": True}], space=LINES), "G_plain": dict(first=[{}, LGB_TD], space=SPACE)}
ARMS = [(name + tag, "search", {**SEARCH, **s, "then": then}) for name, s in SETS.items() for tag, then in (("", ""), ("_refit", "refit"), ("_half_refit", "half refit"))]
ARMS += [("L_shipped", "repleaf", {})]
