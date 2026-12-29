"""The opponent of the final comparison on the development tables: CatBoost with 20 trials, split 3.

The same draws as in ``arms_rivals_tuned``. Trials 0 and 1 are the library default and the published
tuned default; f1 runs them on this split as ``cat_default`` and ``cat_td``, so they are left out here.
"""
from arms_rivals_tuned import CAT_TD, CATBOOST, trials

ARMS = trials("cat_tuned", "catboost", [{}, CAT_TD], CATBOOST, 3)[2:]
