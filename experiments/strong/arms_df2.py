"""The strong setting with the constructor's own 100 rounds at rate 0.1 and no early stopping (LOG.md, df2)."""
from arms_df1b import ARMS as ALL

PLAIN_FIT = {"n_estimators": 100, "learning_rate": 0.1, "early_stopping_rounds": None}
ARMS = [(a, f, {**p, **PLAIN_FIT}) for a, f, p in ALL if f == "repleaf"]
