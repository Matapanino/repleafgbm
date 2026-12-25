"""Second comparison: laws from theory and formulas that exist already. (name, family, parameters)"""
LOG = dict(loss="coxmm", log_leaf=True)
START = dict(LOG, start="crossfit")
ARMS = [
    ("log", "repleaf", LOG),
    ("start", "repleaf", START),
    ("start_seen", "repleaf", dict(START, see_start=True)),
    ("start_placebo", "repleaf", dict(START, shift=1000)),
    ("ridge", "ridge", {}),
    # every row has a law of its own; of the trees of a round only the more useful one is kept, except in own_shape_both
    ("own_shape", "two_heads", dict(loss="law", clock="log", log_leaf=True, one_head=True)),
    ("own_shape_both", "two_heads", dict(loss="law", clock="log", log_leaf=True)),
    ("own_ageing", "two_heads", dict(loss="law", clock="time", log_leaf=True, one_head=True)),
    ("start_own_shape", "two_heads", dict(loss="law", clock="log", log_leaf=True, one_head=True, start=True)),
    ("start_two_heads", "two_heads", dict(s=0.5, log_leaf=True, one_head=True, start=True)),
    ("hitting", "two_heads", dict(loss="hitting", one_head=True)),
    # the score itself as the loss
    ("timed", "timed", dict(start=False)),
    ("start_timed", "timed", {}),
    # an existing formula (here the penalised linear Cox model) as more than a starting point
    ("pull30", "repleaf", dict(LOG, pull=30)),
    ("pull100", "repleaf", dict(LOG, pull=100)),
    ("pull300", "repleaf", dict(LOG, pull=300)),
    ("start_pull100", "repleaf", dict(START, pull=100)),
    ("start_slope", "repleaf", dict(loss="coxmm", start="crossfit", see_start=True, leaf_model="embedded_linear", encoder="identity", slope=2.0)),
    # several theories together, and five times the same one as its control
    ("theories", "mixture", dict(members=[["repleaf", START], ["hazard", dict(start="ridge")], ["two_heads", dict(loss="hitting", one_head=True)], ["repleaf", dict(loss="aft", noise="normal")], ["ridge", {}]])),
    ("other_five", "mixture", dict(members=[["repleaf", START], ["repleaf", LOG], ["ridge", {}], ["catboost", {}], ["sksurv", dict(kind="forest")]])),  # as mixed as ``theories``, without a theory
    ("same_five", "mixture", dict(members=[["repleaf", dict(START, shift=100 * k)] for k in range(5)])),
    # all events learn and all events choose the number of rounds
    ("start_rotate", "rotate", dict(member=["repleaf", START])),
    ("ridge_rotate", "rotate", dict(member=["ridge", {}])),
]
