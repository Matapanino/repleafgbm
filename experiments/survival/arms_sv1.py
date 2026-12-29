"""First comparison: every idea alone against one base, all at one fixed setting, and the rivals at sensible settings.

``log`` is the base: Cox's loss with the Hessian E and exact leaf values. (name, family, parameters)"""
LOG = dict(loss="coxmm", log_leaf=True)
ARMS = [
    ("log", "repleaf", LOG),
    ("placebo", "repleaf", dict(LOG, shift=1000)),  # the same model with other random numbers
    # loss and leaf
    ("newton", "repleaf", dict(loss="cox")),
    ("mm", "repleaf", dict(loss="coxmm")),
    ("events5", "repleaf", dict(LOG, min_events=5)),
    ("rows5", "repleaf", dict(LOG, min_samples_leaf=5, min_data_per_group=5)),  # control of events5, which also loosens the rule for categories
    ("prior5", "repleaf", dict(LOG, l2_leaf=5.0)),
    ("prior20", "repleaf", dict(LOG, l2_leaf=20.0)),
    ("power", "repleaf", dict(LOG, power=0.5)),
    # shape of the trees
    ("stumps", "repleaf", dict(LOG, num_leaves=2)),
    ("leaves4", "repleaf", dict(LOG, num_leaves=4)),
    ("leaves16", "repleaf", dict(LOG, num_leaves=16)),
    ("symmetric", "repleaf", dict(LOG, grow_policy="oblivious", max_depth=4, num_leaves=16)),
    # straight effects
    ("lines", "repleaf", dict(LOG, linear_steps=20)),
    ("linear_leaf", "repleaf", dict(loss="coxmm", leaf_model="adaptive", encoder="identity")),
    ("start", "repleaf", dict(LOG, start="crossfit")),
    ("start_seen", "repleaf", dict(LOG, start="crossfit", see_start=True)),
    ("blend", "blend", dict(members=[["ridge", {}], ["repleaf", LOG]])),
    # effects that change with time
    ("frailty", "repleaf", dict(loss="frailty", log_leaf=True)),
    ("odds", "repleaf", dict(loss="frailty", log_leaf=True, theta=1.0)),
    ("start_frailty", "repleaf", dict(loss="frailty", log_leaf=True, start="crossfit")),
    ("two_heads", "two_heads", dict(s=0.5, log_leaf=True, one_head=True)),
    ("cure", "two_heads", dict(loss="cure", log_leaf=True, one_head=True)),
    ("hazard", "hazard", {}),
    ("hazard1", "hazard", dict(slices=1)),  # control of hazard: nothing changes with time, so it should end where ``log`` does
    ("hazard_start", "hazard", dict(start="ridge")),
    # models of the time itself
    ("aft_normal", "repleaf", dict(loss="aft", noise="normal")),
    ("aft_logistic", "repleaf", dict(loss="aft", noise="logistic")),
    ("aft_extreme", "repleaf", dict(loss="aft", noise="extreme")),
    # rivals
    ("ridge", "ridge", {}),
    ("xgb_cox", "pick", dict(family="xgboost", among=[dict(objective="survival:cox", min_child_weight=v) for v in (0.1, 1.0)])),
    ("xgb_aft", "pick", dict(family="xgboost", among=[dict(objective="survival:aft", min_child_weight=5, aft_loss_distribution="normal", aft_loss_distribution_scale=v) for v in (0.3, 0.5, 1.0, 2.0)])),
    ("cat_cox", "catboost", {}),
    ("sk_boost", "sksurv", dict(kind="boosting")),
    ("sk_forest", "pick", dict(family="sksurv", among=[dict(kind="forest", min_samples_leaf=v) for v in (5, 15, 50)])),
]
