"""Does the level of a linear leaf need the shrinkage a constant leaf has, when the loss is the log loss? Classification tables only.

Published defaults throughout. ``shipped`` against ``shipped_level`` is the question; the rest says where a difference comes from.
"""
LEVEL = dict(shrunken_level=True)
ARMS = [("shipped", "repleaf", {}), ("shipped_level", "repleaf", LEVEL), ("adaptive", "repleaf", dict(leaf_model="adaptive")),
        ("adaptive_level", "repleaf", dict(leaf_model="adaptive", **LEVEL)), ("constant", "repleaf", dict(leaf_model="constant"))]
