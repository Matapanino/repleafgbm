"""RepLeafGBM: Representation-enhanced Leaf Gradient Boosting Machine.

RepLeafGBM is not a neural network inside a tree, nor a tree over embeddings.
It is a boosted ensemble of raw-feature routers with representation-conditioned
local predictors.
"""

from repleafgbm.classifier import RepLeafClassifier
from repleafgbm.core.metrics import get_metric, make_metric
from repleafgbm.core.objectives import Huber, PoissonRegression, Quantile
from repleafgbm.data import RepLeafDataset
from repleafgbm.encoders import LeafExpert
from repleafgbm.regressor import RepLeafRegressor
from repleafgbm.survival import RepLeafSurvival

__version__ = "1.14.1"

__all__ = [
    "RepLeafRegressor",
    "RepLeafClassifier",
    "RepLeafSurvival",
    "RepLeafDataset",
    "LeafExpert",
    "make_metric",
    "get_metric",
    "Huber",
    "Quantile",
    "PoissonRegression",
    "__version__",
]
