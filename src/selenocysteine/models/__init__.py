"""Model registry for the OpenADMET CYP challenge.

To add a new model: create a module in this directory, subclass CYPModel,
set a unique `name` class variable, declare its tunable arguments in
`search_space` (see models.hyperparams), and add it here.
"""

from selenocysteine.models.base import CYPModel
from selenocysteine.models.decision_tree import DecisionTree
from selenocysteine.models.ridge import Ridge
from selenocysteine.models.random_forest import RandomForest
from selenocysteine.models.gbm import LightGBM
from selenocysteine.models.XGBoost import XGBoost
from selenocysteine.models.knn import KNN
from selenocysteine.models.TabPFN import TabPFN

REGISTRY: dict[str, type[CYPModel]] = {
    DecisionTree.name: DecisionTree,
    Ridge.name: Ridge,
    RandomForest.name: RandomForest,
    LightGBM.name: LightGBM,
    XGBoost.name: XGBoost,
    KNN.name: KNN,
    TabPFN.name: TabPFN,
}

__all__ = ["CYPModel", "REGISTRY"]
