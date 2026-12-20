"""AdaBoost wrapper for the Cupid Matchmaking project.
Implements the same BaseModel interface as the other classifiers.
"""

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

from .base_model import BaseModel


class CupidAdaBoost(BaseModel):
    """AdaBoost Classifier for Cupid Matchmaking Compatibility.

    Uses shallow decision trees (decision stumps by default, ``max_depth=1``)
    as weak learners, providing an adaptive boosting baseline alongside
    Random Forest (bagging) and XGBoost (gradient boosting).
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.5,
        max_depth: int = 1,
        random_state: int = 42,
    ):
        super().__init__("AdaBoost")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        base_tree = DecisionTreeClassifier(
            max_depth=self.max_depth,
            random_state=self.random_state,
        )
        self.model = AdaBoostClassifier(
            estimator=base_tree,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
        )

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def get_feature_importances(self):
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
        return self.model.feature_importances_
