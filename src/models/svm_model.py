# src/models/svm_model.py
"""Support Vector Machine wrapper for the Cupid project.
Implements the same BaseModel interface as the other classifiers.
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from .base_model import BaseModel


class CupidSVM(BaseModel):
    """SVM classifier for Cupid Matchmaking Compatibility.

    When ``probability=True``, probabilities are computed via
    ``CalibratedClassifierCV(SVC(...), ensemble=False)`` instead of the
    deprecated ``SVC(probability=True)`` parameter (deprecated in
    scikit-learn 1.9, removed in 1.11).
    """

    def __init__(
        self,
        C: float = 1.0,
        kernel: str = "rbf",
        gamma: str = "scale",
        probability: bool = True,
        random_state: int = 42,
        calibration_cv: int = 3,
        calibration_method: str = "sigmoid",
        **kwargs,
    ):
        super().__init__("SVM")
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.probability = probability
        self.random_state = random_state
        self.calibration_cv = calibration_cv
        self.calibration_method = calibration_method
        self.kwargs = kwargs

        svc_params = {
            "C": self.C,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "random_state": self.random_state,
        }
        svc_params.update(self.kwargs)
        base_svc = SVC(**svc_params)

        if self.probability:
            self.model = CalibratedClassifierCV(
                estimator=base_svc,
                method=self.calibration_method,
                cv=self.calibration_cv,
                ensemble=False,
            )
        else:
            self.model = base_svc

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self
