from sklearn.neighbors import KNeighborsClassifier

from .base_model import BaseModel


class CupidKNN(BaseModel):
    """Experimental K-nearest-neighbors compatibility classifier."""

    def __init__(self, n_neighbors=5, weights="uniform", metric="minkowski", p=2, n_jobs=1):
        super().__init__("K-Nearest Neighbors")
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self.p = p
        self.n_jobs = n_jobs
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric,
            p=p,
            n_jobs=n_jobs,
        )

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self
