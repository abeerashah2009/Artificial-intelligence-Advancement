"""Logistic regression implemented with NumPy full-batch gradient descent."""
import numpy as np

from mlkit.numops import log_loss, sigmoid


class GDLogisticRegression:
    def __init__(self, lr=0.1, n_iter=2000, l2=0.0):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.loss_history_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be 2D and have the same rows as y")

        n_samples, n_features = X.shape
        self.coef_ = np.zeros(n_features, dtype=float)
        self.intercept_ = 0.0
        self.loss_history_ = []

        for iteration in range(self.n_iter):
            probabilities = sigmoid(X @ self.coef_ + self.intercept_)
            error = probabilities - y

            dw = (X.T @ error) / n_samples + self.l2 * self.coef_
            db = np.mean(error)

            self.coef_ -= self.lr * dw
            self.intercept_ -= self.lr * db

            if (iteration + 1) % 100 == 0:
                updated = sigmoid(X @ self.coef_ + self.intercept_)
                loss = log_loss(y, updated)
                loss += (self.l2 / 2) * np.sum(self.coef_ ** 2)
                self.loss_history_.append(float(loss))

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        probabilities = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack((1 - probabilities, probabilities))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
