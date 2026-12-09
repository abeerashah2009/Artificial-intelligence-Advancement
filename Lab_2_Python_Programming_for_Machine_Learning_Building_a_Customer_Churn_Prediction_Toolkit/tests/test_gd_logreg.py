import numpy as np

from mlkit.gd_logreg import GDLogisticRegression


def test_predict_proba_rows_sum_to_one():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])

    model = GDLogisticRegression(lr=0.1, n_iter=1000)
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (4, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_learns_linearly_separable_data():
    X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])

    model = GDLogisticRegression(lr=0.1, n_iter=2000)
    model.fit(X, y)

    accuracy = np.mean(model.predict(X) == y)
    assert accuracy > 0.95
