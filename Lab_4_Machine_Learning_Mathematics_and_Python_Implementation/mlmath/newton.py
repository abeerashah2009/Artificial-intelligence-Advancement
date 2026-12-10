"""Newton's method (IRLS) for logistic regression."""
import numpy as np
from mlmath.logreg import sigmoid


def fit_newton(Xb, y, l2=0.0, max_iter=50, tol=1e-12):
    Xb = np.asarray(Xb, dtype=float)
    y = np.asarray(y, dtype=float)

    n, p = Xb.shape
    w = np.zeros(p)

    # A dense p-by-p Hessian needs O(p^2) memory and O(p^3)
    # solve time, making this approach impractical near 10^5 features.
    penalty = np.eye(p)
    penalty[0, 0] = 0.0

    for iteration in range(1, max_iter + 1):
        prob = sigmoid(Xb @ w)
        grad = Xb.T @ (prob - y) / n + l2 * (penalty @ w)

        weights = prob * (1.0 - prob)
        H = (Xb.T * weights) @ Xb / n + l2 * penalty

        step = np.linalg.solve(H, grad)
        w = w - step

        grad_norm = float(np.linalg.norm(grad))
        print(f"Newton iteration {iteration:2d}: ||grad|| = {grad_norm:.3e}")

        if np.linalg.norm(step) < tol:
            break

    return w, iteration
