"""Task 8 extension: Newton's method versus gradient descent and sklearn."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from mlmath.prep import Standardizer
from mlmath.linreg import train_test_split_idx, add_bias
from mlmath.logreg import LogisticRegressionGD
from mlmath.newton import fit_newton

FEATURES = ["tenure_months", "monthly_charge", "support_calls"]
df = pd.read_csv("data/churn.csv")
X = df[FEATURES].to_numpy(float)
y = df["churned"].to_numpy(float)

tr, te = train_test_split_idx(len(y), 0.2, seed=11)
sc = Standardizer().fit(X[tr])
Ztr = sc.transform(X[tr])
ytr = y[tr]

Xb = add_bias(Ztr)

print("===== NEWTON METHOD =====")
w_newton, n_iter = fit_newton(Xb, ytr, max_iter=50, tol=1e-12)

print("\n===== GRADIENT DESCENT =====")
gd = LogisticRegressionGD(lr=1.0, epochs=100000, tol=1e-15).fit(Ztr, ytr)

print("\n===== SKLEARN CROSS-CHECK =====")
sk = LogisticRegression(penalty=None, max_iter=10000, tol=1e-10)
sk.fit(Ztr, ytr)
w_sk = np.r_[sk.intercept_, sk.coef_.ravel()]

diff_gd = float(np.max(np.abs(w_newton - gd.w_)))
diff_sk = float(np.max(np.abs(w_newton - w_sk)))

from mlmath.logreg import sigmoid
p = sigmoid(Xb @ w_newton)
grad_final = Xb.T @ (p - ytr) / len(ytr)

print(f"Newton iterations: {n_iter}")
print(f"Max coefficient difference vs GD: {diff_gd:.3e}")
print(f"Max coefficient difference vs sklearn: {diff_sk:.3e}")
print(f"Final gradient norm: {np.linalg.norm(grad_final):.3e}")

assert n_iter < 10, f"Newton took {n_iter} iterations"
assert diff_gd < 1e-6, f"Newton/GD mismatch: {diff_gd}"
assert diff_sk < 1e-6, f"Newton/sklearn mismatch: {diff_sk}"
assert np.linalg.norm(grad_final) < 1e-10

print("NEWTON COMPARISON PASSED")
