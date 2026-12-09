"""Compare NumPy gradient descent with scikit-learn logistic regression."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from mlkit.features import build_preprocessor
from mlkit.gd_logreg import GDLogisticRegression
from mlkit.train import load_xy, split


def main():
    X, y = load_xy()
    X_train, X_test, y_train, y_test = split(X, y)

    prep = build_preprocessor()
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)

    gd = GDLogisticRegression(lr=0.1, n_iter=2000, l2=0.001)
    gd.fit(X_train_t, y_train)

    sklearn_model = LogisticRegression(max_iter=1000)
    sklearn_model.fit(X_train_t, y_train)

    gd_auc = roc_auc_score(y_test, gd.predict_proba(X_test_t)[:, 1])
    sklearn_auc = roc_auc_score(
        y_test, sklearn_model.predict_proba(X_test_t)[:, 1]
    )

    print(f"NumPy GD test ROC AUC: {gd_auc:.4f}")
    print(f"sklearn test ROC AUC:  {sklearn_auc:.4f}")
    print(f"GD first recorded loss: {gd.loss_history_[0]:.6f}")
    print(f"GD final recorded loss: {gd.loss_history_[-1]:.6f}")
    print(f"GD loss records: {len(gd.loss_history_)}")

    Path("reports/figures").mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(
        range(100, 100 * len(gd.loss_history_) + 1, 100),
        gd.loss_history_,
        label="NumPy GD training loss",
    )
    plt.xlabel("Iteration")
    plt.ylabel("Log loss")
    plt.title("Gradient Descent Logistic Regression")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/gd_loss.png", dpi=100)
    plt.close()

    print("Saved reports/figures/gd_loss.png")


if __name__ == "__main__":
    main()
