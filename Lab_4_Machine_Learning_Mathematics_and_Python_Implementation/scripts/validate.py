"""Final validation for the Machine Learning Mathematics lab."""
import json
import subprocess
from pathlib import Path
from importlib.metadata import version

checks = []

def check(name, condition):
    checks.append((name, bool(condition)))
    print(f"[{'PASS' if condition else 'FAIL'}] {name}")

def load_json(path):
    return json.loads(Path(path).read_text())

# 1. Pinned package versions
expected = {
    "numpy": "1.26.4",
    "scipy": "1.13.1",
    "pandas": "2.2.2",
    "scikit-learn": "1.5.1",
    "matplotlib": "3.8.4",
    "joblib": "1.4.2",
    "pytest": "8.2.2",
}
check("Pinned package versions",
      all(version(k) == v for k, v in expected.items()))

# 2. Task 1
d = load_json("outputs/task1.json")
check("Task 1 data and diagnostics",
      d["rank"] == 5 and d["cond_std"] < d["cond_raw"]
      and Path("data/housing_clean.csv").exists())

# 3. Task 2
d = load_json("outputs/task2_ols.json")
check("Task 2 least squares",
      d["max_diff_sklearn"] < 1e-6
      and d["residual_orthogonality"] < 1e-10)

# 4. Task 3
d = load_json("outputs/task3_gd.json")
check("Task 3 gradient descent",
      d["grad_rel_error"] < 1e-6
      and d["max_diff_vs_ols"] < 1e-6
      and Path("outputs/gd_lr_sweep.png").exists())

# 5. Task 4
d = load_json("outputs/task4_logreg.json")
check("Task 4 logistic regression",
      d["max_diff_sklearn_noreg"] < 1e-4
      and Path("outputs/churn_test_scores.csv").exists())

# 6. Task 5
d = load_json("outputs/task5_metrics.json")
check("Task 5 classification metrics and ROC",
      d["cm_equal"] and abs(d["auc_trapezoid"] - d["auc_sklearn"]) < 1e-8
      and Path("outputs/roc_churn.png").exists())

# 7. Task 6
d = load_json("outputs/task6_ridge.json")
check("Task 6 ridge and cross-validation",
      d["norm_monotone"] and d["max_diff_sklearn"] < 1e-8
      and Path("outputs/bias_variance.png").exists())

# 8. Task 7
d = load_json("outputs/task7_pca.json")
check("Task 7 PCA",
      d["max_ratio_diff"] < 1e-8
      and d["orthonormal_err"] < 1e-8
      and Path("outputs/pca_digits.png").exists())

# 9. Task 8 pipeline, model, CLI and Newton
d = load_json("outputs/churn_metrics.json")
check("Task 8 production pipeline and Newton",
      Path("models/churn_model.joblib").exists()
      and Path("outputs/scored.csv").exists()
      and Path("evidence/task8-production-pipeline-cli-tests-newton.txt").exists()
      and d["max_prob_diff"] < 1e-5)

# 10. Complete unit test suite
result = subprocess.run(
    ["python", "-m", "pytest", "-q", "tests"],
    text=True, capture_output=True
)
print(result.stdout)
if result.stderr:
    print(result.stderr)
check("Complete pytest suite", result.returncode == 0)

passed = sum(ok for _, ok in checks)
print(f"\nFINAL RESULT: {passed}/{len(checks)} checks passed")
if passed != len(checks):
    raise SystemExit(1)
