import json
import os
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)

def load(path):
    with open(path) as f:
        return json.load(f)

checks = []

def check(name, condition, detail=""):
    status = bool(condition)
    checks.append(status)
    print(f"[{'PASS' if status else 'FAIL'}] {name}" +
          (f" — {detail}" if detail else ""))

# 1. Autograd and analytical gradients
r = load("runs/task1_autograd.json")
check("Task 1: autograd gradients",
      r["max_grad_diff"] < 1e-10 and
      abs(r["w"][0] - 2.0) < 0.01 and
      abs(r["w"][1] + 3.0) < 0.01 and
      abs(r["w"][2] - 0.5) < 0.01 and
      r["final_loss"] < 0.001,
      f"max gradient difference={r['max_grad_diff']:.2e}")

# 2. Data pipeline
r = load("runs/task2_data.json")
check("Task 2: data pipeline",
      r["sizes"] == {"train": 55000, "val": 5000, "test": 10000}
      and abs(r["mean"] - 0.2859) < 0.001
      and abs(r["std"] - 0.3529) < 0.001
      and len(r["class_counts"]) == 10,
      f"train/val/test={r['sizes']}")

# 3. MLP training engine
r = load("runs/mlp_result.json")
check("Task 3: MLP baseline",
      r["params"] == 235146 and r["test_acc"] >= 0.85,
      f"test accuracy={r['test_acc']:.4f}")

# 4. Training failure diagnosis
r = load("runs/task4_fixed.json")
check("Task 4: training fixes",
      r["val_acc"] >= 0.82 and r["eval_deterministic"] is True,
      f"validation accuracy={r['val_acc']:.4f}")

# 5. Regularisation
r = load("runs/regularization.json")
check("Task 5: regularisation",
      r["dropout_wd"]["gap"] < r["no_reg"]["gap"]
      and r["no_reg"]["final_val_loss"] >
          1.2 * r["no_reg"]["best_val_loss"]
      and r["early_stopping"]["stopped_epoch"] < 40,
      f"gap reduced {r['no_reg']['gap']:.4f} -> {r['dropout_wd']['gap']:.4f}")

# 6. CNN and error analysis
r = load("runs/cnn_result.json")
check("Task 6: CNN evaluation",
      r["params"] == 218682 and r["test_acc"] >= 0.90
      and len(r["per_class_acc"]) == 10
      and len(r["most_confused"]) == 3
      and r["test_acc"] > load("runs/mlp_result.json")["test_acc"],
      f"CNN test accuracy={r['test_acc']:.4f}")

# 7. LSTM sequence modelling
r = load("runs/lstm_result.json")
check("Task 7: LSTM forecast",
      r["test_mse"] < 0.02 and r["test_mse"] < 0.6 * r["naive_mse"],
      f"LSTM MSE={r['test_mse']:.4f}, naive={r['naive_mse']:.4f}")

# 8. TorchScript and ONNX exports
r = load("runs/export_result.json")
files_ok = all(os.path.isfile(p) for p in (
    "models/cnn_best.pt", "models/cnn_ts.pt", "models/cnn.onnx"
))
check("Task 8: model exports",
      files_ok and r["diff_torchscript"] < 1e-5
      and r["diff_onnx"] < 1e-4
      and r["onnx_test_acc"] >= 0.90
      and r["ort_ms"] < r["torch_ms"],
      f"ONNX accuracy={r['onnx_test_acc']:.4f}, "
      f"latency Torch={r['torch_ms']:.3f}ms / ORT={r['ort_ms']:.3f}ms")

# 9. Live REST API: health, prediction and invalid-input handling
api_ok = False
try:
    with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as response:
        health = json.loads(response.read())
    with open("runs/sample_0.json") as f:
        payload = f.read().encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=10) as response:
        prediction = json.loads(response.read())
    invalid_req = urllib.request.Request(
        "http://127.0.0.1:8000/predict",
        data=b'{"pixels":[1,2,3]}',
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        urllib.request.urlopen(invalid_req, timeout=5)
        invalid_status = 200
    except urllib.error.HTTPError as e:
        invalid_status = e.code

    api_ok = (
        health.get("status") == "ok"
        and health.get("model") == "cnn.onnx"
        and prediction.get("class_name") == "Ankle boot"
        and len(prediction.get("top3", [])) == 3
        and invalid_status == 422
    )
    api_detail = (
        f"health={health.get('status')}, prediction={prediction.get('class_name')}, "
        f"invalid input HTTP {invalid_status}"
    )
except Exception as e:
    api_detail = str(e)

check("Task 8: REST API", api_ok, api_detail)

print()
passed = sum(checks)
print(f"VALIDATION RESULT: {passed}/{len(checks)} checks passed")
if passed != len(checks):
    raise SystemExit(1)
print("ALL VALIDATION CHECKS PASSED")
