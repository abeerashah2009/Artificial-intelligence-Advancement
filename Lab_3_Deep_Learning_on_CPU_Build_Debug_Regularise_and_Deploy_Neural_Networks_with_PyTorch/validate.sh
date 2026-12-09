#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "===== LAB VALIDATION STARTED ====="

echo
echo "===== REQUIRED FILES ====="

python - <<'PY'
from pathlib import Path

files = [
    "README.md",
    "models/cnn_best.pt",
    "models/cnn.onnx",
    "models/cnn_int8.onnx",
    "models/lstm_forecaster.pt",
    "results/linreg.json",
    "results/mlp_metrics.json",
    "results/cnn_metrics.json",
    "results/lstm_metrics.json",
    "results/onnx_parity.json",
    "results/int8_release_gate.json",
    "results/api_agreement.json",
    "results/api_agreement_int8.json",
    "serve/app.py",
    "serve-int8/app.py",
]

for name in files:
    path = Path(name)
    assert path.is_file() and path.stat().st_size > 0, f"Missing: {name}"
    print(f"PASS: {name}")
PY

echo
echo "===== TASK EVIDENCE ====="

for task in {1..8}; do
    count=$(find evidence -maxdepth 1 -type f -name "task${task}-*" | wc -l)
    test "$count" -gt 0
    echo "PASS: Task $task ($count evidence files)"
done

echo
echo "===== JSON AND METRICS ====="

python - <<'PY'
import json
from pathlib import Path

for path in sorted(Path("results").glob("*.json")):
    json.loads(path.read_text())
print("PASS: All result JSON files")

parity = json.loads(Path("results/onnx_parity.json").read_text())
assert parity["max_abs_diff"] < 0.0001
print("PASS: ONNX parity")

gate = json.loads(Path("results/int8_release_gate.json").read_text())
assert gate["status"] == "PASS"
assert gate["accuracy_drop_percentage_points"] <= 1
assert gate["size_reduction_ratio"] >= 2
assert gate["latency_ratio_int8_over_fp32"] <= 1.2
assert gate["int8_initializer_count"] >= 1
print("PASS: INT8 release gate")

for name in ("api_agreement.json", "api_agreement_int8.json"):
    report = json.loads(Path("results", name).read_text())
    assert report["total"] == 50
    assert report["agreement_percent"] >= 98
    assert not report["mismatches"]
    print(f"PASS: {name}")
PY

echo
echo "===== PYTHON SYNTAX ====="

python - <<'PY'
import ast
from pathlib import Path

files = [
    "autograd_linreg.py",
    "buggy_train.py",
    "common.py",
    "engine.py",
    "experiments.py",
    "export_onnx.py",
    "fixed_train.py",
    "inspect_data.py",
    "lstm_forecast.py",
    "make_request.py",
    "models.py",
    "overfit_batch.py",
    "quantize_onnx.py",
    "tensors.py",
    "test_cnn_shapes.py",
    "train_cnn.py",
    "train_mlp.py",
    "verify_api.py",
    "verify_api_int8.py",
    "verify_int8_release.py",
]

for name in files:
    ast.parse(Path(name).read_text(), filename=name)

print(f"PASS: Python syntax ({len(files)} files)")
PY

echo
echo "===== VALIDATION COMPLETE: PASS ====="
