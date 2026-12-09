import json
import shutil
import onnx
from collections import Counter
from onnx import TensorProto

with open("results/onnx_int8_comparison.json") as f:
    results = json.load(f)

fp32 = results["fp32"]
int8 = results["int8"]

accuracy_drop = fp32["accuracy_percent"] - int8["accuracy_percent"]
size_ratio = fp32["size_mb"] / int8["size_mb"]
latency_ratio = int8["latency_batch1_ms"] / fp32["latency_batch1_ms"]

model = onnx.load(int8["model"])
onnx.checker.check_model(model)

types = Counter(
    TensorProto.DataType.Name(t.data_type)
    for t in model.graph.initializer
)

assert types.get("INT8", 0) > 0, "No INT8 initializers found"
assert accuracy_drop <= 1.0, f"Accuracy drop too high: {accuracy_drop}"
assert size_ratio >= 2.0, f"Size reduction insufficient: {size_ratio}"
assert latency_ratio <= 1.2, f"Latency ratio too high: {latency_ratio}"

shutil.copy2(int8["model"], "models/cnn_int8.onnx")

gate = {
    "status": "PASS",
    "accuracy_drop_percentage_points": accuracy_drop,
    "size_reduction_ratio": size_ratio,
    "latency_ratio_int8_over_fp32": latency_ratio,
    "int8_initializer_count": types.get("INT8", 0),
    "fp32_accuracy_percent": fp32["accuracy_percent"],
    "int8_accuracy_percent": int8["accuracy_percent"],
    "fp32_size_mb": fp32["size_mb"],
    "int8_size_mb": int8["size_mb"],
    "fp32_latency_ms": fp32["latency_batch1_ms"],
    "int8_latency_ms": int8["latency_batch1_ms"],
}

with open("results/int8_release_gate.json", "w") as f:
    json.dump(gate, f, indent=2)

print("INT8 release gate: PASS")
print(json.dumps(gate, indent=2))
print("Official model: models/cnn_int8.onnx")
