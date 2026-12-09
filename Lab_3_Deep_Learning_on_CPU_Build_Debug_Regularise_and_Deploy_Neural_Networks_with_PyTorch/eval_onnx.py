import json
import os
import time
import numpy as np
import onnxruntime as ort
from common import get_loaders

_, _, test_loader = get_loaders(batch_size=128)

models = {
    "fp32": "models/cnn.onnx",
    "int8": "models/cnn_int8_matmul_test.onnx",
}

results = {}

for name, path in models.items():
    session = ort.InferenceSession(
        path,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    correct = 0
    total = 0

    for images, labels in test_loader:
        outputs = session.run(
            [output_name],
            {input_name: images.numpy().astype(np.float32)},
        )[0]
        predictions = outputs.argmax(axis=1)
        correct += int((predictions == labels.numpy()).sum())
        total += len(labels)

    accuracy = correct / total * 100

    sample = next(iter(test_loader))[0][:1].numpy().astype(np.float32)

    for _ in range(20):
        session.run([output_name], {input_name: sample})

    timings = []
    for _ in range(200):
        start = time.perf_counter()
        session.run([output_name], {input_name: sample})
        timings.append((time.perf_counter() - start) * 1000)

    latency = float(np.mean(timings))
    size_mb = os.path.getsize(path) / 1e6

    results[name] = {
        "model": path,
        "accuracy_percent": accuracy,
        "latency_batch1_ms": latency,
        "size_mb": size_mb,
        "test_samples": total,
    }

    print(f"\n{name.upper()}")
    print(f"Accuracy: {accuracy:.3f}%")
    print(f"Batch-1 latency: {latency:.4f} ms")
    print(f"Size: {size_mb:.3f} MB")
    print(f"Test samples: {total}")

os.makedirs("results", exist_ok=True)
with open("results/onnx_int8_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

fp32 = results["fp32"]
int8 = results["int8"]

print("\n===== COMPARISON =====")
print(f"Accuracy drop: {fp32['accuracy_percent'] - int8['accuracy_percent']:.3f} percentage points")
print(f"Size reduction: {fp32['size_mb'] / int8['size_mb']:.2f}x")
print(f"Latency ratio INT8/FP32: {int8['latency_batch1_ms'] / fp32['latency_batch1_ms']:.2f}x")
print("Saved: results/onnx_int8_comparison.json")
