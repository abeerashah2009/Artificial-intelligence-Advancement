import os
from collections import Counter

import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

source = "models/cnn.onnx"
target = "models/cnn_int8.onnx"

quantize_dynamic(
    model_input=source,
    model_output=target,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["Gemm"],
    per_channel=True,
)

model = onnx.load(target)
onnx.checker.check_model(model)

ops = Counter(node.op_type for node in model.graph.node)
fp32_size = os.path.getsize(source)
int8_size = os.path.getsize(target)

print("INT8 ONNX checker: PASS")
print("Operators:", dict(ops))
print(f"FP32 size: {fp32_size / 1e6:.3f} MB")
print(f"INT8 size: {int8_size / 1e6:.3f} MB")
print(f"Size reduction: {fp32_size / int8_size:.2f}x")
