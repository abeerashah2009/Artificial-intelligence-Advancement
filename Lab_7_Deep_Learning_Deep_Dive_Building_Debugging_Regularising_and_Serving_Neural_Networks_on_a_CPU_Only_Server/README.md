# Deep Learning: Building, Debugging, Regularising and Serving Neural Networks

## Overview
Completed an end-to-end deep learning lab on a CPU-only Ubuntu server using PyTorch, Fashion-MNIST, ONNX Runtime and FastAPI.

## Environment
- OS: Ubuntu 24.04.5 LTS
- Python: 3.12.3
- PyTorch: 2.3.1+cpu
- CPU: 2 vCPUs
- RAM: 3.7 GiB
- CUDA: Not available
- Dataset: Fashion-MNIST

## Tasks Completed

### Task 1 — Tensors, Autograd and Manual Gradients
- Derived analytical MSE gradients.
- Compared analytical gradients with PyTorch autograd.
- Implemented manual gradient descent.
- Maximum gradient difference: `4.44e-16`.

### Task 2 — Reproducible Data Pipeline
- Created reusable Fashion-MNIST data pipeline.
- Training: 55,000 images.
- Validation: 5,000 images.
- Test: 10,000 images.
- Training mean: `0.2859`.
- Training standard deviation: `0.3529`.

### Task 3 — Training Engine and MLP Baseline
- Implemented reusable training and evaluation functions.
- Added checkpointing, gradient clipping, scheduler support and early stopping.
- Trainable parameters: `235,146`.
- Test accuracy: `88.22%`.

### Task 4 — Diagnosing Training Failures
- Compared sigmoid, ReLU and BatchNorm gradient flow.
- Reproduced and fixed training bugs.
- Verified deterministic evaluation.
- Validation accuracy: `83.40%`.

### Task 5 — Overfitting and Regularisation
- Compared no regularisation with dropout and weight decay.
- Tested early stopping and best-checkpoint restoration.
- Generalisation gap reduced from `0.1710` to `0.1245`.

### Task 6 — CNN, BatchNorm and Error Analysis
- Built a SmallCNN with BatchNorm and dropout.
- Used AdamW and cosine learning-rate scheduling.
- Evaluated confusion matrix and per-class accuracy.
- Trainable parameters: `218,682`.
- CNN test accuracy: `92.68%`.
- MLP baseline accuracy: `88.22%`.

### Task 7 — LSTM Sequence Modelling
- Generated a synthetic time series.
- Built chronological sequence windows.
- Trained an LSTM with gradient clipping.
- LSTM test MSE: `0.0130`.
- Naive baseline MSE: `0.0359`.

### Task 8 — Model Export and REST API
- Exported CNN to TorchScript and ONNX.
- ONNX opset: `17`.
- TorchScript maximum difference: `0.00`.
- ONNX maximum difference: `7.63e-06`.
- ONNX test accuracy: `92.68%`.
- PyTorch median latency: `0.813 ms`.
- ONNX Runtime median latency: `0.158 ms`.
- Created FastAPI health and prediction endpoints.
- Verified five sample predictions.
- Invalid inputs returned HTTP `422`.
- Completed 100 sequential API requests successfully.

## Project Structure

```text
.
├── src/
├── data/
├── models/
├── runs/
├── evidence/
├── requirements-lab.txt
└── validate.py
```

## Run the API

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Start the service:

```bash
python -m uvicorn serve:app --app-dir src --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d @runs/sample_0.json
```

## Validation

Run:

```bash
python validate.py
```

Result:

`VALIDATION RESULT: 9/9 checks passed`

`ALL VALIDATION CHECKS PASSED`

## Evidence and Results

- `evidence/` contains environment and task-by-task verification records.
- `runs/` contains metrics, training histories, sample payloads and learning curves.
- `models/` contains trained model checkpoints and exported models.

## Final Status

- All eight core tasks completed.
- All nine validation checks passed.
