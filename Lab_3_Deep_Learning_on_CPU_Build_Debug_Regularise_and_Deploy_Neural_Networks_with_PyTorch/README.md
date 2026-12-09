# Deep Learning on CPU: PyTorch, Debugging, Regularisation and Deployment

## Overview

This lab demonstrates an end-to-end deep learning workflow using PyTorch on CPU. It covers tensors, autograd, data preparation, neural network training, debugging, regularisation, time-series forecasting, ONNX model export and API deployment.

## Environment

- OS: Ubuntu 24.04.5 LTS
- Python: 3.12
- Compute: CPU-only
- Framework: PyTorch
- Deployment: ONNX Runtime, FastAPI and Docker

## Tasks Completed

### Task 1 — Tensors, Autograd and Learning Rate
- Practised tensor operations and automatic differentiation.
- Implemented a linear regression exercise.

### Task 2 — Dataset and Data Inspection
- Prepared and inspected the Fashion-MNIST dataset.
- Generated a sample image grid.

### Task 3 — Training Engine and MLP
- Implemented a reusable training engine.
- Trained and evaluated an MLP baseline.

### Task 4 — CNN Architecture and Training
- Implemented and tested a CNN architecture.
- Trained the CNN and compared it with the MLP.

### Task 5 — Debugging and Overfitting
- Investigated broken training behaviour.
- Performed an overfit sanity check.
- Implemented and verified corrected training.

### Task 6 — Regularisation Experiments
- Compared training without regularisation.
- Tested dropout, weight decay and augmentation.
- Evaluated early stopping and validation performance.

### Task 7 — LSTM Forecasting
- Implemented an LSTM forecasting model.
- Compared its test error against a naive baseline.

### Task 8 — ONNX Export and Deployment
- Exported the CNN to ONNX.
- Verified PyTorch and ONNX output parity.
- Built a FastAPI prediction service.
- Deployed the service using Docker.
- Tested API predictions against the local model.
- Completed an INT8 quantisation and deployment extension.

## Results

### Fashion-MNIST Models

| Model | Test Accuracy | Parameters |
|---|---:|---:|
| MLP | 87.45% | 235,146 |
| CNN | 89.85% | 421,834 |

### LSTM Forecasting

- LSTM test MSE: 0.0142236
- Naive baseline test MSE: 0.0264452
- Best validation MSE: 0.0138575

### ONNX and INT8 Deployment

- FP32 ONNX maximum absolute difference: 0.00000286
- FP32 API agreement: 100% (50/50 images)
- INT8 API agreement: 100% (50/50 images)
- FP32 accuracy: 89.85%
- INT8 accuracy: 89.84%
- INT8 model size reduction: approximately 3.49x
- INT8 release gate: PASS

## API Endpoints

The FP32 service uses port 8000.

The INT8 service uses port 8001.

- `GET /health` — checks service health.
- `POST /predict` — returns a Fashion-MNIST prediction.

## Project Structure

- `evidence/` — task-by-task evidence and verification records.
- `results/` — training metrics, experiment results and API reports.
- `models/` — saved PyTorch and ONNX models.
- `serve/` — FP32 FastAPI deployment.
- `serve-int8/` — INT8 FastAPI deployment.
- Python scripts — training, evaluation, debugging, export and verification.

## Reproducibility

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run the project scripts from the lab directory. The evidence folder contains the recorded task outputs and verification results.
