# Lab 23: Early Stopping and Model Regularization

## Objectives
- Implement Early Stopping in Keras.
- Apply L2 regularization.
- Compare validation accuracy and overfitting.

## Environment
- Ubuntu 24.04
- Python virtual environment
- TensorFlow 2.17.0
- Keras 3.16.0
- MNIST dataset
- CPU training

## Task 1: Early Stopping
Implemented Keras EarlyStopping to monitor validation loss.
Used patience=3 and restore_best_weights=True.

## Task 2: L2 Regularization
Applied L2 regularization with coefficient 0.01
to the Dense layer and trained a second model.

## Task 3: Performance Analysis
Used 20,000 training images and 10,000 validation images.
Compared both models using validation loss and accuracy.
Saved the comparison graph as val_loss.png.

## Evidence
- evidence/training.log
- val_loss.png

## Run Instructions
source venv/bin/activate
python train.py

## Conclusion
Early stopping helps control overfitting by stopping training
when validation loss no longer improves.
L2 regularization penalizes large weights and can improve
generalization. Both techniques were evaluated using MNIST.
