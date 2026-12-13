# Lab 24: Basic Image Classification (Concept)

## Objectives
- Understand CNN image classification.
- Explore the MNIST handwritten digit dataset.
- Build and evaluate a basic CNN.

## Environment
- Ubuntu 24.04
- Python 3.12
- TensorFlow 2.17.0
- Keras 3.16.0
- NumPy and Matplotlib

## Task 1: CNN Concepts
Studied convolution, pooling, feature extraction,
fully connected layers and softmax classification.
Concept notes are saved in evidence/task1_cnn_concepts.txt.

## Task 2: MNIST Dataset
Loaded 60,000 training images and 10,000 test images.
Images are 28x28 grayscale pixels.
Saved a sample image as sample.png.

## Task 3: CNN Classification
Normalized images and added a channel dimension.
Built a CNN using Conv2D, MaxPooling2D, Flatten
and Dense layers.
Trained on 5,000 images for one epoch.
Evaluated the model on 10,000 test images.

## Evidence
- evidence/task1_cnn_concepts.txt
- evidence/dataset_exploration.txt
- evidence/cnn_training.log
- sample.png

## Run
source venv/bin/activate
python explore.py
python classify.py

## Conclusion
Completed the basic image classification workflow:
dataset exploration, preprocessing, CNN construction,
training and evaluation using MNIST.
