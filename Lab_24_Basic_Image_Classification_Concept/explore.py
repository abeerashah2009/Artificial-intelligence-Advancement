import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from keras.datasets import mnist

(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

print("Training data shape:", train_images.shape)
print("Test data shape:", test_images.shape)
print("Image dimensions:", train_images[0].shape)
print("Pixel range:", train_images.min(), train_images.max())
print("First image label:", train_labels[0])

plt.imshow(train_images[0], cmap="gray")
plt.title(f"MNIST Digit: {train_labels[0]}")
plt.axis("off")
plt.savefig("sample.png")
