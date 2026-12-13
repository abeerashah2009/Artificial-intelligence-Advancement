import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import keras
from keras import layers
from keras.callbacks import EarlyStopping
from keras.datasets import mnist
from keras.regularizers import l2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

keras.utils.set_random_seed(0)

(X_train, y_train), (X_val, y_val) = mnist.load_data()
X_train, y_train = X_train[:20000], y_train[:20000]

X_train = X_train.reshape(-1, 784).astype("float32") / 255
X_val = X_val.reshape(-1, 784).astype("float32") / 255

y_train = keras.utils.to_categorical(y_train, 10)
y_val = keras.utils.to_categorical(y_val, 10)

def build(reg=None):
    model = keras.Sequential([
        keras.Input(shape=(784,)),
        layers.Dense(512, activation="relu", kernel_regularizer=reg),
        layers.Dense(10, activation="softmax")
    ])
    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model

def stopper():
    return EarlyStopping(monitor="val_loss", patience=3,
                         restore_best_weights=True)

print("===== MODEL WITHOUT L2 =====")
model = build()
history = model.fit(
    X_train, y_train, validation_data=(X_val, y_val),
    epochs=60, batch_size=256, callbacks=[stopper()], verbose=2
)

print("===== MODEL WITH L2 =====")
model_reg = build(l2(0.01))
history_reg = model_reg.fit(
    X_train, y_train, validation_data=(X_val, y_val),
    epochs=60, batch_size=256, callbacks=[stopper()], verbose=2
)

for name, h in [("Without L2", history), ("With L2", history_reg)]:
    losses = h.history["val_loss"]
    best = int(np.argmin(losses))
    print(
        f"{name}: epochs={len(losses)}, best_epoch={best+1}, "
        f"val_loss={losses[best]:.4f}, "
        f"val_accuracy={h.history['val_accuracy'][best]:.4f}"
    )

plt.plot(history.history["val_loss"])
plt.plot(history_reg.history["val_loss"])
plt.title("Validation Loss: Early Stopping and L2")
plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.legend(["Without L2", "With L2"])
plt.savefig("val_loss.png")
print("Plot saved: val_loss.png")
