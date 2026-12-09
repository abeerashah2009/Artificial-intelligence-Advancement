import json
import sys
from torchvision import datasets, transforms
from common import DATA_DIR

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0

ds = datasets.FashionMNIST(
    DATA_DIR,
    train=False,
    download=True,
    transform=transforms.ToTensor(),
)

img, label = ds[idx]
json.dump(
    {"pixels": img.flatten().tolist()},
    open("results/request.json", "w"),
)

print("Test image index:", idx)
print("Actual class ID:", label)
print("Pixel count:", img.numel())
print("Saved results/request.json")
