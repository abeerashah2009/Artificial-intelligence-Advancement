import json
import urllib.request

import torch
from torchvision import datasets, transforms

from common import DATA_DIR, build_transforms
from models import CNN

raw = datasets.FashionMNIST(
    DATA_DIR,
    train=False,
    download=True,
    transform=transforms.ToTensor(),
)

normalised = datasets.FashionMNIST(
    DATA_DIR,
    train=False,
    download=True,
    transform=build_transforms(False),
)

model = CNN()
model.load_state_dict(
    torch.load("models/cnn_best.pt", weights_only=True)
)
model.eval()

agree = 0
mismatches = []

for i in range(50):
    pixels = raw[i][0].flatten().tolist()
    payload = json.dumps({"pixels": pixels}).encode()

    request = urllib.request.Request(
        "http://localhost:8001/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=15) as response:
        api_result = json.loads(response.read())

    with torch.no_grad():
        local_pred = int(
            model(normalised[i][0].unsqueeze(0)).argmax(1).item()
        )

    api_pred = api_result["class_id"]

    if api_pred == local_pred:
        agree += 1
    else:
        mismatches.append({
            "index": i,
            "api": api_pred,
            "pytorch": local_pred,
        })

result = {
    "agree": agree,
    "total": 50,
    "agreement_percent": agree / 50 * 100,
    "minimum_required_percent": 98.0,
    "status": "PASS" if agree >= 49 else "FAIL",
    "mismatches": mismatches,
}

with open("results/api_agreement_int8.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))

assert agree >= 49, "INT8 API agreement below 98%"
