import json
from io import BytesIO

import torch
from PIL import Image

from model.preprocessing import test_transform
from model.resnet import create_model

CKPT = "model/best_model.pth"
CLASSES_FILE = "model/classes.json"

_device = "cuda" if torch.cuda.is_available() else "cpu"
_model = None
_classes: list[str] = []


def load_model():
    global _model, _classes
    with open(CLASSES_FILE) as f:
        _classes = json.load(f)
    m = create_model(len(_classes), pretrained=False)
    m.load_state_dict(torch.load(CKPT, map_location=_device))
    _model = m.to(_device).eval()


def predict(data: bytes) -> dict:
    img = Image.open(BytesIO(data)).convert("RGB")
    x = test_transform(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        probs = torch.softmax(_model(x), dim=1)[0].cpu().tolist()
    i = max(range(len(probs)), key=probs.__getitem__)
    return {
        "label": _classes[i],
        "confidence": probs[i],
        "probabilities": dict(zip(_classes, probs)),
    }
