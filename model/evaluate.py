"""Jalankan dari root project:  python -m model.evaluate"""
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from model.dataset import OrangeDataset, load_frame
from model.labels import CLASSES
from model.preprocessing import test_transform
from model.resnet import create_model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_model(len(CLASSES), pretrained=False)
    model.load_state_dict(torch.load("model/best_model.pth", map_location=device))
    model.to(device).eval()

    loader = DataLoader(OrangeDataset(load_frame("test"), test_transform), 16)
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += model(x.to(device)).argmax(1).cpu().tolist()
            ys += y.tolist()
    print(classification_report(ys, ps, target_names=CLASSES, zero_division=0))
    print(confusion_matrix(ys, ps))


if __name__ == "__main__":
    main()
