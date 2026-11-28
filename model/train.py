"""Jalankan dari root project:  python -m model.train"""
import json

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.dataset import OrangeDataset, load_frame
from model.labels import CLASSES
from model.preprocessing import test_transform, train_transform
from model.resnet import create_model

EPOCHS, BATCH, LR = 15, 16, 1e-3
CKPT = "model/best_model.pth"


def run_epoch(model, loader, device, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)
    loss_sum, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, correct / n


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = load_frame("train")
    tr_df, va_df = train_test_split(
        df, test_size=0.2, stratify=df["label"], random_state=42
    )
    tr = DataLoader(OrangeDataset(tr_df, train_transform), BATCH, shuffle=True)
    va = DataLoader(OrangeDataset(va_df, test_transform), BATCH)

    model = create_model(len(CLASSES)).to(device)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best = 0.0
    for ep in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, tr, device, criterion, optimizer)
        vl, va_acc = run_epoch(model, va, device, criterion)
        print(f"ep {ep:02d} | train {tl:.3f}/{ta:.3f} | val {vl:.3f}/{va_acc:.3f}")
        if va_acc > best:
            best = va_acc
            torch.save(model.state_dict(), CKPT)

    with open("model/classes.json", "w") as f:
        json.dump(CLASSES, f)
    print(f"Selesai. Best val acc {best:.3f} -> {CKPT}")


if __name__ == "__main__":
    main()
