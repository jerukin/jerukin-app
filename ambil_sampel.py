from io import BytesIO
from pathlib import Path

from PIL import Image

from model.dataset import load_frame
from model.labels import CLASSES

PER_KELAS = 10

if list(Path("sampel").glob("*/*")):
    raise SystemExit("Folder sampel/ sudah berisi foto. Kosongkan dulu.")

df = load_frame("test")
for index, label in enumerate(CLASSES):
    group = df[df["label"] == index]
    chosen = group.sample(n=min(PER_KELAS, len(group)), random_state=42)
    folder = Path("sampel", label)
    folder.mkdir(parents=True, exist_ok=True)
    for i, row in chosen.iterrows():
        image = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB")
        image.save(folder / f"{label}_test{i:02d}.png")
    print(f"{label}: diambil {len(chosen)} dari {len(group)}")