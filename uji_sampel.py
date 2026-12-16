import csv
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from api import inference

LABELS = ["ripe", "unripe", "rotten"]  # urutan tabel laporan

inference.load_model()
rows, actual, predicted = [], [], []
for label in LABELS:
    for path in sorted(Path("sampel", label).glob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        start = time.perf_counter()
        result = inference.predict(path.read_bytes())
        seconds = time.perf_counter() - start
        actual.append(label)
        predicted.append(result["label"])
        rows.append([len(rows) + 1, path.name, label, result["label"],
                     f"{result['confidence'] * 100:.2f}", f"{seconds:.3f}",
                     "Benar" if label == result["label"] else "Salah"])

if not rows:
    raise SystemExit("Tidak ada foto di folder sampel/.")

with open("hasil_uji.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["No", "Sampel", "Aktual", "Prediksi", "Confidence (%)",
                     "Waktu inferensi (detik)", "Status"])
    writer.writerows(rows)

p, r, f1, _ = precision_recall_fscore_support(
    actual, predicted, labels=LABELS, average="macro", zero_division=0)
print(f"Jumlah sampel : {len(rows)}")
print("Confusion matrix (baris=aktual, kolom=prediksi):", LABELS)
print(confusion_matrix(actual, predicted, labels=LABELS))
print(f"Accuracy      : {accuracy_score(actual, predicted):.2%}")
print(f"Precision     : {p:.2%}")
print(f"Recall        : {r:.2%}")
print(f"F1-Score      : {f1:.2%}")