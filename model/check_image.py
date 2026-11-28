import pandas as pd
from PIL import Image
from io import BytesIO

df = pd.read_parquet(
    "dataset/train-00000-of-00001.parquet"
)

# Ambil gambar pertama
image_data = df.iloc[0]["image"]

# Decode binary image
image_bytes = image_data["bytes"]

image = Image.open(
    BytesIO(image_bytes)
).convert("RGB")

print("Image format:", image.format)
print("Image size:", image.size)
print("Image mode:", image.mode)

# Simpan untuk preview
image.save("sample_image.jpg")

print("Gambar berhasil disimpan!")