import pandas as pd

df = pd.read_parquet(
    "dataset/train-00000-of-00001.parquet"
)

print("Total data:", len(df))

print("\nJumlah variasi text:")
print(df["text"].nunique())

print("\nDistribusi text:")
print(df["text"].value_counts())

