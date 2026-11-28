
import pandas as pd

df = pd.read_parquet("dataset/train-00000-of-00001.parquet")

print("===== SHAPE =====")
print(df.shape)

print("\n===== COLUMNS =====")
print(df.columns.tolist())

print("\n===== INFO =====")
print(df.info())

print("\n===== FIRST ROW =====")
print(df.iloc[0])

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== SAMPLE VALUES =====")

for col in df.columns:
    value = df[col].iloc[0]

    print(f"\nColumn: {col}")
    print("Type:", type(value))

    if isinstance(value, dict):
        print("Keys:", value.keys())
    else:
        print("Value:", str(value)[:150])
