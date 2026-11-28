from io import BytesIO

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

from model.labels import CLASSES, caption_to_label, is_orange


def load_frame(split: str) -> pd.DataFrame:
    df = pd.read_parquet(f"dataset/{split}-00000-of-00001.parquet")
    df = df[df["text"].map(is_orange)].reset_index(drop=True)
    df["label"] = df["text"].map(caption_to_label).map(CLASSES.index)
    return df


class OrangeDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df, self.transform = df.reset_index(drop=True), transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(BytesIO(row["image"]["bytes"])).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])
