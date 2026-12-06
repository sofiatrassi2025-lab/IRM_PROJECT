from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class IXIMRISliceDataset(Dataset):
    def __init__(self, splits_csv, slices_dir, split="train"):
        df = pd.read_csv(splits_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.slices_dir = Path(slices_dir)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        fname = self.df.loc[idx, "slice_file"]
        arr = np.load(self.slices_dir / fname).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0)  # Forme (1, 128, 128)

def get_dataloaders(
    splits_csv="/content/drive/MyDrive/Projet_IRM/slices_splits.csv",
    slices_dir="/content/slices_128",
    batch_size=32,
    num_workers=2,
):
    train_ds = IXIMRISliceDataset(splits_csv, slices_dir, split="train")
    val_ds = IXIMRISliceDataset(splits_csv, slices_dir, split="val")
    test_ds = IXIMRISliceDataset(splits_csv, slices_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader, test_loader
