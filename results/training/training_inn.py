
# ==========================================
# TRAINING - LOSSLESS MRI COMPRESSION
# Responsable : Malak Gueddou
# ==========================================

import os
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

from architecture_inn import LosslessINNAutoencoder


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
BATCH_SIZE = 4
EPOCHS = 3
LEARNING_RATE = 0.001

DATASET_PATH = (
    "/content/drive/MyDrive/Brain_MRI_Compression_2D/"
    "IXI_T1_lossless.npz"
)

SAVE_DIR = (
    "/content/drive/MyDrive/Brain_MRI_Compression_2D/"
    "models"
)

os.makedirs(SAVE_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device :", device)


# ==========================================
# 2. CHARGEMENT DU DATASET
# ==========================================

class MRIDataset(Dataset):

    def __init__(self, path):
        self.data = np.load(path)
        self.keys = self.data.files

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        image = self.data[self.keys[idx]]
        image = np.asarray(image, dtype=np.float32)
        image = torch.from_numpy(image).unsqueeze(0)

        return image


dataset = MRIDataset(DATASET_PATH)

print("Nombre total d'images :", len(dataset))


# ==========================================
# 3. SEPARATION PAR SUJET
# ==========================================

subjects = sorted(set(
    key.split("_z")[0]
    for key in dataset.keys
))

random.shuffle(subjects)

n = len(subjects)

train_subjects = subjects[:int(0.70 * n)]
val_subjects = subjects[int(0.70 * n):int(0.85 * n)]
test_subjects = subjects[int(0.85 * n):]

train_indices = [
    i for i, key in enumerate(dataset.keys)
    if key.split("_z")[0] in train_subjects
]

val_indices = [
    i for i, key in enumerate(dataset.keys)
    if key.split("_z")[0] in val_subjects
]

test_indices = [
    i for i, key in enumerate(dataset.keys)
    if key.split("_z")[0] in test_subjects
]

print("Images d'entraînement :", len(train_indices))
print("Images de validation :", len(val_indices))
print("Images de test :", len(test_indices))


# Vérification de l'absence de chevauchement entre sujets

assert not (set(train_subjects) & set(val_subjects))
assert not (set(train_subjects) & set(test_subjects))
assert not (set(val_subjects) & set(test_subjects))


# ==========================================
# 4. CREATION DES DATALOADERS
# ==========================================

train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)
test_dataset = Subset(dataset, test_indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 5. INITIALISATION DU MODELE
# ==========================================

model = LosslessINNAutoencoder().to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("Modèle :", type(model).__name__)
print("Paramètres :", sum(
    p.numel() for p in model.parameters()
))
print("Optimiseur : Adam")
print("Learning rate :", LEARNING_RATE)
print("Fonction de perte : MSELoss")


# ==========================================
# 6. ENTRAINEMENT
# ==========================================

history = {
    "train_loss": [],
    "val_loss": []
}

for epoch in range(EPOCHS):

    start_time = time.time()

    model.train()
    total_train_loss = 0.0

    for batch_idx, x in enumerate(train_loader):

        x = x.to(device)

        A, B = model._split(x)

        prediction, target = model.coupling(A, B)

        loss = criterion(prediction, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_train_loss += loss.item()

    train_loss = total_train_loss / len(train_loader)


    # ======================================
    # 7. VALIDATION
    # ======================================

    model.eval()
    total_val_loss = 0.0

    with torch.no_grad():

        for x in val_loader:

            x = x.to(device)

            A, B = model._split(x)

            prediction, target = model.coupling(A, B)

            loss = criterion(prediction, target)

            total_val_loss += loss.item() * x.size(0)

    val_loss = total_val_loss / len(val_dataset)

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    elapsed = (time.time() - start_time) / 60

    print(f"\nÉpoque {epoch + 1}/{EPOCHS}")
    print(f"Train loss : {train_loss:.8f}")
    print(f"Validation loss : {val_loss:.8f}")
    print(f"Durée : {elapsed:.2f} minutes")


# ==========================================
# 8. SAUVEGARDE DU MODELE
# ==========================================

model_path = os.path.join(
    SAVE_DIR,
    "lossless_inn_train_subjects_epoch3_reproduced.pth"
)

torch.save(model.state_dict(), model_path)

history_path = os.path.join(
    SAVE_DIR,
    "training_history.json"
)

with open(history_path, "w") as f:
    json.dump(history, f, indent=4)

print("\nEntraînement terminé.")
print("Modèle sauvegardé :", model_path)
print("Historique sauvegardé :", history_path)
