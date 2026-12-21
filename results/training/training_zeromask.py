# ============================================================
# TRAINING - ZERO MASK CNN
# Projet : Compression lossless des images IRM IXI-T1
# ============================================================
#
# Ce script reprend les deux étapes présentes dans le notebook :
# 1. Entraînement initial : 3 époques, batch size 64, Adam (0.001).
# 2. Reprise de l'entraînement : 5 époques supplémentaires,
#    batch size 32, Adam (0.0001).
#
# Les données nécessaires :
# - ixi_slices_128.tar
# - slices_splits.csv
#
# Le script peut être exécuté dans Google Colab ou localement.
# Dans Colab, Google Drive est monté automatiquement.
# En local, définir la variable d'environnement MRI_BASE_DIR
# vers le dossier contenant les deux fichiers ci-dessus.
# ============================================================

import os
import io
import json
import time
import random
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# 1. CONFIGURATION
# ============================================================

if os.path.exists("/content"):
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        pass

DEFAULT_BASE_DIR = "/content/drive/MyDrive/Brain_MRI_Compression_2D"
BASE_DIR = os.environ.get("MRI_BASE_DIR", DEFAULT_BASE_DIR)

ARCHIVE_PATH = os.path.join(BASE_DIR, "ixi_slices_128.tar")
SPLITS_PATH = os.path.join(BASE_DIR, "slices_splits.csv")

OUTPUT_DIR = os.path.join(BASE_DIR, "ZeroMask_Experiment")
CONTINUATION_DIR = os.path.join(BASE_DIR, "ZeroMask_Continuation")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CONTINUATION_DIR, exist_ok=True)

INITIAL_CHECKPOINT_PATH = os.path.join(
    OUTPUT_DIR, "zero_mask_cnn.pth"
)
BEST_CHECKPOINT_PATH = os.path.join(
    CONTINUATION_DIR, "zero_mask_cnn_best.pth"
)
FINAL_CHECKPOINT_PATH = os.path.join(
    CONTINUATION_DIR, "zero_mask_cnn_final_8_epochs.pth"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Appareil utilisé :", device)
print("Dossier du projet :", BASE_DIR)

for required_path in [ARCHIVE_PATH, SPLITS_PATH]:
    if not os.path.isfile(required_path):
        raise FileNotFoundError(
            f"Fichier requis introuvable : {required_path}\n"
            "Vérifiez BASE_DIR ou la variable MRI_BASE_DIR."
        )


# ============================================================
# 2. ARCHITECTURE DU ZERO MASK CNN
# ============================================================

class ZeroMaskCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 8, kernel_size=1)
        )

    def forward(self, A):
        return self.network(A)


zero_model = ZeroMaskCNN().to(device)

print("\nModèle :", zero_model.__class__.__name__)
print(
    "Nombre de paramètres :",
    sum(parameter.numel() for parameter in zero_model.parameters())
)


# ============================================================
# 3. CHARGEMENT DES INFORMATIONS DU DATASET
# ============================================================

splits = pd.read_csv(SPLITS_PATH)

train_names = set(
    splits.loc[splits["split"] == "train", "slice_file"].astype(str)
)
val_names = set(
    splits.loc[splits["split"] == "val", "slice_file"].astype(str)
)

print("\nImages d'entraînement :", len(train_names))
print("Images de validation :", len(val_names))

if not train_names or not val_names:
    raise ValueError("Les ensembles train ou validation sont vides.")


# ============================================================
# 4. CHARGEMENT DES IMAGES DEPUIS L'ARCHIVE TAR
# ============================================================

def load_batch(tar, filenames):
    """Charge un lot d'images .npy depuis l'archive TAR."""
    arrays = []

    for filename in filenames:
        filename = str(filename)

        if not filename.startswith("slices_128/"):
            filename = "slices_128/" + filename

        file_obj = tar.extractfile(filename)

        if file_obj is None:
            raise FileNotFoundError(
                f"Image introuvable dans l'archive : {filename}"
            )

        array = np.load(io.BytesIO(file_obj.read()))
        arrays.append(array)

    batch = np.stack(arrays)
    batch = torch.from_numpy(batch).float()

    return batch.unsqueeze(1)


def split_into_A_and_B(images):
    """
    Reproduit la séparation utilisée dans le notebook :
    deux PixelUnshuffle successifs, puis séparation des 16 canaux
    en deux groupes de 8 canaux (A et B).
    """
    transformed = torch.nn.functional.pixel_unshuffle(images, 2)
    transformed = torch.nn.functional.pixel_unshuffle(transformed, 2)
    A, B = torch.chunk(transformed, 2, dim=1)
    return A, B


# Vérifier la présence des images demandées dans l'archive.
with tarfile.open(ARCHIVE_PATH, "r") as tar:
    archive_names = {
        os.path.basename(member.name)
        for member in tar.getmembers()
        if member.isfile() and member.name.endswith(".npy")
    }

missing_train = train_names - archive_names
missing_val = val_names - archive_names

if missing_train or missing_val:
    raise FileNotFoundError(
        f"Images manquantes dans l'archive : "
        f"{len(missing_train)} train et {len(missing_val)} validation."
    )

print("\nVérification de l'archive : toutes les images train/validation sont présentes.")


# ============================================================
# 5. ENTRAÎNEMENT INITIAL - 3 ÉPOQUES
# ============================================================

INITIAL_EPOCHS = 3
INITIAL_BATCH_SIZE = 64
INITIAL_LEARNING_RATE = 0.001

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(
    zero_model.parameters(),
    lr=INITIAL_LEARNING_RATE
)

initial_history = []

print("\n" + "=" * 60)
print("ÉTAPE 1 : ENTRAÎNEMENT INITIAL")
print("=" * 60)

with tarfile.open(ARCHIVE_PATH, "r") as tar:
    for epoch in range(INITIAL_EPOCHS):
        start_time = time.time()

        epoch_train_names = list(train_names)
        random.shuffle(epoch_train_names)

        zero_model.train()
        total_loss = 0.0
        total_images = 0

        for start in range(0, len(epoch_train_names), INITIAL_BATCH_SIZE):
            batch_names = epoch_train_names[
                start:start + INITIAL_BATCH_SIZE
            ]

            images = load_batch(tar, batch_names).to(device)

            with torch.no_grad():
                A, B = split_into_A_and_B(images)
                targets = (B == 0).float()

            optimizer.zero_grad()
            logits = zero_model(A)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_names)
            total_images += len(batch_names)

        train_loss = total_loss / total_images
        initial_history.append(train_loss)

        elapsed = (time.time() - start_time) / 60

        print(
            f"Époque initiale {epoch + 1}/{INITIAL_EPOCHS} | "
            f"Train loss : {train_loss:.6f} | "
            f"Temps : {elapsed:.2f} min"
        )


# Évaluation initiale sur l'ensemble de validation.
zero_model.eval()
TP = FP = FN = TN = 0

with tarfile.open(ARCHIVE_PATH, "r") as tar:
    validation_names = sorted(val_names)

    with torch.no_grad():
        for start in range(0, len(validation_names), INITIAL_BATCH_SIZE):
            batch_names = validation_names[
                start:start + INITIAL_BATCH_SIZE
            ]

            images = load_batch(tar, batch_names).to(device)
            A, B = split_into_A_and_B(images)

            targets = (B == 0)
            logits = zero_model(A)
            predictions = logits >= 0

            TP += (predictions & targets).sum().item()
            FP += (predictions & ~targets).sum().item()
            FN += (~predictions & targets).sum().item()
            TN += (~predictions & ~targets).sum().item()

total = TP + TN + FP + FN
accuracy = (TP + TN) / total if total else 0.0
precision = TP / (TP + FP) if TP + FP else 0.0
recall = TP / (TP + FN) if TP + FN else 0.0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0.0
)

print("\nMétriques après l'entraînement initial :")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-score  : {f1 * 100:.2f}%")


# Sauvegarder le checkpoint initial (3 époques).
torch.save(
    {
        "model_state_dict": zero_model.state_dict(),
        "epochs": INITIAL_EPOCHS,
        "train_loss": initial_history,
        "validation_metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    },
    INITIAL_CHECKPOINT_PATH
)

print("\nCheckpoint initial sauvegardé :", INITIAL_CHECKPOINT_PATH)


# ============================================================
# 6. REPRISE DE L'ENTRAÎNEMENT - 5 ÉPOQUES SUPPLÉMENTAIRES
# ============================================================

EPOCHS = 5
BATCH_SIZE = 32
LEARNING_RATE = 1e-4

# Comme dans le notebook, un nouvel optimiseur Adam est créé
# pour la reprise de l'entraînement.
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(
    zero_model.parameters(),
    lr=LEARNING_RATE
)

def get_batches(tar, names, batch_size, shuffle=False):
    names = list(names)

    if shuffle:
        np.random.shuffle(names)

    for start in range(0, len(names), batch_size):
        batch_names = names[start:start + batch_size]

        images = load_batch(tar, batch_names).to(device)

        with torch.no_grad():
            A, B = split_into_A_and_B(images)
            targets = (B == 0).float()

        yield A, targets


print("\n" + "=" * 60)
print("ÉTAPE 2 : REPRISE DE L'ENTRAÎNEMENT")
print("=" * 60)
print("Époques supplémentaires :", EPOCHS)
print("Batch size :", BATCH_SIZE)
print("Learning rate :", LEARNING_RATE)

best_val_loss = float("inf")
history = []

with tarfile.open(ARCHIVE_PATH, "r") as tar:
    for epoch in range(EPOCHS):
        start_time = time.time()

        # -------------------------
        # ENTRAÎNEMENT
        # -------------------------
        zero_model.train()
        train_loss = 0.0
        train_batches = 0

        for A, targets in get_batches(
            tar, train_names, BATCH_SIZE, shuffle=True
        ):
            optimizer.zero_grad(set_to_none=True)

            logits = zero_model(A)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        train_loss /= train_batches

        # -------------------------
        # VALIDATION
        # -------------------------
        zero_model.eval()
        val_loss = 0.0
        correct = 0
        total_elements = 0
        val_batches = 0

        with torch.no_grad():
            for A, targets in get_batches(
                tar, val_names, BATCH_SIZE, shuffle=False
            ):
                logits = zero_model(A)
                loss = criterion(logits, targets)

                val_loss += loss.item()
                val_batches += 1

                predictions = logits >= 0
                correct += (
                    predictions == targets.bool()
                ).sum().item()
                total_elements += targets.numel()

        val_loss /= val_batches
        val_accuracy = correct / total_elements if total_elements else 0.0

        # -------------------------
        # SAUVEGARDE DU MEILLEUR MODÈLE
        # -------------------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": zero_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                    "history": history
                },
                BEST_CHECKPOINT_PATH
            )

            print("Meilleur modèle sauvegardé.")

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }
        )

        elapsed = (time.time() - start_time) / 60

        print(
            f"Époque supplémentaire {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Val Accuracy: {val_accuracy * 100:.2f}% | "
            f"Temps: {elapsed:.2f} min"
        )


# ============================================================
# 7. ÉVALUATION DU MEILLEUR CHECKPOINT
# ============================================================

checkpoint = torch.load(
    BEST_CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

zero_model.load_state_dict(checkpoint["model_state_dict"])
zero_model.eval()

TP = FP = FN = TN = 0

with tarfile.open(ARCHIVE_PATH, "r") as tar:
    with torch.no_grad():
        for A, targets in get_batches(
            tar, val_names, BATCH_SIZE, shuffle=False
        ):
            logits = zero_model(A)
            predictions = logits >= 0
            actual = targets.bool()

            TP += (predictions & actual).sum().item()
            FP += (predictions & ~actual).sum().item()
            FN += (~predictions & actual).sum().item()
            TN += (~predictions & ~actual).sum().item()

total = TP + TN + FP + FN
accuracy = (TP + TN) / total if total else 0.0
precision = TP / (TP + FP) if TP + FP else 0.0
recall = TP / (TP + FN) if TP + FN else 0.0
f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0.0
)

print("\nRésultats sur la validation complète :")
print("---------------------------------------")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-score  : {f1 * 100:.2f}%")


# ============================================================
# 8. SAUVEGARDE DU MODÈLE FINAL
# ============================================================

torch.save(
    {
        "model_state_dict": zero_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epochs_total": INITIAL_EPOCHS + EPOCHS,
        "additional_epochs": EPOCHS,
        "train_loss": history[-1]["train_loss"],
        "val_loss": history[-1]["val_loss"],
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    },
    FINAL_CHECKPOINT_PATH
)

print("\nEntraînement ZeroMaskCNN terminé.")
print("Époques totales :", INITIAL_EPOCHS + EPOCHS)
print("Meilleure Val Loss :", best_val_loss)
print("Modèle final sauvegardé :", FINAL_CHECKPOINT_PATH)
print(
    "Taille du modèle :",
    round(os.path.getsize(FINAL_CHECKPOINT_PATH) / 1024, 2),
    "KB"
)

# Sauvegarder également l'historique de la reprise en JSON.
history_path = os.path.join(
    CONTINUATION_DIR, "zero_mask_training_history.json"
)

with open(history_path, "w", encoding="utf-8") as file:
    json.dump(history, file, indent=4, ensure_ascii=False)

print("Historique sauvegardé :", history_path)
