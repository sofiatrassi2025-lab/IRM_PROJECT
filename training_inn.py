
# ==========================================
# TRAINING - LOSSLESS MRI COMPRESSION
# Responsable : Malak
# ==========================================

import torch
import torch.nn as nn
import torch.optim as optim

# Hyperparamètres
LEARNING_RATE = 0.001
EPOCHS = 20
BATCH_SIZE = 4

# Fonction de perte
criterion = nn.MSELoss()

print("Module d'entraînement chargé.")
print("Learning rate :", LEARNING_RATE)
print("Epochs :", EPOCHS)
print("Batch size :", BATCH_SIZE)
