# IRM_PROJECT — Compression d’IRM cérébrales par CNN Autoencoder

Projet commun sur le dataset **IXI-T1** (coupes 2D axiales `128×128`).

## Organisation du groupe
- **Sofia El Atrassi (`etudiante1_data/`)** : Audit IXI-T1, nettoyage, normalisation, découpage stratifié sans fuite patient et `DataLoader` PyTorch.
- **Hind EL Faqyr (`etudiante2_model/`)** : Architecture CNN Autoencoder (encodeur, décodeur, fonction de perte).
- **Malak Gueddou (`etudiante3_train/`)** : Entraînement, hyperparamètres et suivi des courbes de loss.
- **Malak Dhaili (`etudiante4_eval/`)** : Évaluation (PSNR, SSIM, taux de compression) et comparaison JPEG / JPEG2000.

## Données préparées (Étudiante 1)
Les archives volumineuses (`IXI-T1.tar`, `ixi_slices_128.tar`) sont stockées sur le Google Drive partagé `Projet_IRM` (non versionnées sur GitHub).

- **Patients** : 581 patients uniques (3 sites : Guys, HH, IOP) — 0 doublon, 0 fichier corrompu.
- **Plage retenue** : coupes `105 ≤ z ≤ 175` centrées sur le cerveau (`41 251` coupes `128×128`).
- **Découpage stratifié (0 fuite patient)** :
  - `train` : 406 patients (`28 826` coupes)
  - `val` : 87 patients (`6 177` coupes)
  - `test` : 88 patients (`6 248` coupes)
- **Contrat d’entrée PyTorch** : tenseurs `(B, 1, 128, 128)` en `float32`, valeurs dans `[0.0, 1.0]` (`Sigmoid` en sortie du décodeur).
- **Notes importantes pour l’équipe** :
  - Affichage Matplotlib : utiliser `img.T` avec `origin="lower"`.
  - Évaluation (Étudiante 4) : mesurer PSNR/SSIM sur l’image entière **et** sur la zone cerveau masquée (`img > 0.05`) pour éviter le biais du fond noir.




 ##  Architecture du CNN Autoencodeur (ETUDIANTE 2)

### 1. Objectif

Cette partie consiste à concevoir un autoencodeur convolutionnel (CNN Autoencoder) 2D pour la compression et la reconstruction des images IRM cérébrales.

Le modèle est composé de deux parties :
- **Encodeur :** extrait les caractéristiques de l'image et réduit progressivement ses dimensions.
- **Décodeur :** reconstruit l'image à partir de la représentation compacte produite par l'encodeur.

### 2. Architecture du modèle

**Données d'entrée :**
- Taille : `128 × 128`
- Canaux : `1` (image en niveaux de gris)
- Type : `float32`
- Valeurs des pixels : `[0, 1]`

**Encodeur :**

| Couche | Dimensions de sortie |
|---|---|
| Entrée | `(B, 1, 128, 128)` |
| Conv2D + ReLU + MaxPool | `(B, 32, 64, 64)` |
| Conv2D + ReLU + MaxPool | `(B, 64, 32, 32)` |
| Conv2D + ReLU + MaxPool | `(B, 128, 16, 16)` |
| Conv2D + ReLU + MaxPool | `(B, 128, 8, 8)` |

**Espace latent :**

La représentation latente a la forme `(B, 128, 8, 8)`, soit 8 192 valeurs par image. Elle constitue la représentation compacte utilisée par le décodeur.

**Décodeur :**

| Couche | Dimensions de sortie |
|---|---|
| Entrée latente | `(B, 128, 8, 8)` |
| ConvTranspose2D + ReLU | `(B, 128, 16, 16)` |
| ConvTranspose2D + ReLU | `(B, 64, 32, 32)` |
| ConvTranspose2D + ReLU | `(B, 32, 64, 64)` |
| ConvTranspose2D + ReLU | `(B, 16, 128, 128)` |
| Conv2D + Sigmoid | `(B, 1, 128, 128)` |

La sortie possède les mêmes dimensions que l'image d'entrée et ses valeurs sont comprises entre 0 et 1.

### 3. Fonction de perte

Nous avons choisi la fonction **MSE (Mean Squared Error)** pour mesurer la différence entre l'image originale et l'image reconstruite.

```python
criterion = nn.MSELoss()
```

Cette fonction sera utilisée pendant l'entraînement pour guider le modèle vers une meilleure reconstruction.

### 4. Utilisation du modèle

L'architecture est implémentée dans `autoencoder.py`.

Pour l'utiliser dans le notebook d'entraînement :

```python
from autoencoder import Autoencoder, criterion

model = Autoencoder()

# Encodage
z = model.encode(images)

# Reconstruction complète
reconstructed = model(images)
```

**Format attendu de `images` :**

`(B, 1, 128, 128)`, type `float32`, valeurs normalisées entre 0 et 1.

Le modèle retourne une reconstruction de même forme que l'entrée. La méthode `decode(z)` permet également de reconstruire une image directement à partir d'une représentation latente.

### 5. Tests réalisés

L'architecture a été testée avec des tenseurs artificiels afin de vérifier les dimensions à chaque étape.

Résultats obtenus avec un batch de 32 images :

| Élément | Forme |
|---|---|
| Entrée | `(32, 1, 128, 128)` |
| Espace latent | `(32, 128, 8, 8)` |
| Reconstruction | `(32, 1, 128, 128)` |

**Remarque :** ces tests vérifient le fonctionnement technique de l'architecture. Le modèle n'a pas encore été entraîné et aucune qualité de reconstruction n'a encore été évaluée.

### 6. Répartition de la suite du travail

- **Étudiante 2 – Architecture :** conception et implémentation du CNN Autoencodeur (`autoencoder.py`).
- **Étudiante 3 – Entraînement :** chargement des données avec `dataloader_ixi.py`, entraînement du modèle, utilisation de MSE comme fonction de perte et sauvegarde du modèle entraîné.
- **Étudiante 4 – Évaluation :** évaluation des reconstructions avec PSNR, SSIM et mesures de compression.

Le notebook `model_architecture.ipynb` contient les explications et les tests de construction du modèle.
