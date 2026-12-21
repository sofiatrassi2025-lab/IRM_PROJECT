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




 # Architecture du modèle de compression IRM (ÉTUDIANTE 2)

## 1. Objectif

Cette partie consiste à concevoir une architecture basée sur un réseau de neurones convolutionnel pour la compression sans perte des images IRM cérébrales.

Contrairement à un autoencodeur classique, cette architecture utilise un mécanisme de prédiction CNN associé à une transformation réversible par opérations binaires XOR.

L'objectif est de :
- Extraire une représentation intermédiaire de l'image.
- Prédire une partie des données à partir d'une autre.
- Construire un résiduel réversible.
- Permettre la reconstruction exacte de l'image originale.

## 2. Données d'entrée

Les images utilisées respectent les caractéristiques suivantes :

- Taille : `128 × 128`
- Canaux : `1` (niveaux de gris)
- Type : `float32`
- Valeurs des pixels : `[0, 1]`
- Format d'entrée : `(B, 1, 128, 128)`

## 3. Architecture du modèle

### 3.1. Transformation de l'entrée

L'architecture commence par deux opérations successives de `PixelUnshuffle(2)`.

Ces transformations réorganisent les pixels dans les canaux sans supprimer d'information.

| Étape | Dimensions |
|---|---|
| Image originale | `(B, 1, 128, 128)` |
| Après PixelUnshuffle 1 | `(B, 4, 64, 64)` |
| Après PixelUnshuffle 2 | `(B, 16, 32, 32)` |
| Groupe A | `(B, 8, 32, 32)` |
| Groupe B | `(B, 8, 32, 32)` |

La représentation obtenue est divisée en deux groupes : A et B.

### 3.2. Prédicteur CNN (IntegerPredictor)

Le module `IntegerPredictor` utilise un réseau CNN pour prédire le groupe B à partir du groupe A.

Il est constitué de :

| Couche | Dimensions de sortie |
|---|---|
| Entrée A | `(B, 8, 32, 32)` |
| Conv2D (8 → 32) + ReLU | `(B, 32, 32, 32)` |
| Conv2D (32 → 32) + ReLU | `(B, 32, 32, 32)` |
| Conv2D (32 → 8) + Sigmoid | `(B, 8, 32, 32)` |

La sortie du prédicteur est quantifiée à l'aide du mécanisme Straight-Through Estimator (STE), qui permet de conserver la propagation du gradient pendant l'entraînement.

### 3.3. Couplage prédictif réversible

Le module `PredictiveIntegerCoupling` réalise deux opérations principales :

- **Prédiction :** le CNN estime le groupe B à partir du groupe A.
- **Calcul du résiduel :** pendant l'encodage, la prédiction est convertie en représentation binaire et combinée avec B par l'opération XOR.

Le résiduel est calculé comme suit :

`Residual = B_bits XOR Prediction_bits`

Pendant le décodage, la même prédiction est recalculée et l'opération XOR est appliquée une deuxième fois pour retrouver exactement les bits originaux de B.

### 3.4. Reconstruction de l'image

Après récupération des groupes A et B :

1. Les deux groupes sont concaténés.
2. Deux opérations successives de `PixelShuffle(2)` sont appliquées.
3. L'image originale de dimensions `(B, 1, 128, 128)` est reconstruite.

Cette opération permet une reconstruction exacte au niveau binaire, sous réserve d'utiliser les mêmes poids du modèle et les données encodées intactes.

## 4. Fonction de perte

La fonction de perte utilisée est la Mean Squared Error (MSE).

```python
criterion = nn.MSELoss()
```

Elle mesure la différence entre la prédiction du groupe B et sa valeur réelle.

Elle permet d'améliorer progressivement les performances du prédicteur CNN pendant l'entraînement.

**Important :** cette perte optimise la prédiction. Elle ne mesure pas directement le taux de compression ni la qualité d'une reconstruction avec perte.

## 5. Utilisation du modèle

L'architecture est implémentée dans le fichier `architecture_inn.py`.

La classe principale est :

```python
from architecture_inn import LosslessINNAutoencoder

model = LosslessINNAutoencoder()
```

Les principales méthodes sont :

- `forward(x)` : retourne la prédiction et la cible pendant l'entraînement.
- `encode(x)` : transforme l'image en deux éléments encodés : A et le résiduel.
- `decode(A_encoded, residual)` : reconstruit l'image originale.
- `prediction_loss(x)` : calcule la perte de prédiction MSE.

Format attendu :

`(B, 1, 128, 128)`, type `float32`.

## 6. Tests de l'architecture

Les tests permettent de vérifier :

- Les dimensions des tenseurs après les transformations.
- La propagation des gradients pendant l'entraînement.
- La modification des poids du réseau après une étape d'optimisation.
- L'exactitude de la reconstruction après encodage et décodage.
- La conservation de cette exactitude après sauvegarde et rechargement des poids.

La reconstruction exacte est vérifiée par comparaison des représentations binaires des images originales et reconstruites.

## 7. Répartition du travail

- **Étudiante 1 – Préparation des données :** audit, nettoyage, normalisation et préparation du dataset IXI-T1.
- **Étudiante 2 – Architecture :** conception et implémentation de `LosslessINNAutoencoder` dans `architecture_inn.py`.
- **Étudiante 3 – Entraînement :** entraînement du prédicteur CNN, optimisation de la fonction MSE et sauvegarde des poids.
- **Étudiante 4 – Évaluation :** vérification de la reconstruction, calcul des métriques et évaluation de l'efficacité de compression.

## 8. Remarque sur la compression

La reconstruction sans perte garantit que l'image décodée est identique à l'image originale au niveau binaire.

Cependant, cette propriété ne garantit pas à elle seule une réduction de la taille des fichiers.

L'efficacité réelle de compression doit être mesurée en comparant la taille des données originales à celle des données encodées après application d'un codage adapté.
Le notebook `model_architecture.ipynb` contient les explications et les tests de construction du modèle.
