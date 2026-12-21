# IRM_PROJECT — Compression d’IRM cérébrales par CNN Autoencoder

Projet commun sur le dataset **IXI-T1** (coupes 2D axiales `128×128`).

## Organisation du groupe
- **Sofia El Atrassi (`etudiante1_data/`)** : Audit IXI-T1, nettoyage, normalisation, découpage stratifié sans fuite patient et `DataLoader` PyTorch.
- **Hind EL Faqyr (`etudiante2_model/`)** : Architecture CNN Autoencoder (encodeur, décodeur, fonction de perte).
- **Malak Gueddou (`etudiante3_train/`)** : Entraînement, hyperparamètres et suivi des courbes de loss.
- **Malak Dhaili (`etudiante4_eval/`)** : Évaluation (PSNR, SSIM, taux de compression) et comparaison JPEG / JPEG2000.

# Données préparées (Étudiante 1)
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

Concevoir une architecture basée sur un CNN et un mécanisme réversible pour assurer la compression sans perte des images IRM cérébrales.

## 2. Architecture du modèle

**Données d'entrée :**
- Taille : `128 × 128`
- Canaux : `1`
- Type : `float32`
- Valeurs : `[0, 1]`

**Transformation de l'entrée :**

Deux opérations `PixelUnshuffle(2)` permettent de transformer l'image en deux groupes :

| Étape | Dimensions |
|---|---|
| Entrée | `(B, 1, 128, 128)` |
| Après PixelUnshuffle | `(B, 16, 32, 32)` |
| Groupe A | `(B, 8, 32, 32)` |
| Groupe B | `(B, 8, 32, 32)` |

**Prédicteur CNN :**

Le module `IntegerPredictor` utilise trois couches convolutionnelles pour prédire le groupe B à partir du groupe A. Le mécanisme STE facilite la propagation des gradients pendant l'entraînement.

**Couplage réversible :**

Le module `PredictiveIntegerCoupling` utilise l'opération XOR pour calculer un résiduel réversible et permettre de récupérer exactement les données originales.

**Reconstruction :**

Deux opérations `PixelShuffle(2)` permettent de retrouver l'image originale de dimensions `(B, 1, 128, 128)`.

## 3. Fonction de perte

Nous utilisons la fonction MSE pour mesurer l'erreur entre la prédiction du groupe B et sa valeur réelle.

```python
criterion = nn.MSELoss()
```

## 4. Utilisation du modèle

L'architecture est implémentée dans `architecture_inn.py`.

```python
from architecture_inn import LosslessINNAutoencoder

model = LosslessINNAutoencoder()

A_encoded, residual = model.encode(images)
reconstructed = model.decode(A_encoded, residual)
```

## 5. Tests réalisés

Les tests vérifient les dimensions, la propagation des gradients, la modification des poids et la reconstruction exacte après encodage et décodage, y compris après sauvegarde et rechargement du modèle.

## 6. Répartition du travail

- **Étudiante 2 :** conception de l'architecture (`architecture_inn.py`).
- **Étudiante 3 :** entraînement du modèle et sauvegarde des poids.
- **Étudiante 4 :** évaluation de la reconstruction et de l'efficacité de compression.

**Remarque :** la reconstruction exacte ne garantit pas automatiquement une réduction de la taille des fichiers. Le taux de compression doit être mesuré séparément.tient les explications et les tests de construction du modèle.

# Partie entraînement et expérimentation — Étudiante 3 : Malak Gueddou

### 1. Entraînement du modèle INN sans perte

Le modèle INN sans perte a été entraîné à partir du jeu de données IRM IXI-T1.

Les paramètres utilisés sont les suivants :

- Nombre d'époques : 3
- Taille du lot (Batch Size) : 4
- Optimiseur : Adam
- Taux d'apprentissage : 0,001
- Fonction de perte : erreur quadratique moyenne (MSE)
- Répartition des données : 70 % entraînement, 15 % validation et 15 % test, avec séparation par patient.

### 2. Résultats de l'entraînement INN

| Époque | Loss entraînement | Loss validation |
|---|---:|---:|
| 1 | 0,00224526 | 0,00173107 |
| 2 | 0,00172757 | 0,00166238 |
| 3 | 0,00168228 | 0,00162845 |

Loss du prédicteur sur le jeu de test : 0,00168062.

### 3. Vérification de la reconstruction sans perte — INN

Une vérification a été effectuée sur les 19 551 images du jeu de test.

- Nombre d'images testées : 19 551
- Images reconstruites à l'identique : 19 551
- Images présentant une différence : 0
- Différence maximale : 0

Toutes les images testées ont été reconstruites exactement à l'identique des images originales.

### 4. Expérience de compression ZIP — INN

Une expérience de compression ZIP a été réalisée sur les données encodées et les résidus du jeu de test.

- Taille originale : 1 281 294 336 octets
- Taille de l'archive ZIP : 672 596 395 octets
- Réduction de taille : 47,51 %
- Facteur de compression : environ 1,905:1

Après extraction de l'archive ZIP, les 19 551 images ont été reconstruites sans aucune différence.

**Remarque :** ces résultats concernent uniquement le jeu de test. Le fichier contenant les poids du modèle n'est pas inclus dans l'archive ZIP utilisée pour cette expérience.

---

### 5. Expérimentation complémentaire : ZeroMaskCNN

Une expérimentation complémentaire a été réalisée avec ZeroMaskCNN, un réseau de neurones convolutif destiné à prédire les positions nulles dans la représentation transformée des images IRM.

L'objectif est d'améliorer la représentation des données à stocker tout en conservant la possibilité d'une reconstruction strictement sans perte.

L'architecture ZeroMaskCNN comporte :

- Une première couche convolutive : 8 vers 32 canaux.
- Une fonction d'activation ReLU.
- Une deuxième couche convolutive : 32 vers 32 canaux.
- Une deuxième fonction d'activation ReLU.
- Une couche convolutive finale : 32 vers 8 canaux.
- Nombre total de paramètres : 11 848.

### 6. Principe de la méthode ZeroMaskCNN

Le processus expérimental comprend les étapes suivantes :

1. Application de deux transformations PixelUnshuffle.
2. Séparation de la représentation transformée en deux composantes A et B.
3. Prédiction du masque des positions nulles de B par ZeroMaskCNN.
4. Calcul du masque de correction entre le masque prédit et le masque réel.
5. Conservation des valeurs non nulles de B.
6. Compression des données nécessaires à la reconstruction à l'aide de zlib.

La décompression utilise les informations conservées pour reconstruire les composantes et retrouver les images originales.

### 7. Résultats de l'expérience ZeroMaskCNN

L'évaluation a été effectuée sur 6 248 images du jeu de test.

| Indicateur | Résultat |
|---|---:|
| Nombre d'images testées | 6 248 |
| Images reconstruites exactement | 6 248 |
| Images présentant une différence | 0 |
| Différence maximale | 0 |
| Différence moyenne | 0 |
| Taille originale | 390,50 MB |
| Taille des données compressées | 203,156 MB |
| Taille du modèle | 0,048 MB |
| Taille totale avec modèle | 203,204 MB |
| Réduction de stockage, modèle inclus | 47,96 % |
| Temps d'encodage | 74,44 secondes |
| Temps de décodage et de vérification | 81,97 secondes |

La vérification bit à bit a confirmé que les 6 248 images reconstruites sont exactement identiques aux images originales.

### Graphiques des résultats

**Comparaison des tailles de stockage**

![Comparaison du stockage](comparaison_stockage.png)

**Temps d'exécution**

![Temps d'exécution](temps_execution.png)

**Performances de ZeroMaskCNN**

![Performances ZeroMaskCNN](performances_zeromask.png)

### 8. Comparaison des trois méthodes

Une comparaison complémentaire a été réalisée sur 6 177 images réparties en 49 batches afin d'évaluer l'impact du CNN et de la correction sur la taille des données compressées.

| Méthode | Taille totale |
|---|---:|
| Baseline | 211 338 028 octets |
| CNN | 224 412 230 octets |
| CNN corrigé | 210 280 961 octets |

La méthode CNN seule augmente la taille de 6,19 % par rapport à la baseline. En revanche, la méthode CNN corrigé réduit la taille d'environ 0,50 %.

Cette comparaison montre que la correction permet une légère amélioration du stockage par rapport à la méthode de référence.

### 9. Test global de compression sans perte — UINT32

Une évaluation globale a été réalisée sur 128 432 images afin de vérifier la fidélité de reconstruction et l'efficacité de la compression.

| Indicateur | Résultat |
|---|---:|
| Nombre d'images testées | 128 432 |
| Images identiques | 128 432 |
| Images différentes | 0 |
| Taux de reconstruction exacte | 100 % |
| Erreur maximale | 0 |
| Taille originale | 8,433 Go |
| Taille compressée | 4,442 Go |
| Réduction de stockage | 47,33 % |
| Rapport de compression | 1,899:1 |

Les résultats confirment que toutes les images testées ont été reconstruites exactement. La méthode permet une réduction du volume de stockage de 47,33 % sans perte des données.

### Graphiques du test global

**Vérification de la reconstruction**

![Reconstruction lossless](reconstruction_lossless.png)

**Comparaison des tailles**

![Tailles lossless](tailles_lossless.png)

### 10. Conclusion de mon travail

Les expérimentations ont porté sur plusieurs approches de compression et de reconstruction sans perte appliquées aux images IRM.

Le modèle INN a permis de vérifier la reconstruction exacte sur 19 551 images. L'expérimentation ZeroMaskCNN a également obtenu une reconstruction exacte sur son jeu de test de 6 248 images, avec une réduction de stockage de 47,96 % dans cette expérience.

La comparaison complémentaire des trois méthodes a montré que la version CNN corrigé apporte une légère amélioration par rapport à la baseline.

Enfin, le test global UINT32 a confirmé une reconstruction exacte sur 128 432 images, avec une réduction du stockage de 47,33 %.

Ces expérimentations permettent d'étudier à la fois la fidélité de reconstruction, l'efficacité de compression et les performances des différentes approches.
