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

## Partie entraînement — Étudiante 3 : Malak Gueddou

### 1. Configuration de l'entraînement

Le modèle INN sans perte a été entraîné à partir du jeu de données IRM IXI-T1.

Les paramètres utilisés sont les suivants :

- Nombre d'époques : 3
- Taille du lot (Batch Size) : 4
- Optimiseur : Adam
- Taux d'apprentissage : 0,001
- Fonction de perte : erreur quadratique moyenne (MSE)
- Répartition des données : 70 % entraînement, 15 % validation et 15 % test, avec séparation par patient.

### 2. Résultats de l'entraînement

| Époque | Loss entraînement | Loss validation |
|---|---:|---:|
| 1 | 0,00224526 | 0,00173107 |
| 2 | 0,00172757 | 0,00166238 |
| 3 | 0,00168228 | 0,00162845 |

Loss du prédicteur sur le jeu de test : 0,00168062.

### 3. Vérification de la reconstruction sans perte

Une vérification a été effectuée sur les 19 551 images du jeu de test.

- Nombre d'images testées : 19 551
- Images reconstruites à l'identique : 19 551
- Images présentant une différence : 0
- Différence maximale : 0

Toutes les images testées ont été reconstruites exactement à l'identique des images originales.

### 4. Expérience de compression

Une expérience de compression ZIP a été réalisée sur les données encodées et les résidus du jeu de test.

- Taille originale : 1 281 294 336 octets
- Taille de l'archive ZIP : 672 596 395 octets
- Réduction de taille : 47,51 %
- Facteur de compression : environ 1,905:1

Après extraction de l'archive ZIP, les 19 551 images ont été reconstruites sans aucune différence.

**Remarque :** ces résultats concernent uniquement le jeu de test. Le fichier contenant les poids du modèle n'est pas inclus dans l'archive ZIP. La compression de l'ensemble des 128 432 images n'a pas encore été évaluée.

## Partie évaluation — Étudiante 4

### 1. Travail déjà réalisé

L'entraînement du modèle INN sans perte a été effectué sur le jeu de données IRM IXI-T1.

Les vérifications réalisées sur le jeu de test ont donné les résultats suivants :

- Nombre d'images testées : 19 551.
- Images reconstruites à l'identique : 19 551.
- Images différentes : 0.
- Différence maximale entre les images originales et reconstruites : 0.
- Réduction de taille obtenue avec ZIP sur les données encodées et les résidus : 47,51 %.
- Facteur de compression obtenu : environ 1,905:1.

Ces résultats constituent une première base pour l'évaluation. Ils concernent uniquement le jeu de test.

### 2. Fichiers disponibles

Les fichiers liés à l'entraînement sont disponibles dans :

`results/training/`

- `lossless_inn_train_subjects_epoch3_reproduced.pth` : poids du modèle entraîné.
- `training_history.json` : historique des pertes d'entraînement et de validation.
- `resultats_entrainement.txt` : résumé des résultats obtenus.

L'architecture du modèle se trouve dans :

`architecture_inn.py`

### 3. Travail demandé pour l'évaluation

L'objectif est d'évaluer les performances du modèle et de présenter les résultats de manière comparative.

Les tâches à réaliser sont :

1. Charger le modèle entraîné à partir du fichier `.pth`.
2. Évaluer la reconstruction des images sur le jeu de test.
3. Confirmer que la reconstruction est exactement identique aux images originales.
4. Calculer et présenter les métriques adaptées à la compression sans perte, notamment le taux de compression, le facteur de compression et la taille des fichiers.
5. Comparer les résultats obtenus avec des méthodes classiques de compression, notamment ZIP, JPEG et JPEG2000, en précisant les limites de comparaison avec les méthodes avec perte.
6. Présenter les résultats sous forme de tableaux et de graphiques.
7. Analyser les avantages et les limites de la méthode proposée.

### 4. Précisions importantes

- Le modèle doit être chargé avec l'architecture correspondante définie dans `architecture_inn.py`.
- La reconstruction doit être vérifiée à partir des données encodées et des résidus nécessaires au décodage.
- La réduction de taille de 47,51 % correspond à une expérience ZIP réalisée sur les données encodées et les résidus du jeu de test.
- Le fichier des poids du modèle n'est pas inclus dans l'archive ZIP utilisée pour cette expérience.
- Il ne faut pas présenter les résultats obtenus sur le jeu de test comme des résultats sur l'ensemble du dataset.

### 5. Résultat attendu

Produire une évaluation complète du modèle INN sans perte, avec des métriques, des comparaisons expérimentales, des tableaux, des graphiques et une interprétation des résultats.
