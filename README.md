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

Cette partie présente les travaux réalisés sur l'entraînement des modèles, le suivi de leurs performances et les expérimentations de compression sans perte appliquées aux images IRM du dataset IXI-T1.

## 1. Entraînement du modèle INN

Le modèle INN (Invertible Neural Network) a été entraîné afin d'étudier la prédiction des composantes transformées et leur utilisation dans un processus de compression réversible.

**Configuration de l'entraînement :**

| Paramètre | Valeur |
|---|---|
| Nombre d'époques | 3 |
| Batch size | 4 |
| Optimiseur | Adam |
| Learning rate | 0,001 |
| Fonction de perte | MSE |
| Répartition des données | 70 % / 15 % / 15 % |

**Résultats de l'entraînement :**

| Époque | Train Loss | Validation Loss |
|---|---:|---:|
| 1 | 0,00224526 | 0,00173107 |
| 2 | 0,00172757 | 0,00166238 |
| 3 | 0,00168228 | 0,00162845 |

Loss du prédicteur sur le jeu de test : **0,00168062**.

**Évolution de la fonction de perte :**

![Courbes d'entraînement et de validation INN](INN_Graphiques/inn_training_validation_loss.png)

La diminution des pertes au fil des époques indique une amélioration de l'apprentissage du prédicteur.

## 2. Vérification de la reconstruction et compression ZIP — INN

Une expérience de vérification a été réalisée sur 19 551 images afin de contrôler la réversibilité du processus d'encodage et de décodage.

| Indicateur | Résultat |
|---|---:|
| Images testées | 19 551 |
| Images identiques | 19 551 |
| Images différentes | 0 |
| Différence maximale | 0 |

La comparaison numérique confirme une reconstruction exacte des images testées.

Une expérience complémentaire a ensuite consisté à compresser les données encodées et les résidus à l'aide de ZIP.

| Indicateur | Résultat |
|---|---:|
| Taille originale | 1 281 294 336 octets |
| Taille de l'archive ZIP | 672 596 395 octets |
| Réduction de stockage | 47,51 % |
| Rapport de compression | 1,905:1 |

Après extraction, les 19 551 images ont été reconstruites sans différence.

*Remarque : les poids du modèle ne sont pas inclus dans cette mesure de compression.*

## 3. Expérimentation complémentaire : ZeroMaskCNN

Une deuxième approche a été étudiée avec ZeroMaskCNN. Ce réseau convolutif a pour objectif de prédire les positions nulles dans la représentation transformée des images IRM afin de réduire la quantité d'informations à stocker.

**Architecture du réseau :**

| Couche | Opération |
|---|---|
| Entrée | 8 canaux |
| Conv2D | 8 → 32 canaux |
| Activation | ReLU |
| Conv2D | 32 → 32 canaux |
| Activation | ReLU |
| Conv2D | 32 → 8 canaux |

Nombre total de paramètres entraînables : **11 848**.

### 3.1. Principe de fonctionnement

Le processus expérimental suit les étapes suivantes :

1. Application de deux transformations PixelUnshuffle à l'image.
2. Séparation de la représentation transformée en deux composantes A et B.
3. Utilisation de ZeroMaskCNN pour prédire le masque des positions nulles de B à partir de A.
4. Calcul d'un masque de correction permettant de prendre en compte les différences entre le masque prédit et le masque réel.
5. Conservation des informations nécessaires à la reconstruction.
6. Compression des données conservées avec zlib.

Lors du décodage, les informations compressées et le masque de correction sont utilisés pour retrouver la représentation initiale et reconstruire l'image.

### 3.2. Suivi de l'entraînement

Les graphiques suivants présentent l'évolution de la perte d'entraînement et des métriques de validation du réseau ZeroMaskCNN.

![Courbe de perte ZeroMaskCNN](ZeroMask_Experiment/Graphiques/zeromask_train_loss.png)

![Métriques de validation ZeroMaskCNN](ZeroMask_Experiment/Graphiques/zeromask_validation_metrics.png)

### 3.3. Résultats de l'évaluation

L'expérience a été évaluée sur 6 248 images.

| Indicateur | Résultat |
|---|---:|
| Images testées | 6 248 |
| Images identiques après reconstruction | 6 248 |
| Images différentes | 0 |
| Erreur maximale | 0 |
| Erreur moyenne | 0 |
| Taille originale | 390,50 MB |
| Données compressées | 203,156 MB |
| Taille du modèle | 0,048 MB |
| Taille totale, modèle inclus | 203,204 MB |
| Réduction de stockage | 47,96 % |
| Temps d'encodage | 74,44 s |
| Temps de décodage et de vérification | 81,97 s |

La vérification bit à bit confirme que les 6 248 images ont été reconstruites exactement à l'identique.

### 3.4. Visualisation des performances

**Comparaison des tailles de stockage :**

![Comparaison des tailles de stockage](Resultats_Finaux/comparaison_stockage.png)

**Temps d'exécution :**

![Temps d'exécution](Resultats_Finaux/temps_execution.png)

**Performances de ZeroMaskCNN :**

![Performances de ZeroMaskCNN](Resultats_Finaux/performances_zeromask.png)

## 4. Comparaison de trois méthodes de compression

Une comparaison complémentaire a été effectuée sur 6 177 images réparties en 49 batches. Elle permet d'étudier l'effet du CNN et de la correction sur la taille totale des données compressées.

| Méthode | Taille totale |
|---|---:|
| Baseline | 211 338 028 octets |
| CNN | 224 412 230 octets |
| CNN corrigé | 210 280 961 octets |

**Analyse des résultats :**

- La méthode CNN seule augmente la taille totale de 6,19 % par rapport à la baseline.
- La méthode CNN corrigé réduit la taille d'environ 0,50 % par rapport à la baseline.

La correction améliore donc le résultat obtenu avec le CNN seul et permet une légère réduction par rapport à la méthode de référence.

![Comparaison des trois méthodes](Resultats_Finaux/comparaison_trois_methodes.png)

## 5. Test global de compression sans perte — UINT32

Une expérimentation distincte a été réalisée sur 128 432 images afin d'évaluer la reconstruction exacte et la réduction globale du stockage avec une représentation UINT32.

**Résultats obtenus :**

| Indicateur | Résultat |
|---|---:|
| Images testées | 128 432 |
| Images identiques | 128 432 |
| Images différentes | 0 |
| Taux de reconstruction exacte | 100 % |
| Erreur maximale | 0 |
| Taille originale | 8,433 Go |
| Taille compressée | 4,442 Go |
| Réduction de stockage | 47,33 % |
| Rapport de compression | 1,899:1 |

Cette expérience confirme une reconstruction exacte sur l'ensemble des images évaluées, avec une réduction de stockage de 47,33 %.

### Visualisation des résultats

**Reconstruction sans perte UINT32 :**

![Reconstruction sans perte UINT32](Resultats_Finaux/reconstruction_lossless.png)

**Comparaison des tailles UINT32 :**

![Comparaison des tailles UINT32](Resultats_Finaux/tailles_lossless.png)

**Comparaison visuelle des images originales et reconstruites :**

![Comparaison des reconstructions](Resultats_Finaux/reconstruction_comparison.png)

![Deuxième exemple : image originale, image reconstruite et carte de différence](Resultats_Finaux/exemple_reconstruction_2.png)

## 6. Conclusion du travail réalisé

Les travaux d'entraînement et d'expérimentation ont permis d'étudier plusieurs approches de compression sans perte appliquées aux images IRM cérébrales.

Le modèle INN a permis de vérifier la reconstruction exacte sur 19 551 images, avec une réduction de stockage de 47,51 % lors de l'expérience ZIP.

L'expérimentation ZeroMaskCNN a également confirmé une reconstruction exacte sur 6 248 images, avec une réduction de stockage de 47,96 %, modèle inclus.

La comparaison de trois méthodes a montré que la correction améliore légèrement le stockage par rapport à la baseline. Enfin, le test global UINT32 a confirmé une reconstruction exacte sur 128 432 images, avec une réduction de stockage de 47,33 %.

Ces expériences ont permis d'étudier conjointement l'apprentissage des modèles, la fidélité de reconstruction, les performances d'exécution et l'efficacité du stockage.

## Guide de passation — Étudiante 4 : Évaluation

Cette section indique où trouver les fichiers nécessaires pour poursuivre le projet et réaliser l'évaluation des modèles entraînés.

### 1. Données du projet

| Fichier | Emplacement | Utilisation |
|---|---|---|
| `ixi_slices_128.tar` | Google Drive partagé `Projet_IRM` | Images IRM préparées pour les expériences. |
| `slices_splits.csv` | Racine du dépôt | Identifier les images des ensembles train, validation et test. |
| `ixi_audit_report.csv` | Racine du dépôt | Consulter les résultats de l'audit du dataset. |

**Important :** les archives volumineuses sont conservées sur Google Drive et ne sont pas versionnées sur GitHub.

### 2. Architecture des modèles

| Fichier | Emplacement | Utilisation |
|---|---|---|
| `architecture_inn.py` | Racine du dépôt | Architecture du modèle Lossless INN. |
| `model_autoencoder.py` | Racine du dépôt | Architecture de l'autoencodeur CNN. |
| `Architecture_INN_Lossless.ipynb` | Racine du dépôt | Notebook consacré à l'architecture et aux tests du modèle INN. |

### 3. Fichiers d'entraînement — Étudiante 3

Les scripts et expériences d'entraînement sont regroupés dans `results/training/`.

| Fichier | Utilisation |
|---|---|
| `training_inn.py` | Script Python d'entraînement du modèle INN. |
| `training_zeromask.py` | Script Python d'entraînement du modèle ZeroMaskCNN. |
| `Lossless_INN_and_ZeroMaskCNN_Training.ipynb` | Notebook regroupant les expériences des deux modèles. |
| `training_history.json` | Historique des pertes d'entraînement et de validation, selon l'expérience enregistrée. |
| `training_results.txt` | Résumé textuel des résultats d'entraînement, selon les expériences qui y sont documentées. |

### 4. Modèles entraînés et résultats nécessaires

Les fichiers de poids des modèles (`.pth`) doivent être récupérés dans le dossier de sauvegarde utilisé pendant l'entraînement, puis mis à disposition de l'étudiante 4.

Ils sont nécessaires pour recharger les modèles et effectuer les évaluations sans recommencer leur entraînement.

Les résultats de test et les fichiers de mesures doivent également être consultés pour distinguer les résultats déjà obtenus des nouvelles expériences.

### 5. Travail à réaliser par l'étudiante 4

À partir des données, architectures et modèles entraînés, l'évaluation doit comprendre :

1. Le chargement des modèles entraînés.
2. La reconstruction des images IRM sur le jeu de test.
3. La vérification de l'identité exacte entre les images originales et reconstruites pour les méthodes sans perte.
4. Le calcul des métriques adaptées : PSNR, SSIM, taux de compression, facteur de compression et tailles des fichiers.
5. La comparaison des méthodes INN et ZeroMaskCNN avec les méthodes classiques ZIP, JPEG et JPEG2000.
6. La présentation des résultats sous forme de tableaux et de graphiques.
7. L'analyse des performances, des avantages et des limites de chaque méthode.

### 6. Consignes importantes

- Utiliser le même jeu de test pour comparer les méthodes lorsque cela est possible.
- Ne pas confondre les résultats d'entraînement, de validation et de test.
- Préciser si les tailles des modèles sont incluses dans le calcul de la compression.
- Pour une méthode annoncée sans perte, vérifier que les images reconstruites sont strictement identiques aux originales.
- Ne pas présenter les résultats d'une expérience sur un sous-ensemble comme des résultats obtenus sur tout le dataset.

**Objectif :** permettre à l'étudiante 4 de retrouver facilement les ressources du projet, de reprendre les modèles déjà entraînés et de réaliser une évaluation indépendante et documentée.
