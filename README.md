# Lab 4 – Deep Learning : AE, VAE et GAN (PyTorch)

**Université Abdelmalek Essaadi – FST Tanger – Département Génie Informatique – Master MBD**
**Module :** Deep Learning – **Encadrant :** Pr. Lotfi Elaachak
**Étudiant(e) :** _à compléter (nom, prénom)_

## 1. Objectif

Prendre en main PyTorch pour construire des architectures génératives : auto-encodeur (AE), auto-encodeur variationnel (VAE) et réseau antagoniste génératif (GAN).

## 2. Contenu du dépôt

| Fichier | Description |
|---|---|
| `Lab4_Part1_AE_VAE_MNIST.ipynb` | AE et VAE sur MNIST : recherche d'hyper-paramètres, entraînement, courbes, espace latent |
| `Lab4_Part2_GAN_AbstractArt.ipynb` | DCGAN sur Abstract Art Gallery : entraînement, courbes G/D, génération, comparaison |
| `figures/` | Figures exportées des notebooks et utilisées dans ce rapport |
| `README.md` | Ce rapport |

## 3. Exécution (Google Colab, GPU Tesla T4)

1. Ouvrir chaque notebook dans Colab et activer le GPU.
2. Exécuter les cellules dans l'ordre. Les datasets sont téléchargés avec `kagglehub` :
   - MNIST : `hojjatk/mnist-dataset`
   - Abstract Art Gallery : `bryanb/abstract-art-gallery`
3. Si Kaggle demande une authentification, renseigner `KAGGLE_USERNAME` et `KAGGLE_KEY`.

---

## 4. Partie 1 – AE et VAE sur MNIST

### 4.1 Données
MNIST (fichiers IDX du dataset Kaggle) : 60 000 images d'entraînement et 10 000 de test, 28×28, normalisées dans [0, 1] et aplaties en vecteurs de 784 valeurs. Les 60 000 images d'entraînement sont découpées en **55 000 (train) / 5 000 (validation)** ; le jeu de test n'est utilisé que pour l'évaluation finale.

### 4.2 Architectures
- **AE** : encodeur MLP 784 → 512 → 256 → `latent_dim`, décodeur symétrique, sortie sigmoïde. Loss : entropie croisée binaire (BCE) de reconstruction.
- **VAE** : même trunk (784 → 512 → 256), deux têtes (`mu`, `logvar`), reparamétrisation, décodeur symétrique. Loss = BCE de reconstruction + KL(q(z|x) ‖ N(0, I)) (β = 1).
- Toutes les loss sont exprimées **par image** (somme sur les 784 pixels, moyenne sur le batch), ce qui rend la reconstruction de l'AE et celle du VAE directement comparables.

### 4.3 Recherche des hyper-paramètres
Grille : learning rate ∈ {1e-3, 3e-4} × dimension latente ∈ {2, 16, 32}, optimiseur Adam, batch size 128, **10 epochs** par configuration, critère = loss de **validation**.

| Modèle | lr | latent_dim | val_loss | val_rec | val_KL |
|---|---|---|---|---|---|
| AE | 1e-3 | 2 | 136,09 | 136,09 | – |
| AE | 1e-3 | 16 | 71,72 | 71,72 | – |
| **AE** | **1e-3** | **32** | **64,57** | **64,57** | – |
| AE | 3e-4 | 2 | 141,99 | 141,99 | – |
| AE | 3e-4 | 16 | 76,75 | 76,75 | – |
| AE | 3e-4 | 32 | 71,80 | 71,80 | – |
| VAE | 1e-3 | 2 | 146,54 | 140,34 | 6,21 |
| **VAE** | **1e-3** | **16** | **105,47** | **86,58** | **18,89** |
| VAE | 1e-3 | 32 | 105,94 | 86,91 | 19,04 |
| VAE | 3e-4 | 2 | 152,02 | 146,33 | 5,70 |
| VAE | 3e-4 | 16 | 110,03 | 89,14 | 20,90 |
| VAE | 3e-4 | 32 | 110,65 | 89,49 | 21,16 |

**Configurations retenues** (loss de validation minimale) :

| Modèle | lr | latent_dim | batch size | epochs (final) | optimiseur |
|---|---|---|---|---|---|
| AE | 1e-3 | 32 | 128 | 30 | Adam |
| VAE | 1e-3 | 16 | 128 | 30 | Adam |

Remarques : le learning rate 1e-3 est meilleur que 3e-4 dans tous les cas pour 10 epochs. Pour le VAE, `latent_dim` 16 et 32 sont quasiment équivalents (105,47 contre 105,94). Une dimension latente plus grande réduit mécaniquement la loss de reconstruction ; le choix de `latent_dim` = 2 est le moins bon en loss mais le seul directement visualisable.

### 4.4 Résultats

**Courbes d'entraînement (30 epochs)**

![Courbes AE/VAE](figures/ae_vae_curves.png)

- **AE** : la loss de reconstruction passe de 153,16 (train, epoch 1) à 57,69 (epoch 30) ; validation à 59,38.
- **VAE** : la loss totale passe de 175,72 à 98,63 (train) et finit à 101,49 en validation ; le terme de reconstruction finit à 78,78 (train) / 82,00 (val).
- **KL du VAE** : elle augmente rapidement au début (7,96 → 14,70 en deux epochs en train) puis se stabilise autour de 19,5–20 (19,85 en train à l'epoch 30).
- Les courbes train et validation restent proches pour les deux modèles (pas de sur-apprentissage marqué sur 30 epochs).

**Évaluation sur le jeu de test**

| Modèle | latent_dim | Reconstruction (BCE/image) | KL | Loss totale |
|---|---|---|---|---|
| AE | 32 | **58,56** | – | 58,56 |
| VAE | 16 | 80,85 | 19,50 | 100,35 |

Comparaison avec des modèles à `latent_dim` = 2 (reconstruction sur le test) : AE-2D = 131,12 ; VAE-2D = 133,12.

**Reconstructions** (ligne 1 : originaux, ligne 2 : AE, ligne 3 : VAE avec z = mu)

![Reconstructions](figures/reconstructions.png)

**Échantillons du VAE** (z ~ N(0, I))

![Échantillons VAE](figures/vae_samples.png)

### 4.5 Espace latent

**Modèles retenus (projection PCA 2D depuis 32D pour l'AE et 16D pour le VAE)**

![Espace latent PCA](figures/latent_space.png)

**Modèles dédiés à `latent_dim` = 2**

![Espace latent 2D](figures/latent_space_2d.png)

**Décodage d'une grille de points de l'espace latent 2D**

![Grille latente](figures/manifold_2d.png)

### 4.6 Conclusions de la partie 1

- **Reconstruction** : l'AE reconstruit mieux que le VAE (58,56 contre 80,85 de BCE par image sur le test), ce qui est cohérent avec les images : celles de l'AE sont plus nettes, celles du VAE plus floues. Attention : la comparaison porte sur des dimensions latentes différentes (32 contre 16). À `latent_dim` = 2, les deux sont proches (131,12 contre 133,12).
- **Rôle de la KL** : le VAE accepte une perte de reconstruction pour que la distribution latente reste proche de N(0, I). La KL se stabilise autour de 19–20 : elle n'est pas nulle, donc l'espace latent est bien utilisé (pas d'effondrement du postérieur observé).
- **Espace latent** : avec 2 dimensions, plusieurs classes (par exemple 0, 1, 7 pour l'AE ; 0, 1, 3, 7 pour le VAE) forment des groupes distincts, mais le centre de l'espace mélange plusieurs chiffres dans les deux modèles. L'espace latent de l'AE s'étale sur une grande plage (environ -30 à 30) alors que celui du VAE reste concentré autour de 0 (environ -4 à 4), conformément au prior N(0, I). Les projections PCA des modèles de grande dimension montrent des classes fortement mélangées : la PCA est linéaire et n'en donne qu'une vue partielle, il ne faut donc pas en conclure que les classes ne sont pas séparées dans l'espace complet.
- **Génération** : le décodage d'une grille couvre plus de chiffres reconnaissables avec le VAE (transitions graduelles entre classes) qu'avec l'AE, dont la grille contient de larges zones occupées par un même chiffre. Les échantillons tirés de N(0, I) par le VAE sont en partie reconnaissables (0, 3, 5, 9…) et en partie flous ou ambigus. L'AE n'a pas de prior sur son espace latent : on ne peut pas l'échantillonner de cette façon.
- **Limites** : modèles MLP, 30 epochs, une seule graine, grille d'hyper-paramètres réduite (6 configurations par modèle, évaluées après 10 epochs seulement).

---

## 5. Partie 2 – GAN sur Abstract Art Gallery

### 5.1 Données
Dataset Kaggle `bryanb/abstract-art-gallery` : **2 872 images**. Prétraitement : `Resize(64)`, `CenterCrop(64)`, retournement horizontal aléatoire, normalisation dans [-1, 1]. Avec `drop_last=True` : 22 batches par epoch, soit 2 200 itérations pour 100 epochs.

### 5.2 Architecture et configuration
- **Générateur (DCGAN)** : z (100×1×1) → 4 blocs ConvTranspose2d + BatchNorm + ReLU (4×4 → 32×32) → ConvTranspose2d + Tanh (64×64×3). 3 576 704 paramètres.
- **Discriminateur** : 4 blocs Conv2d (+ BatchNorm) + LeakyReLU (0,2) (64×64 → 4×4) → Conv2d → 1 logit. 2 765 568 paramètres.
- **Loss** : `BCEWithLogitsLoss` ; G est entraîné avec la cible « réel » sur les images générées.
- **Initialisation** : poids ~ N(0, 0,02) (BatchNorm : N(1, 0,02)).
- **Optimiseurs** : Adam, lr = 2e-4, β1 = 0,5, β2 = 0,999 (G et D).
- **Autres** : batch size 128, 100 epochs, NZ = 100, NGF = NDF = 64, GPU Tesla T4, durée d'entraînement ≈ 4 840 s (≈ 81 min).

### 5.3 Évaluation : courbes de G et D
Un GAN standard n'a pas de terme de divergence KL : les courbes suivies sont les loss de G et de D et les sorties moyennes du discriminateur, D(x) et D(G(z)).

![Courbes GAN](figures/gan_curves.png)

Observations (journal d'entraînement et courbes) :
- **Début** : la loss de G est très élevée (9,10 à l'epoch 1, 14,81 à l'epoch 2, D(G(z)) après mise à jour ≈ 0,000) : D identifie facilement les premières images générées.
- **Epochs ≈ 7–25** : D domine nettement (loss D le plus souvent ≈ 0,19–0,47, D(x) ≈ 0,86–0,92, loss G ≈ 5,7–8,2), avec quelques epochs de transition comme l'epoch 13 (loss D 0,85, D(x) 0,77).
- **À partir de l'epoch ≈ 30** : la loss de G diminue et se stabilise autour de 4 (3,94 à l'epoch 100), la loss de D oscille entre ≈ 0,4 et 0,9 (0,48 à l'epoch 100), D(x) ≈ 0,8 et D(G(z)) ≈ 0,18–0,22 avant mise à jour de D, 0,05 environ après.
- L'équilibre théorique (D ≈ 0,5 partout) n'est pas atteint : D reste plus performant que G, mais l'entraînement ne diverge pas (la loss de D ne s'effondre pas vers 0).

**Évolution des images générées (bruit fixe)**

![Évolution](figures/gan_snapshots.png)

### 5.4 Données générées vs originales

![Réelles vs générées](figures/real_vs_generated.png)

**Interpolation dans l'espace latent**

![Interpolation](figures/gan_interpolation.png)

### 5.5 Conclusions de la partie 2

- **Qualité visuelle** : les images originales sont très variées (formes, couleurs, techniques, sujets). Les images générées sont nettement moins convaincantes : couleurs dominantes jaune, blanc et gris, textures répétitives en motif régulier, artefacts visibles, absence de structures nettes. Aucune image générée n'est comparable en richesse aux originales.
- **Diversité** : on observe une diversité limitée (beaucoup d'images se ressemblent), ce qui évoque un mode collapse partiel. La séquence d'epochs montre aussi que la production évolue fortement d'une epoch à l'autre (textures orangées uniformes vers l'epoch 20, teintes bleu-gris vers l'epoch 30, puis jaune/blanc/gris à la fin), signe d'un entraînement peu stable sur le contenu même si les loss restent bornées.
- **Continuité latente** : l'interpolation entre deux bruits donne une transition progressive (du jaune texturé vers le blanc), donc le générateur a appris une fonction continue, mais le contenu reste pauvre.
- **Causes possibles (hypothèses, non testées ici)** : dataset petit (2 872 images) et très hétérogène, architecture DCGAN simple, résolution réduite à 64×64, discriminateur plus fort que le générateur.
- **Pistes d'amélioration** : label smoothing, augmentation de données, WGAN-GP ou spectral normalization, plus d'epochs, ajustement des learning rates, métrique FID pour une évaluation quantitative. Aucune de ces pistes n'a été essayée ici.
- **Limites** : une seule exécution (une graine), pas de métrique quantitative (FID non calculé), évaluation essentiellement visuelle.

---

## 6. Synthèse personnelle

_Brouillon fondé sur les résultats ci-dessus : à adapter avec vos propres mots._

Ce lab m'a permis de prendre en main PyTorch pour construire et entraîner trois familles de modèles génératifs. Avec l'auto-encodeur, j'ai vu qu'un espace latent plus grand améliore la reconstruction, mais que cet espace n'a pas de structure garantie. Avec le VAE, j'ai compris le rôle de la reparamétrisation et du terme KL : le modèle perd en netteté de reconstruction (80,85 contre 58,56 sur le test) mais gagne un espace latent régularisé que l'on peut échantillonner pour générer de nouveaux chiffres. Avec le GAN, j'ai appris que l'entraînement est un jeu entre deux réseaux dont les loss ne mesurent pas directement la qualité des images : les courbes sont restées bornées alors que les images générées sont de qualité limitée et peu variées. Il faut donc toujours inspecter visuellement les résultats et, idéalement, utiliser une métrique comme le FID. J'ai aussi appris à organiser un travail reproductible (Colab, `kagglehub`, GitHub, README).

## 7. Outils

Google Colab (GPU Tesla T4), PyTorch, torchvision, matplotlib, pandas, scikit-learn, scipy, kagglehub, GitHub.
