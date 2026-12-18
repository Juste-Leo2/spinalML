# API fonctionnelle DAG & passerelle ONNX (note de suivi - 18-12-26)

Date : `18-12-26` (`2026-12-18`)
Branche de référence : `test/pytorch-onnx-oracle` (suite à la validation complète de l'oracle PyTorch CPU sur 454 cas).

## 1. État de l'existant (vérifié dans le code)

### API haut niveau actuelle
- `spinalML/src/spinalML/nn/LayerSpec.scala` : définit déjà `Add(a: Int, b: Int)` et `Concat(a: Int, b: Int, axis: Int = 0, lanes: Int = 1)` par indices de nœuds (`0` = entrée du réseau, `p + 1` = sortie de la couche en position `p`).
- `spinalML/src/spinalML/nn/DagDSL.scala` : fournit `DagDSL.residual(base)(branch)`, qui produit `branch ++ Seq(Add(base, base + branch.length))`.
- Limites ergonomiques actuelles :
  - Description en liste plate avec **indices entiers manuels** (fragile dès qu'on insère ou retire une couche).
  - Toute couche hors `Add`/`Concat` lit implicitement la sortie précédente `idx` (pas d'API par références explicites `y = layer(x)`).
  - `Concat` est limité à `axis = 0` (`require(axis == 0)` dans `LayerSpec.scala`).

### Support réel par moteur

| Fonctionnalité | `Dataflow` (`Sequential.scala`) | `GemmFolded` (`FoldedPlanner.scala`) |
| :--- | :--- | :--- |
| **`Add(a, b)` (résiduels)** | Oui (`repack` automatique) | Oui (`SramArena`, `nodeLastUse`, spill/reload DDR auto, `VecAluOp.Add`) |
| **`Concat(a, b, axis=0)`** | Oui | Non (`IllegalArgumentException`) |
| **`ClassicalAttention`** | Oui | Non (`IllegalArgumentException`) |

`GemmFolded` gère déjà très proprement les connexions résiduelles en mémoire bornée grâce à `SramArena` + spill/reload automatique.

## 2. Prochaine étape : API fonctionnelle (type Keras / PyTorch)

L'objectif est de remplacer les indices manuels par des références de nœuds (**handles**) tout en **conservant `Seq[LayerSpec]` comme IR interne** pour ne pas casser `Sequential` ni `FoldedPlanner` :

```scala
// Exemple indicatif de la surcouche envisagée
val x = Input(Seq(28, 28, 1))
val h = conv2d(x, ...).pipe(relu)
val y = add(x, h) // résout automatiquement les indices Add(a, b)
```

Bénéfices attendus :
- Zéro indice entier à maintenir à la main pour les résiduels et branches multiples.
- Vérification immédiate des formes et compatibilités à l'élaboration.
- Compatibilité directe avec les deux moteurs existants (`Dataflow` et `GemmFolded`), car le builder produit toujours un `Seq[LayerSpec]`.
- **Trivialisation du pipeline ONNX -> `.fs`** : chaque nœud d'un graphe ONNX se traduit directement en appel sur des handles (sans calcul d'indices de liste), ce qui permet ensuite de générer le bitstream `.fs` et `weights.bin` directement depuis un modèle ONNX.

## 3. Compléments backend à prévoir selon les modèles ciblés

- Ajouter le lowering de `Concat` dans `FoldedPlanner` (copie contiguë dans `SramArena`).
- Étendre `Concat` à l'axe canal (`NHWC`, utile pour U-Net / DenseNet / Inception).
- Ajouter le lowering de `ClassicalAttention` dans `FoldedPlanner` pour les architectures Transformer en mode replié.
- Lors de l'implémentation de l'import ONNX, ajouter 2 ou 3 tests d'intégration bout en bout (`ONNX Runtime` vs `SpinalML`) sur des mini-graphes (`MLP`, `CNN`, bloc `Attention`).

## 4. Points ouverts issus de la validation oracle (18-12-26)

- `layernorm_i16_c4l3` est marqué `XFAIL(strict=True)` dans `tests/oracle/test_layers_oracle.py` : singularité PWL sur le segment 0 `[0..255]` de `RsqrtOp(I16)` (`1/sqrt(1e-9) = 31622.77`, donnant `31499` à `x = 1`).
- Vérifier au 1er run CI Radxa (`arm64`) la disponibilité de la roue `torch==2.11.0` CPU dans `requirements/oracle.txt` et la durée de l'étape `oracle-tests` sous `taskset -c 0,1,2,3`.
- Rappel architecture attention : `ClassicalAttentionHW` omet volontairement le facteur `1 / sqrt(headDim)` avant `softmax` (à intégrer dans les poids `Wq`/`Wk` à l'export ou à implémenter en RTL pour des modèles pré-entraînés bruts).
