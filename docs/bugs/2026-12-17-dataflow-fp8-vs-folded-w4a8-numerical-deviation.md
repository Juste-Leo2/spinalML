# Note d'observation (2026-12-17) : Déviation numérique `Dataflow` FP8 vs exactitude `GemmFolded` W4A8

> **Statut** : Ouvert (documenté pour patch ultérieur, non corrigé pour l'instant)
> **Contexte** : Constatation faite lors du premier flash et test sur carte de `examples/MnistFolded/Model.scala` (`GemmFolded`, DDR3) comparé aux runs précédents de `examples/Mnist/Model.scala` (`Dataflow`).

---

## 1. Faits observés

### Chemin historique `Dataflow` (`examples/Mnist/Model.scala`)
- Architecture : `Conv2D(I4 -> I16) -> ReLU -> MaxPool2D -> Cast(FP8_E4M3, runtimeScale = true) -> Flatten -> Linear(288 -> 10, FP8_E4M3)`.
- Comportement observé sur carte (interface Gradio `examples/Mnist/inference.py`) : écart visible entre la référence NumPy et l'inférence matérielle FPGA/Verilator sur certains dessins manuscrits (par exemple prédiction FPGA `5 (52.8%)` contre NumPy `8 (42.1%)` sur un `8` tracé à la main).

### Nouveau chemin `GemmFolded` (`examples/MnistFolded/Model.scala`)
- Architecture : `Conv2D(I4, I8) -> ReLU -> MaxPool2D -> Flatten -> Linear(I4, I8)` avec `PostQuant` (`RNE`, `shift0 = 9`, `shift1 = 10`) sur `tang20kCompact` et contrôleur DDR3 (`128 bits`).
- Testé le **2026-12-17** sur la même Tang Primer 20K (`COM8`, même poids `Mnist_weights.npz` quantifiés `W4A8`) via `examples/Mnist/inference.py --engine folded` :
  - **Selftest déterministe (chiffre `3`)** : `HW = 3 (57.6%)`, `NumPy = 3 (57.6%)`, `max|dLogit| = 0.0000`, `bit-exact = yes` (logits : `-7.75 -6.25 -5.00 -1.50 -3.75 -2.50 -3.75 -5.00 -4.00 -7.25`).
  - **Image `examples/Mnist/example.png` (chiffre `4`)** : `HW pred = 4`, `NumPy pred = 4`, `max|dLogit| = 0.0`, `bit-exact = True` (logits : `[-6.25, -6.5, -3.5, -3.0, -2.0, -2.75, -3.25, -2.25, -3.25, -3.0]`).

---

## 2. Causes identifiées de l'écart

1. **Référence Python en `float32` vs datapath matériel `FP8_E4M3` (`Dataflow`)** :
   - Dans `examples/Mnist/inference.py` (branche `dataflow`), `infer_locally_numpy` quantifie bien les activations après `MaxPool2D`, les poids `fcW` et les biais `fcB` en `FP8_E4M3` (`decode_e4m3(encode_e4m3(...))`), mais effectue ensuite le produit matriciel `w_mat @ acts + b_vec` en **`float32` standard**.
   - Côté matériel en `Dataflow`, le `Linear(customWeightType = Some(FP8_E4M3()))` opère avec `FloatML(4, 3)` (`FP8_E4M3`) : chaque addition partielle sur les `288` termes accumule une erreur d'arrondi flottant à faible mantisse (3 bits de mantisse) et dépend de l'ordre d'addition (`weightLanes = 4`, arbre non associatif), en plus de l'arrondi du `Cast(FP8_E4M3, runtimeScale = true)`.
2. **Pourquoi `GemmFolded` reste bit-exact (`0.0000`)** :
   - Tout le produit scalaire (`I4 x I8`) et l'ajout du biais s'exécutent en **arithmétique entière exacte (`SInt 32 bits`)** sans perte ni ré-arrondi intermédiaire.
   - Un **unique arrondi** (`PostQuantMath.runtimeShiftRound`, en mode `RoundingMode.Rne`) est appliqué en fin de couche après multiplication par l'échelle entière, reproduit à l'identique par `_rne_shift` dans `examples/Mnist/inference.py`.

---

## 3. Pistes pour le patch futur (à faire lors de la passe de consolidation)

- Vérifier sur `Dataflow` (`LinearLayer` / `MatmulOp` / `CastOp`) :
  - L'écart exact entre l'accumulateur matériel `FP8_E4M3` (avec `weightLanes = 4`) et la réplique NumPy `float32` de `inference.py`.
  - Si `Dataflow` doit rester bit-exact en `FP8`, soit élargir l'accumulateur interne du `Linear`/`MatmulOp` (comme cela existe déjà en `FloatML(8, 23)` dans `Softmax`), soit implémenter dans la réplique logicielle l'addition arbre `FP8_E4M3` exacte au lieu de `float32 @`.
  - Contrôler aussi la concordance entre `Cast(FP8_E4M3, runtimeScale = true)` et `encode_e4m3(v * convScale)` selon `RoundingMode` (`Rne` vs `Truncate`).
