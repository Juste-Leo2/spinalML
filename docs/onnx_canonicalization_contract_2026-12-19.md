# Contrat de canonicalisation ONNX -> SpinalML (19-12-26)

Date : `19-12-26` (`2026-12-19`)
Branche de référence : `feat/onnx-bridge-cli` (suite à l'implémentation du bridge CLI `onnx_bridge` et au test sur `examples/Mnist-12/mnist-12.onnx`).

## 1. Objectif

Éviter l'accumulation de cas particuliers par modèle ou par framework (PyTorch, TensorFlow, CNTK, JAX) dans `codegen.py`, tout en gardant un socle matériel minimal (`LayerSpec` actuel, zéro nouvelle op RTL ajoutée pour du sucre d'export).

Le pipeline suit strictement 3 étages :

```text
ONNX brut -> [1. Canonicalize (règles extensibles)] -> IR canonique SpinalML -> [2. Checker strict] -> [3. Codegen simple]
```

## 2. Principes du contrat

1. **`CANONICAL_OPS` reste petit et stable**
   - `checker.py` et `codegen.py` ne connaissent qu'un seul dialecte : les ops de `LayerSpec` et leurs contraintes matérielles explicites (`pads`, `strides`, `group`, `axis`, `dilations`).
   - Aucune logique spécifique à un exporteur ONNX ne vit dans `codegen.py`.

2. **Toutes les variantes passent par un registre déclaratif et extensible (`canonicalize.py`)**
   - Les règles sont appliquées en boucle jusqu'à **point fixe** (tant qu'une règle matche).
   - Le registre est conçu pour **s'agrandir progressivement** au fil des modèles ciblés, sans refactoriser `checker.py` ni `codegen.py`.
   - Chaque règle est générique (valable pour toute une famille d'exports, jamais écrite pour un seul fichier `.onnx`).

3. **Zéro fallback silencieux**
   - Après le point fixe, toute op ou attribut hors `CANONICAL_OPS` (ex : `group > 1`, `dilations != 1`, `pads` non câblé en RTL) provoque un échec explicite dans `spinalML import --check` indiquant exactement ce qui manque.

4. **Invariant mathématique obligatoire par règle**
   - Toute nouvelle règle ajoutée au registre doit être validée par un test unitaire garantissant l'équivalence numérique avant/après réécriture :
     `max(|ORT(avant) - ORT(après)|) < 1e-5`.

## 3. Les 5 familles de règles (extensibles)

| Famille | Rôle | Exemples de règles |
| :--- | :--- | :--- |
| **1. Constant folding** | Évaluer offline (NumPy) toute op dont les entrées sont des `initializers` | `Reshape(W)`, `Transpose(W)`, `Cast(W)`, `Squeeze`/`Unsqueeze(const)`, `Add`/`Mul` constants |
| **2. No-ops et formes statiques** | Supprimer ou normaliser les métadonnées sans calcul | `Identity`, `Dropout`, `Reshape([1,C,H,W] -> [1,C*H*W]) -> Flatten`, `Squeeze`/`Unsqueeze` statiques |
| **3. Fusions algébriques** | Absorber les opérations adjacentes constantes dans la couche parente | `Conv + Add(bias) -> Conv(bias)`, `MatMul + Add(bias) -> Gemm(bias)`, `Conv/Linear + BatchNorm` (offline FP32), `Pad(0) + Conv/Pool -> pads` |
| **4. Décompositions macro** | Réécrire une op composée en ops canoniques existantes | `GlobalAveragePool/MaxPool -> Avg/MaxPool(H, W)`, `Clip(0, +inf) -> Relu`, `QLinear*` |
| **5. Normalisation d'attributs** | Rendre tous les attributs explicites et uniques | `auto_pad = SAME_UPPER/LOWER -> pads`, `MatMul(x, W) -> Gemm(x, W^T, transB=1)` |

### Format recommandé d'une entrée du registre

Chaque règle ajoutée dans `canonicalize.py` expose :
- `name` : identifiant unique (ex : `fuse_conv_bias_add`).
- `family` : une des 5 familles ci-dessus.
- `source_ops` : ops ONNX concernées (ex : `["Conv", "Add"]`).
- `target` : forme canonique produite (ex : `Conv(hasBias=true)`).
- `preconditions` : conditions vérifiées strictement (ex : `Add` a un initializer broadcastable sur `C`, consommateur unique).
- `apply(graph)` : réécriture locale retournant `(graph, changed)`.

## 4. Premier lot concret (validé sur `examples/Mnist-12/mnist-12.onnx`)

Diagnostic réel sur `mnist-12.onnx` (`24,008 B`, 12 nœuds, opset v12) :

| Nœuds `mnist-12.onnx` | Règle générique associée |
| :--- | :--- |
| `9` : `Reshape(Parameter193 [16,4,4,10], [256,10])` | `const_fold_reshape` (famille 1) |
| `8` : `Reshape([1,16,4,4], [1,256])` | `reshape_to_flatten` (famille 2) |
| `0+1`, `4+5` : `Conv + Add(bias)` | `fuse_conv_bias_add` (famille 3) |
| `10+11` : `MatMul + Add(bias)` | `fuse_matmul_bias_add` (famille 3) |

### Point matériel ouvert à vérifier
- Nœuds `0` et `4` : `Conv 5x5` avec `auto_pad='SAME_UPPER'` (`pad=2` tout autour, sortie `28x28` et `14x14`).
- `GemmPassDesc` et `AddrGen2D` exposent déjà `padTop` et `padLeft` (`maxPadTop = 2`, `maxPadLeft = 2` dans `FoldedPlanner.scala`) : vérifier et exposer ce padding dans `LayerSpec.Conv2D` / `FoldedPlanner` (ou via une règle explicite selon la cible) avant d'exécuter `mnist-12.onnx` sur Tang Primer 20K.

## 5. Feuille de route d'extension

À chaque nouvelle famille de modèles importée, on complète **uniquement** le registre `canonicalize.py` (avec son test `ORT avant == ORT après`) :
1. **Lot 1 (CNN classiques / MNIST / LeNet)** : les 4 règles ci-dessus + vérification padding `SAME_UPPER` / `strides`.
2. **Lot 2 (ResNet / VGG / MobileNet)** : `fuse_conv_bn`, `fold_pad_into_conv`, `constant_fold_transpose`, `global_pool_to_pool`, `clip_to_relu`.
3. **Lot 3 (U-Net / Transformers / modèles récents)** : décompositions et éventuelles expositions ciblées depuis `spinalML/ops/` (`Transpose`, `Slice`, `Mul`/`Sub`, `ClassicalAttention` en `GemmFolded`).
