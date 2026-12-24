# Retour d'expérience : Déploiement Vision `64×64` PyTorch/ONNX INT8 sur Tang Primer 20K (DDR3)

Ce document consigne les limites système et points de blocage concrets rencontrés lors de la création et du déploiement bout-en-bout d'un détecteur/classifieur **Pierre-Feuille-Ciseau + Bounding Box (`[1, 1, 64, 64] -> [1, 8]`)** sur **Tang Primer 20K DDR3 (`GW2A-18C`)** avec horloge SoC à `40.50 MHz` et UART à `1 500 000` baud.

---

## 1. Saturation BSRAM (`76 / 46`) même avec la DDR3 activée

- **Symptôme (`nextpnr`) :**
  ```text
  BSRAM: 76/46 (165%)
  ERROR: Unable to place cell 'socArea_soc.soc_acc.foldedBackend.engine.sramA.0.31', no BELs remaining to implement cell type 'DP'
  ```
- **Cause racine :**
  Dans [`FoldedPlanner.scala`](../spinalML/src/spinalML/backends/folded/FoldedPlanner.scala), même avec la DDR3 active (`128 Mo`), le moteur `GemmFoldedEngine` lit les entrées et écrit les sorties de chaque couche courante **dans sa SRAM locale sur puce (`sramA`, implémentée en BSRAM)**.
  `sramAWords` est dimensionné au pire cas d'une seule couche :
  - `maxSingleTensorWords * 2`
  - `minLayerLiveWords = max_layer(inWords + outWords)`
  Avec une couche 1 `Conv2D(1 -> 16, k=3, pad=1)` sur `[64, 64, 1]`, le tenseur de sortie `[64, 64, 16]` mesure `16 384` mots (`64 Ko`), ce qui force `sramAWords = 32 768` mots (`128 Ko` = `64` BSRAM rien que pour `sramA`, dépassant les `46` BSRAM physiques du GW2A-18C).
- **Contournement appliqué :**
  Plafonner chaque carte d'activations intermédiaire à **`<= 4 096` mots (`<= 16 Ko`)** (ex. première couche limitée à `1 -> 4` canaux avant le premier `MaxPool2D(2)`), pour maintenir `sramAWords = 8 192` mots (`32 Ko`).
- **Évolutions à prévoir dans `spinalML` :**
  1. Ajouter un **tiling spatial / streaming par lignes (`mTile`)** vers et depuis la DDR3 sur les grosses couches pour borner `sramA <= 24–32 Ko` quelle que soit la résolution (`64×64×16`, `128×128`, `320×320`).
  2. Ajouter une **vérification précoce côté Scala/CLI** comparant l'estimation de BSRAM de `sramA` + contrôleur au champ `limits.bram` du profil carte avant de lancer Yosys/`nextpnr`.

---

## 2. Fragmentation de `SramArena` au budget minimal (`8 192` mots)

- **Symptôme (élaboration Scala `FoldedPlanner`) :**
  ```text
  IllegalStateException: SRAM_A budget (8192 words) too small to hold active tensor (4096 words) alongside protected dependencies
  ```
- **Cause racine :**
  Dans [`FoldedPlanner.scala`](../spinalML/src/spinalML/backends/folded/FoldedPlanner.scala), `SramArena` utilise un allocateur *first-fit* sans défragmentation/compaction.
  Quand `sramAWords = 8 192` et qu'une couche à `4 096` mots (couche 2 `[32, 32, 16]`) est allouée pendant qu'un tenseur de `1 024` mots (`[32, 32, 4]`) occupe `[0..1024]`, elle est placée à `[1024..5120]`. Une fois `[0..1024]` libéré, la couche suivante de `4 096` mots ne trouve plus de bloc **contigu** de `4 096` mots (`[0..1024]` = `1 024`, `[5120..8192]` = `3 072`), et aucun tenseur n'est spillable car la seule dépendance active est protégée.
- **Contournement appliqué :**
  Ajuster la couche 2 à `12` canaux (`3 072` mots → `[1024..4096]`) afin que la couche 3 (`4 096` mots) tombe dans `[4096..8192]`.
- **Évolutions à prévoir :**
  Permettre à `SramArena` / `PassScheduler` de préférer les hauts/bas d'arène (*ping-pong*), d'ajouter une marge si `totalWords == 2 * maxTensor`, ou de compacter/spiller proprement si un bloc contigu manque.

---

## 3. Import de modèles ONNX Runtime QDQ (`QuantizeLinear` / `DequantizeLinear`)

- **Symptôme à l'import de `rps_int8.onnx` (quantification statique ORT en opset 13) :**
  `KeyError: '0.bias_quantized'` dans [`codegen.py`](../cli/spinalml_cli/onnx_bridge/codegen.py) parce que les nœuds `DequantizeLinear` placés sur les initializers (poids et biais quantifiés en `int8`/`int32`) étaient traités comme des nœuds *pass-through* d'activations au lieu d'être repliés en constantes `FLOAT`.
- **Correctif apporté :**
  Ajout de `_rule_const_fold_dequantize` dans [`canonicalize.py`](../cli/spinalml_cli/onnx_bridge/canonicalize.py) (repli des tenseurs `DequantizeLinear` constants per-tensor et per-channel selon `axis`).
- **Limite restante :**
  - Les `QuantizeLinear` / `DequantizeLinear` sur les **activations** restent encore des *pass-through* structurels dans `Model.scala` : `spinalML` ne réutilise pas encore leurs `scale` / `zero_point` embarqués pour sauter `--calib`, et suppose une quantification symétrique (`zero_point = 0`, `[-127, 127]`).
  - L'export `quantize_static` per-channel d'ONNX Runtime requiert **opset >= 13** (l'attribut `axis` sur `DequantizeLinear` est invalide en opset 12).

---

## 4. Amplification de taille `weights_raw.bin` → `weights.bin` DDR3 128-bit

- **Constat mesuré :**
  Sur la variante initiale `1→16→32→32→64→64→64`, `weights.bin` 128-bit atteignait **`1 329 280` octets (~1.27 Mo)** pour `241 488` octets bruts (**~×5.5**). Sur le modèle final allégé `1→4→12→16→48→64→64`, `weights.bin` mesure **`648 832` octets (~634 Ko)** (~`4.3 s` de chargement à `1 500 000` baud). Ce gonflement est dû à l'alignement des tuiles `macN=4, macK=4` et au padding des beats AXI 128-bit.
- **Impact :**
  - Pour des modèles plus gros (plusieurs Mo bruts → > 10 Mo packés), l'UART 1.5 Mbaud devient un goulot pour l'upload initial des poids, en plus des transferts d'images haute résolution.

---

## 5. Couverture opérateurs vision & quantification multi-tâches

- **Opérateurs non supportés en `GemmFolded` ([`ops.py`](../cli/spinalml_cli/onnx_bridge/ops.py)) :**
  - Convolutions depthwise / groupées (`groups > 1`, donc pas de MobileNet standard sans extension).
  - `ConvTranspose2d`, `Resize` / `Upsample` (bloquants pour U-Net ou décodeurs de segmentation/détection denses).
  - Activations `SiLU`, `GELU`, `HardSwish`.
  - `BatchNorm2d` doit être fusionné offline dans `Conv2d` (`fuse_conv_bn_eval`) avant export ONNX pour éviter un coût matériel.
- **Sortie multi-tâches (`[classes, bbox]`) sous une seule échelle `I8` :**
  `RuntimeArtifact` / `PostQuant` applique un unique `output.scale` sur le tenseur de sortie `[1, 8]`. Les coordonnées normalisées `[0, 1]` doivent donc être rééchelonnées à l'entraînement (`× 10.0`) à la même amplitude que les logits pour ne pas perdre 90 % de résolution `I8`.

---

## 6. Transport hôte UART & boucle Python pour le temps réel

- **Débit UART (`1.5 Mbaud` max exact sur FT2232H @ `40.50 MHz` / `27 MHz`) :**
  - Viable en temps réel pour de petites vignettes (`28×28` à `151 FPS` avec port persistant, `64×64` gris `4 Ko` ≈ `27 ms` de fil), mais insuffisant pour de la vidéo non compressée depuis le PC (`320×320` gris ≈ `1.46 FPS`, RGB ≈ `0.49 FPS`).
- **Piège côté client Python :**
  Ouvrir/fermer le port série et conserver des `time.sleep(...)` dégrade la latence de **`6.6 ms`** à **`150.5 ms`** (mesuré sur MNIST). Un lien série persistant + envoi groupé `W + C + R` est indispensable.

---

## 7. Synthèse des résultats finaux obtenus sur matériel réel (Tang Primer 20K DDR3)

Avec le réseau `1→4→12→16→48→64→64` + `Linear(1024→128→8)` compilé à **`27.00 MHz`** (`tang-primer-20k-ddr3`, `--placer-heap-timingweight 4`, `--placer-heap-critexp 1`, `--router router2`) et UART **`1 500 000` baud** :

- **Ressources (`pnr_report.json`) :** `12 823` LUT4 (`61.8 %`), `6 528` DFF (`42.0 %`), `28` BSRAM (`60.9 %`), `23` DSP (`47.9 %`), `weights.bin = 648 832` B, `spill_bytes = 0`.
- **Fréquences (`nextpnr`) :** `io_sys_clk = 48.71 MHz` (`27.00 MHz`), `io_pclk = 97.16 MHz` (`75.94 MHz`), `io_fclk = 623.83 MHz` (`303.77 MHz`).
- **Validation matérielle (`COM4`, 37 images de validation vs ORT `rps_int8.onnx`) :** **`37 / 37` (`100 %`)**, accord **`37 / 37`** FPGA vs ORT, `max|d| = 0.505`, **`75.6 ms` RTT moyen (`13.2 FPS`)**.
