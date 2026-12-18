# Scalabilité `instrRom` dans `GemmFoldedEngine` (note de suivi - 18-12-26)

Date : `18-12-26` (`2026-12-18`)
Branche de référence : `test/pytorch-onnx-oracle`

## 1. Constat expérimental

Deux tests exploratoires ont été lancés avec `EngineConfig.tang20kCompact` (`tileMax = (32, 32, 64)`, `tang-primer-20k-ddr3`, `--synth-only`) pour observer l'empreinte de `GemmFolded` sur de gros réseaux :

- **Essai 1 (`~53,6 Mo` de poids `I8`)** : 3 `Conv2D` + 6 blocs résiduels `Linear(2048, 2048) -> ReLU -> Linear(2048, 2048)` + `Add` + `Linear(2048, 1000)` (~25 000+ passes tuilées estimées).
  - Élaboration : `10s`, `Checks and transforms` : `51s`.
  - Émission Verilog : bloquée **> 10 min** (`java` à `2,3 Go` RAM, `661s` CPU, `rtl/Model.v` resté à **`0 Ko`**). Annulé.
- **Essai 2 (`~1,42 Mo` de poids `I8`)** : 3 `Conv2D` + 2 blocs résiduels `Linear(512, 512) -> ReLU -> Linear(512, 512)` + `Add` + `Linear(512, 100)` (~750 passes tuilées estimées).
  - Émission Verilog réussie en ~36s, mais **`rtl/Model.v` atteint `11,4 Mo`** (`TangPrimer20kDdr3SoC.v` : `11,7 Mo`).
  - **`207 144` occurrences** de `instrRom` dans `Model.v` (à comparer à `AxiReadMem.v` = `12 Ko` et `UartBridge.v` = `13,5 Ko`).
  - Synthèse Yosys en cours à `258s` CPU et **`728 Mo` RAM** avant annulation.

## 2. Cause exacte dans le code

Dans `spinalML/src/spinalML/backends/folded/GemmFoldedEngine.scala` :
- **Ligne 366** :
  ```scala
  val instrRom = Vec(plan.passes.map { p =>
    val b = FoldedHwInstr(plan, axiConfig.addressWidth)
    encodePass(p)(b)
    b
  })
  ```
- **Ligne 847** (seul et unique point de lecture dans tout le fichier, lecture strictement séquentielle `pc = 0, 1, 2, ...` sans branchement) :
  ```scala
  val ins = instrRom(pc.resized)
  ```

Alors que le datapath de calcul (`GemmEngine`, `AddrGen2D`, `PostQuant`, `VectorAluUnit`, `SharedSfuUnit`) reste borné en **`O(1)`**, ce `Vec` crée un multiplexeur combinatoire proportionnel au nombre de passes tuilées.

## 3. Les 3 pistes d'amélioration

### Piste 1 (très simple, ~20 lignes) : `Vec` -> `Mem.readSync`
- Remplacer `val instrRom = Vec(...)` par une `Mem(..., initialContent = ...)` lue en `readSync(pc.resized)`, avec 1 cycle d'attente dans `stateFetchInstr`.
- **Avantage** : 0 LUT de mux, `Model.v` réduit drastiquement, compilation SpinalHDL et Yosys rapides pour les modèles jusqu'à quelques milliers de passes.
- **Limite** : reste borné par la BSRAM disponible sur le FPGA pour les très gros réseaux (50 Mo+).

### Piste 2 (vraiment `O(1)`, simple-moyen, ~1-2h) : streamer les instructions depuis la DDR3
- Placer le tableau d'instructions `FoldedHwInstr` en tête de `weights.bin` en DDR3 et utiliser le `FoldedAxiReader` déjà présent dans `GemmFoldedEngine.scala` (la lecture étant strictement séquentielle) pour charger chaque instruction dans `instrReg` (ou un petit FIFO).
- **Avantage** : vrai `O(1)` en LUT, en BSRAM et en taille de `Model.v`, indépendamment de la taille du modèle (100 Ko, 50 Mo, 500 Mo+).
- **Bonus** : ouvre la possibilité de changer de réseau compatible sans regénérer le bitstream `.fs` (seulement `weights.bin`).

### Piste 3 (complémentaire, moyen) : boucles matérielles `(m, n, k)` par couche
- Émettre **1 descripteur par couche** (au lieu d'1 entrée par tuile `(m, n, k)`) et boucler en matériel dans la FSM.
- **Avantage** : fait passer un réseau 50 Mo de ~25 000 entrées à ~40 descripteurs. Combinable avec la piste 1 ou la piste 2.
