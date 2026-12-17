# Plan Global de Refactorisation - Architecture Unifiee GEMM + Vector/SFU (`spinalML`)

> **Date** : 2026-12-17
> **Statut** : Document de planification temporaire (sur `main` `4bdfcca`, avant creation de la branche de refacto).
> **Objectif** : Passer d'un dataflow 100 % deroule ($O(\text{nb\_couches})$) a une architecture modulaire a surface bornee ($O(1)$) basee sur deux moteurs complementaires (`GemmCore` + `VectorSfuCore`), exposee proprement a l'API haut niveau et compatible a terme avec un compilateur Python / ONNX.
> **References** : `docs/opsSupport.md`, `docs/gemm_folded_architecture_2026-12-16.md`, `docs/tiling_resource_scaling_FR.md`.

---

## 1. Strategie Git (Branche & Securite)

- **Branche recommandee** : `refactor/gemm-core` (ou `gemm-folded`), creee depuis `main` (`4bdfcca`).
  - L'ancienne branche `refactoring` est conservee intacte en reference.
- **Regle d'or anti-regression & isolation stricte** :
  - Les nouveaux composants (`GemmEngine`, `PreQuant`, `PostQuant`, `VectorSfuCore`, `GemmFoldedEngine`) sont ecrits dans des **fichiers neufs et 100 % isoles** (aucun `if/else` dans `Sequential.scala` ou `MatmulOp.scala`, aucun heritage de `parallelN: Boolean`).
  - Pendant les phases 1 a 4, `Sequential.scala` (`EngineMode.Dataflow`) reste intact uniquement comme filet de securite CI et reference bit-exacte contre `ModelReplica`.
  - En Phase 5, une fois `GemmFolded` valide sur tests et FPGA, `GemmFolded` devient l'architecture principale et on fait le tri/nettoyage de l'historique (`Sequential` / `parallelN = true`).

---

## 2. Reponse Architecture : Existe-t-il un "equivalent du GEMM" pour `Softmax`, `ReLU`, `Sigmoid`, etc. ?

**Oui.** En architecture materielle (NPU / GPU), ce compagnon s'appelle une **unite vectorielle + SFU** (*Vector Engine + Special Function Unit*).

En croisant `docs/opsSupport.md`, `utils/math_luts.scala` et `utils/PWL.scala`, toutes les operations non matricielles de `spinalML` se regroupent en **3 sous-blocs uniques partages**, branches sur la meme SRAM locale que le `GEMM` :

| Famille dans `docs/opsSupport.md` | Operations concernees | Equivalent materiel unifie (`VectorSfuCore`, `1` a `vecLanes` voies) |
| :--- | :--- | :--- |
| **1. Element-wise & Post-GEMM** | `ReLU`, `LeakyReLU`, `Abs`, `Add`, `Sub`, `Mul`, `ScaleAdd`, `BiasAdd`, `Cast`, `Requantize`, `Div` | **1 ALU vectorielle** (`vecLanes` = `1..4`) + `PostQuant` inline sur le drain du GEMM. `ScaleAdd` (`A*X + B`) unifie `BatchNorm`, fin de `LayerNorm`, `BiasAdd` (`A=1`) et scale affine. |
| **2. Non-lineaires (`Alg+LUT`, `PWL`, `LUT256`)** | `Exp`, `Log`, `Reciprocal`, `Rsqrt`, `Sqrt`, `Sigmoid`, `Tanh` | **1 SFU unifiee (*Special Function Unit*)** : extraction exposant/mantisse (`Alg+LUT`) + **1 seule BSRAM multi-pages** indexee par `func_id` (`256` entrees/fonction, 4 a 8 fonctions dans 1 BSRAM) + `a*x + b` (`PWL` pour `I16/I32`, `a=0` pour `LUT256`/`Alg+LUT`). |
| **3. Reductions & Pooling** | `MaxPool1D/2D`, `AvgPool1D/2D`, `CumSum`, reductions de `Softmax` (`Max`, `Sum`) et `LayerNorm` (`Mean`, `Var`) | **1 unite `ReducePool`** (`1..vecLanes`) pilotee par le meme generateur d'adresses 2D/1D : accumule `max` ou `sum` sur une ligne/fenetre en SRAM, puis applique `>> shift` + RNE (`RequantizeMath`) pour `AvgPool`. |

### Comment les couches complexes se executent sans bloc dedie par couche

- **`Softmax`** (`opsSupport.md:74`) = micro-sequence de 3 passes sur la SRAM locale :
  1. `ReducePool(MAX)` sur la ligne -> stocke `m` en registre.
  2. `ALU(SUB m) -> SFU(EXP)` + `ReducePool(SUM)` -> ecrit `exp(x-m)` en SRAM et garde `S`.
  3. `SFU(RECIPROCAL, S)` -> `ALU(MUL)` par `1/S` -> sortie.
- **`LayerNorm1D`** (`opsSupport.md:80`) = micro-sequence identique :
  1. `ReducePool(MEAN & SUM_SQ)` -> `var`.
  2. `SFU(RSQRT, var + eps)` -> `inv_std`.
  3. `ALU(SUB mean) -> ScaleAdd(gamma * inv_std, beta)`.
- **`Sigmoid` / `Tanh`** :
  - En `I8`/`U8` (TFLite) : 1 lookup dans la page `func_id` correspondante de la SFU.
  - En `FloatML` : soit page `func_id` directe (`FP8`), soit micro-sequence `Neg -> Exp -> +1 -> Reciprocal` (`BF16`) via les memes unites ALU + SFU.

**Gain cle** : plus besoin de dupliquer `Exp`, `Rsqrt`, `Softmax1D`, `LayerNorm1D` par couche, ni de dupliquer `PreQuant`/`PostQuant` dans `VectorSfuCore` :
- `Sigmoid`/`Tanh` (`I8`/`U8`) cuisent déjà `(x - zp_in) * scale_in` et `/ scale_out + zp_out` directement dans la table 256 entrees (`QuantActivation.scala`).
- `AvgPool`, `LayerNorm`, `BatchNorm` ou une future conversion `FloatML -> I8` partagent simplement la sortie `PostQuant` vers `SRAM_A`.
- Plus de `lanes = features` / `embedDim` (`Sequential.scala:499-501`) : `VectorSfuCore` tourne sur `vecLanes` (`1..2` ou `4`), et SpinalHDL ne genere que les unites et tables utilisees par le modele.

### Gestion de `vecLanes` et du debit (sans `RepackOp` arbitraire)

- **Debit global** : sur les couches `GEMM` (`Conv`, `Linear`), le debit est dicte par `macN * macK` (`PostQuant` ne recoit que `macN` resultats tous les `ceil(K / macK)` cycles, donc `vecLanes = 1` ou `2` suffit largement sans freiner). `vecLanes` ne fixe le debit que pendant les passes purement vectorielles (`Add`, `Softmax`, `LayerNorm`, `Sigmoid`), qui representent une minorite des cycles.
- **Suppression du `RepackOp` generique** : on impose des puissances de 2 compatibles avec le bus DDR3 `128-bit` (`vecLanes` divise `macK`, et `macK` divise le beat AXI, ex. `macK` in `{4, 8, 16}`, `vecLanes` in `{1, 2, 4}`). `SRAM_A` stocke des mots de `macK` elements : l'adaptation entre `vecLanes` et `SRAM_A` se reduit a un simple compteur de sous-mot (`0 .. macK/vecLanes - 1`) + flush en fin de ligne, et le `GemmEngine` lit directement `SRAM_A` sans aucune conversion.

---

## 3. Vision cible de l'API Haut Niveau

L'utilisateur decrit toujours son modele de maniere purement declarative (`Model.scala` / `Seq[LayerSpec]` / `DagDSL`), sans connaitre le FPGA cible. La projection materielle se pilote uniquement via `EngineConfig` passe a `Accelerator` (et exposable au CLI `--engine` / Python) :

```scala
sealed trait EngineMode
object EngineMode {
  case object Dataflow   extends EngineMode // Historique : 1 bloc par couche (streaming pur)
  case object GemmFolded extends EngineMode // Nouveau : GemmCore + VectorSfuCore repliables
}

case class EngineConfig(
  mode: EngineMode = EngineMode.Dataflow,

  // Budget spatial du coeur GEMM (taille fixe en LUT/DSP)
  macN: Int = 4,                           // Colonnes de sortie en parallele
  macK: Int = 4,                           // Lanes sur l'axe K (nb_MAC = macN * macK)
  vecLanes: Int = 1,                       // Voies de Pre/PostQuant et VectorSfuCore (1..4)

  // Budget memoire locale (BSRAM) et multi-coeurs
  tileMax: (Int, Int, Int) = (32, 32, 64), // Tuile max (M, N, K) en BSRAM
  onChipSramBudgetBytes: Int = 32768,      // Au-dela -> spill automatique en DDR3
  numEngines: Int = 1,                     // 1 sur Tang 20K, >1 pour upscale gros FPGA/ASIC

  // Specialisation automatique a l'elaboration (true = 0 LUT pour les ops absentes)
  pruneUnusedOps: Boolean = true
)
```

### Presets prets a l'emploi envisages
- `EngineConfig.tang20kCompact` : `GemmFolded`, `macN=4, macK=4` (`16` MAC), `vecLanes=1`, `tileMax=(32,32,64)`
- `EngineConfig.tang20kFast` : `GemmFolded`, `macN=4, macK=8` (`32` MAC), `vecLanes=2`, `tileMax=(32,32,64)` (cible `75.94 MHz` sans CDC)
- `EngineConfig.dataflow` : `EngineMode.Dataflow` (compatibilite totale)

---

## 4. Plan d'execution detaille par etapes

### Phase 0 - Preparation & Reference (Branche + Baseline)
- **Actions** :
  - Creer la branche `refactor/gemm-core` depuis `main` (`4bdfcca`).
  - Figer les metriques de reference actuelles (MNIST DDR3 : `14,160 LUT4`, `6,887 DFF`, `11 BSRAM`, `5 MULT18X18`, Fmax `29.44 MHz`, `9/9` tests OK).
- **Critere de validation (DoD)** : branche creee, baseline verifiee (`cli/main.py test-all` vert).

### Phase 1 - `MatmulEngine` universel (`macN x macK` + runtime shapes)
- **Objectif** : detacher le moteur GEMM des dimensions constantes `(M, K, N)` et du doublon `bufferB`.
- **Actions** :
  - Creer `spinalML/ops/GemmEngine.scala` (sans casser `MatmulOp` existant) :
    - Parallélisme configurable `macN * macK` (`macN` colonnes x `macK` lanes sur `K`).
    - Dimensions runtime `curM`, `curChunksK`, `curN`, `curLastBeatMask` (masquage propre sur le dernier beat de `K`).
    - Accumulateurs dimensionnes a la tuile `(tileM, tileN)` en registres/BSRAM (plus de `M*N` complet).
    - Alimentation directe depuis les buffers SRAM `A` et `W` (1 seul niveau Ping-Pong, zero double-buffering redondant).
- **DoD** : tests ScalaTest + Verilator comparant `GemmEngine` a la reference Python/NumPy sur matrices variees (`M`, `K`, `N` non multiples de `macK`/`macN`, tuiles multi-passes sur `K` et `M`).

### Phase 2 - `PreQuant` & `PostQuant` unifies + Generateur d'adresses 2D/1D
- **Objectif** : gerer n'importe quelle quantification (`I4/U4/I8/U8/I16/FP8`, `W4A8`, futur `W1`) et guider `Conv2D`, `Conv1D`, `Linear` avec un cout fixe en LUT.
- **Actions** :
  - **`PreQuant`** :
    - Canaux `A` et `W` orthogonaux (`unpack 1b/2b/4b/8b`, sign/zero extend, option `zeroPoint` et `FP8`), convertis vers le bus fixe du `GemmEngine`.
    - Elagage automatique par profil : n'elabore que les modes utilises par le modele.
  - **`PostQuant`** (inline sur le drain du `GemmEngine`, `vecLanes` = `1..4`) :
    - `+ bias -> scale_mul + shift + RNE (RequantizeMath) + saturation -> ReLU optionnel -> pack sortie`, plus chemin `FloatML` (`CastOp`) si le modele en utilise.
  - **`AddrGen2D`** :
    - Compteurs imbriques `(y_out, x_out, ky, kx, c)` + `stride` + `padding` (injection de `0` hors bornes), unifiant `Conv2D`, `Conv1D` (`H=1`) et `Linear` (`K=1`, adresse plate), ainsi que `Reshape`/`Flatten`/`Slice`/`Transpose`.
- **DoD** : tests unitaires bit-exact sur `Conv2D` (`W4A8` MNIST), `Linear` (`W4A8`, `FP8`, `I8`), stride/padding et un exemple multi-couches `Conv2D -> PostQuant -> Conv2D`.

### Phase 3 - `VectorSfuCore` (Unification des ops non-GEMM de `docs/opsSupport.md`)
- **Objectif** : remplacer les instances par couche de `Softmax`, `LayerNorm`, `Sigmoid`, `Tanh`, `Pool`, `Add` par 1 unite vectorielle/SFU partagee.
- **Actions** :
  - **ALU vectorielle (`vecLanes`)** : `Add`, `Sub`, `Mul`, `ScaleAdd`, `LeakyReLU`, `Abs`, `Div`.
  - **SFU multi-tables (`1` BSRAM indexee par `func_id`)** : regrouper `Exp`, `Log`, `Reciprocal`, `Rsqrt`, `Sqrt`, `Sigmoid`, `Tanh` (`Alg+LUT` + `PWL` + `LUT256`), instanciee uniquement pour les fonctions utilisees dans le modele.
  - **Unite `ReducePool`** : `Max`, `Sum`, `Mean/Var`, `MaxPool1D/2D`, `AvgPool1D/2D` (avec `RequantizeMath`).
  - Micro-sequences pour `Softmax` et `LayerNorm1D` utilisant `ReducePool` + `SFU` + `ALU` sur la SRAM locale.
- **DoD** : validation bit-exact contre `ModelReplica` sur `Sigmoid/Tanh` (`I8` & `FloatML`), `Softmax`, `LayerNorm1D`, `MaxPool2D`, `AvgPool2D` et branche residuelle `Add`.

### Phase 4 - Orchestrateur `GemmFoldedEngine` + SRAM Ping-Pong + Planner Scala
- **Objectif** : assembler le systeme complet pilote par descripteurs (`MicroOp` / `LayerDesc`) avec gestion automatique SRAM vs DDR3.
- **Actions** :
  - **Architecture memoire** :
    - `1` `DMAReader` poids/biais (bursts alignes 128-bit) -> `SRAM_W` Ping-Pong BSRAM.
    - `SRAM_A` locale Ping-Pong BSRAM pour activations chaudes (`onChipSramBudgetBytes`).
    - `1` chemin `DMAReader/DMAWriter` DDR3 pour entree/sortie et spill auto si un tenseur depasse la SRAM locale.
  - **Sequenceur & Format des descripteurs (`LayerDesc`)** :
    - Table d'instructions (stockee en ROM BSRAM ou chargee via DDR3/CSR) decrivant chaque passe (`GEMM`, `VEC_ALU`, `VEC_SFU`, `REDUCE_POOL`, `DMA_SPILL`), ses adresses et parametres de quantification.
  - **Planner Scala (elaboration-time)** :
    - A partir de `Seq[LayerSpec]` + `EngineConfig`, decoupe automatiquement les couches en tuiles `(tileM, tileN, tileK)`, alloue les offsets SRAM/DDR, calcule l'alignement 128-bit et verifie que le tout tient dans le budget BSRAM de la board.
- **DoD** : simulation Verilator bout-en-bout sur (1) `examples/Mnist/Model.scala` bit-exact, (2) un CNN profond (ex. 5-8 couches `Conv2D + Pool + Linear`) et (3) un bloc Transformer/MLP avec `Add` + `LayerNorm` + `Softmax`.

### Phase 5 - Integration API Haut Niveau, SoC & Validation Silicium
- **Objectif** : exposer `EngineConfig` proprement et prouver le gain LUT + Fmax sur Tang Primer 20K.
- **Actions** :
  - Exposer `engine: EngineConfig` sur `Accelerator` (`nn/Accelerator.scala`) et option CLI (`--engine`).
  - Tester MNIST DDR3 en `GemmFolded` sur `TangPrimer20kDdr3SoC` : mesurer LUT4 (objectif net << `14,160`), BSRAM, DSP et tenter `useAsyncAxiClock = false` (`75.94 MHz` sans CDC).
  - Construire et flasher en SRAM un reseau **plus profond** (ex. 4-6 couches `Conv2D/Linear` qui ne rentrait pas avant en `Dataflow`) pour valider le passage a l'echelle $O(1)$ sur vrai materiel.
- **DoD** : build OSS (`2026-12-16-2048-ddr3`) vert (`0` fuite LW, timing PASS), inférence exacte sur `COM8` vs reference logicielle.

### Phase 6 - Ouverture Python & Compilateur ONNX *(hors refacto RTL coeur, suite directe)*
- **Prerequis couvert par les phases 1 a 5** : le FPGA expose un bitstream `GemmFolded` generique capable d'executer n'importe quelle liste de `LayerDesc` chargee en DDR3/CSR sans resynthese (dans les types actives au build).
- **Actions futures** :
  - Librairie Python `spinalml` (export de tenseurs alignes 128-bit + compilateur de graphe `ONNX -> LayerDesc[] + blob poids.bin`).
  - Execution dynamique de nouveaux reseaux quantifes directement sur le bitstream deja flashe.

---

## 5. Recapitulatif des risques a surveiller

1. **Chemin critique `VectorSfuCore` / `GemmEngine`** : pipeline d'au moins 1 registre aux frontieres `SRAM -> PreQuant -> MAC -> PostQuant` pour tenir `75.94 MHz` sans retomber a `29 MHz`.
2. **Synchronisation Ping-Pong & barriere inter-couches** : bien verrouiller les transitions fin-de-passe (`passDone` + drain complet de `PostQuant` avant de lancer la couche suivante qui lit `SRAM_A`), capitaliser sur les lecons de `docs/bugs/2026-08-rearm-session.md`.
3. **Budget BSRAM GW2A-18C (`46` BSRAM max)** : `Ddr3Lite` + SoC en prennent deja ~`11`, il reste ~`35` BSRAM utiles -> bien dimensionner `SRAM_A` + `SRAM_W` + `SFU` dans le planner avec une marge de securite.
4. **Ne pas casser `Dataflow` avant validation complete** : garder `Sequential.scala` intact jusqu'a ce que `GemmFolded` passe 100 % des tests.
