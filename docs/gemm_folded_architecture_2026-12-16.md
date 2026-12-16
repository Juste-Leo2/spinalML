# Architecture GEMM Repliable (`PreQuant -> GEMM -> PostQuant`) - Proposition & Dimensionnement

> **Date** : 2026-12-16
> **Statut** : Proposition d'architecture (capture des choix issus de la revue du 2026-12-16 sur `spinalML`, suite à la validation matérielle MNIST DDR3 128-bit sur Tang Primer 20K).
> **Documents liés** : `docs/tiling_resource_scaling_FR.md`, `docs/dataflow-map.md`, `docs/data_flow.md`, `docs/wave6_ddr_scaling_plan.md`.

---

## 1. Constat sur l'architecture actuelle (2026-12-16)

Le modèle MNIST DDR3 128-bit (`examples/Mnist/Model.scala`, 2 couches seulement : `Conv2D(1->2, 5x5, I4/I16)` + `MaxPool2D` + `Cast(FP8)` + `Linear(288->10, FP8)`) est validé sur matériel Tang Primer 20K (`GW2A-LV18PG256C8/I7`), avec les stats suivantes (`hw_build/tang-primer-20k-ddr3/pnr_report.json`) :

- **Logic (LUT4)** : `14,160 / 20,736` (`68.3 %`)
- **Registers (FF)** : `6,887 / 15,552` (`44.3 %`)
- **BSRAM** : `11 / 46` (`23.9 %`)
- **DSP (`MULT18X18`)** : `5 / 48` (`10.4 %`)
- **Horloges** : `ddr3.io_sys_clk = 29.44 MHz` (cible `12 MHz`), `io_pclk = 87.03 MHz` (cible `75.94 MHz`), `io_fclk = 623.83 MHz` (cible `303.77 MHz`).

L'architecture actuelle (`Sequential.scala`) suit un modèle **dataflow 100 % spatial ("1 couche = 1 bloc matériel dédié")**, dont la surface croît linéairement en $O(\text{nb\_couches})$ à cause de 5 facteurs identifiés dans le code :

1. **Duplication des DMAs et buffers (`Sequential.scala:488-746`)** : chaque tenseur de poids et chaque tenseur de biais instancie son propre `DMAReader` (FSM AXI + découpe 4K + `RepackOp` + trim), son propre `StreamDoubleBuffer` (Ping + Pong BSRAM) et son propre `DoubleBufferStreamer`, tous raccordés à un arbre d'arbitre `allAxiMasters`.
2. **Double-buffering en double** : `Sequential.scala:553` place un `wDoubleBuffer` devant `MatmulOp`, puis `MatmulOp` (`ops/matmul.scala:269`) instancie un second `bufferB` (`StreamDoubleBuffer`) pour les mêmes poids.
3. **Duplication des moteurs de calcul (`Conv2DLayer`, `LinearLayer`, `MatmulOp`)** : `Conv2D` (`5` MAC entiers) et `Linear` (`4` MAC flottants `FP8`) restent tous les deux câblés en permanence sur le FPGA même lorsqu'un seul travaille.
4. **Mode `parallelN` binaire (`ops/matmul.scala:33,142-265`)** : soit `parallelN = false` (`1` colonne x `lanes` MAC), soit `parallelN = true` (`N` colonnes x `lanes` MAC + `N` `StreamDoubleBuffer` + `N` arbres d'addition, inutilisable dès que `N` grandit).
5. **Guidage convolution à registres (`ops/im2col.scala:48-68`)** : `Im2ColOp` maintient `K - 1` `LineBuffer2D` et un tableau de registres `shiftReg` de taille `K * K * C`, qui grossit fortement avec `C`.

---

## 2. Architecture proposée : Dataflow repliable à cœur GEMM partagé

L'objectif est de passer d'une croissance en $O(\text{nb\_couches})$ à une surface **$O(1)$ indépendante du nombre de couches**, tout en préservant :
- la philosophie **"réseau = pipeline hardware"** (capacité de looper sur SRAM on-chip ou d'upscaler en ajoutant des blocs physiques),
- la quantification mixte (`W4A8`, `I4`, `I8`, `I16`, `FP8`, etc.),
- toutes les briques bas niveau déjà prouvées (`dtypes`, `DspMul`, `Float`, `RequantizeMath`, `StreamDoubleBuffer`, `DMAReader`, `DMAWriter`, `Ddr3Lite` / `TangPrimer20kDdr3SoC`).

### 2.1 Vue d'ensemble du pipeline

```mermaid
flowchart LR
    DDR["DDR3 128-bit (Poids + Spill grandes activations)"]
    DMA_W["1 DMAReader Poids/Biais (bursts alignes)"]
    DMA_A["1 DMAReader/Writer Activations (si spill)"]

    SRAM_A["SRAM Locale Ping-Pong (BSRAM - donnees chaudes)"]
    SRAM_W["1 Buffer Poids Ping-Pong (BSRAM)"]
    CTRL["Sequenceur LayerDesc + Generateur d'adresses 2D/1D"]

    PRE["PreQuant (optionnel - deballe I4/U4 -> bus fixe)"]
    GEMM["Coeur GEMM (macN x macK MACs + Accumulateurs)"]
    POST["PostQuant (optionnel - Bias + Scale/Shift/RNE/Sat + Act/Pool)"]

    DDR --> DMA_W --> SRAM_W --> PRE
    DDR <--> DMA_A <--> SRAM_A
    CTRL --> SRAM_A --> PRE
    CTRL --> POST
    PRE --> GEMM --> POST --> SRAM_A
```

### 2.2 Rôle de chaque brique

1. **Mémoire hiérarchique ("Chaud en SRAM, Froid/Géant en DDR3")** :
   - Tant que les activations intermédiaires d'une couche tiennent dans le budget BSRAM on-chip (`46` BSRAM sur GW2A-18C), elles restent dans **la SRAM locale Ping-Pong** entre les itérations ou les couches, sans repasser par la DDR3.
   - La DDR3 stocke les **poids** (volumineux) et sert de débordement (**spill**) uniquement lorsque les tenseurs dépassent la capacité SRAM disponible.
2. **DMAs simplifiés** :
   - `1` `DMAReader` pour les poids/biais + `1` `DMAReader`/`DMAWriter` pour l'entrée/sortie et le spill éventuel.
   - Suppression du double-buffering redondant entre `Sequential` et `MatmulOp` : `SRAM_W` (Ping-Pong unique) alimente directement `PreQuant -> GEMM`.
   - Côté préparation logicielle (Python/export), les tenseurs en DDR3 sont alignés sur la largeur de beat AXI (`16` octets en 128-bit) avec zero-padding sur les bords, ce qui permet de retirer la logique lourde `RepackOp` + trim par couche.
3. **`[PreQuant]` (entrée, optionnel)** :
   - Adapte dynamiquement le format de `A` et `W` vers un **bus interne fixe** du cœur GEMM (par ex. `I8` ou `SInt(9b)` pour unifier signé/non-signé).
   - Exemple `W4A8` : les poids `I4` stockés packés (2 par octet) sont déballés et sign-étendus en `I8` à la volée, pendant que `A` (`I8`) passe en bypass.
   - **Règle d'élaboration** : SpinalHDL n'instancie dans `PreQuant` que les conversions des `dtypes` effectivement utilisés par le modèle compilé (`0` LUT pour les modes absents).
4. **Cœur `GEMM` paramétrique `(macN x macK)`** :
   - Remplace `parallelN: Boolean` par `macN: Int` (colonnes de sortie calculées en parallèle) et `macK: Int` (`lanes` sur l'axe `K`).
   - Nombre fixe de MACs = `macN * macK`.
   - Les dimensions `(M, K, N)` deviennent des **registres runtime** (`curM`, `curChunksK`, `curN`, `curLastBeatMask` pour le masquage des lanes inactives sur le dernier beat de `K`).
   - Toute couche plus grande que la tuile SRAM locale est découpée automatiquement en sous-tuiles `(tileM, tileN, tileK)`.
5. **`[PostQuant + Bias + Act/Pool]` (sortie du drain, optionnel et inline)** :
   - Connecté directement en point-à-point sur la sortie séquentielle du drain `GEMM` (`lanes = 1` à `4`), sans crossbar multi-couches (zéro étoile de routage).
   - Un seul pipeline affine configurable par couche : `(acc + bias) * M_scale >> shift` + RNE (`RequantizeMath`) + saturation (`I4`, `U4`, `I8`, `U8`, `I16`) + `ReLU` + `MaxPool` optionnel, ou chemin `FloatML` (`CastOp`) si le modèle contient une transition entier vers flottant.
6. **Guidage général (Séquenceur + Générateur d'adresses 2D/1D)** :
   - Remplace les `N` `Im2ColOp` à `shiftReg` par un petit générateur d'adresses lisant directement la tuile `[H, W, C]` en BSRAM locale :
     $$\text{addr} = ((y_{\text{out}} \cdot \text{stride} + k_y - \text{pad}) \cdot W + (x_{\text{out}} \cdot \text{stride} + k_x - \text{pad})) \cdot C + c$$
   - Gère uniformément `Conv2D`, `Conv1D` (`H=1`) et `Linear` (`K=1`, lecture linéaire), ainsi que `stride` et `padding` (injection de `0` hors bornes sans coût mémoire), pour un coût fixe de quelques centaines de LUT.
7. **Loop et Upscale ("réseau = hardware")** :
   - **Réutilisation (folding)** : un étage `[PreQuant -> GEMM -> PostQuant]` peut looper $L$ fois sur des couches compatibles en gardant les activations chaudes en SRAM et en streamant les poids suivants depuis la DDR3.
   - **Upscale** : sur un plus gros FPGA/ASIC, on augmente `macN * macK`, la taille `tileMax`, ou on instancie `numEngines >= 2` (soit en pipeline d'étages temps réel, soit en conservant le mode `Dataflow` existant pour de petits modèles).

---

## 3. Ratio Taille / Vitesse : éviter tout goulot d'étranglement

### 3.1 Horloges réelles dans `TangPrimer20kDdr3SoC`

Dans `io/TangPrimer20kDdr3SoC.scala:17-36`, trois domaines d'horloge coexistent :

| Domaine | Fréquence | Bus / Rôle | Bande passante utile |
| :--- | :---: | :--- | :--- |
| DRAM / PHY (`fclk`) | `303.75 MHz` | DDR3 16-bit DDR | ~`1,215 MB/s` brut |
| Contrôleur DDR3 (`pclk`) | `75.94 MHz` | Port `Ddr3Lite` `128-bit` (16 B/cycle) | ~`800 MB/s` RD / `960 MB/s` WR en bursts longs |
| Cœur ML (`sys_clk` défaut, ou `pclk`) | `27.00 MHz` (`useAsyncAxiClock = true`) ou `75.94 MHz` (`false`) | `PreQuant -> GEMM -> PostQuant` | Consommation selon `macN * macK` |

Point fondamental : ce n'est pas le rapport brut entre `303.75 MHz` et `27 MHz` qui dicte l'équilibre, mais le rapport entre **octets/s livrés par la DDR3** (à travers la `StreamFifoCC` et le Ping-Pong BSRAM) et **octets/s consommés par le cœur GEMM**.

- À **`27.00 MHz`**, 1 cycle ML dure `37 ns` (= `2.81` cycles de `pclk`). Une DDR3 délivrant ~`800 MB/s` fournit en moyenne **~29 octets par cycle du cœur ML**.
- À **`75.94 MHz`** (`useAsyncAxiClock = false`, possible une fois le chemin critique réduit grâce au cœur unique mieux pipeliné), la même DDR3 fournit en moyenne **~10.5 octets par cycle du cœur ML**, mais le cœur calcule **2.81x plus vite** sans traversée CDC.

### 3.2 Condition mathématique "zéro bulle" (Modèle Roofline appliqué au tuilage)

Soit une tuile `[M_t, K_t] x [K_t, N_t]` exécutée par un cœur de `P = macN * macK` MACs/cycle :

- **Temps de calcul de la tuile** :
  $$T_{\text{calc}} \approx \frac{M_t \cdot K_t \cdot N_t}{P} \text{ cycles}$$
- **Temps de chargement DDR3 des poids de la tuile suivante** (si activations déjà en SRAM locale, sinon ajouter $M_t \cdot K_t$) :
  $$T_{\text{DMA}} \approx \frac{K_t \cdot N_t \cdot b_w}{B_{\text{cycle}}} \text{ cycles}$$
  où $b_w$ est la taille d'un poids en octets (`1` pour `I8`/`FP8`, `0.5` pour `I4`) et $B_{\text{cycle}}$ la bande passante DDR3 utile par cycle de calcul (~`25-29` B/cycle à `27 MHz`, ~`10` B/cycle à `75.94 MHz`).

Avec un **double-buffer Ping-Pong** en BSRAM, le chargement de la tuile `t+1` est **100 % masqué** par le calcul de la tuile `t` dès que $T_{\text{calc}} \ge T_{\text{DMA}}$, soit :

$$M_t \ge \frac{P \cdot b_w}{B_{\text{cycle}}}$$

Cette équation montre immédiatement pourquoi **la réutilisation sur `M_t` (le paramètre `macN` combiné au bloc de lignes `M_t` gardé en SRAM sur la même tuile de poids)** est la clé :

- **Sans réutilisation de poids (`M_t = 1`, vecteur x matrice)** : en `I8` à `75.94 MHz`, `P > 10` MACs sature déjà la DDR3. Ajouter des multiplieurs ne fait que gaspiller des LUT/DSP.
- **Avec réutilisation en SRAM sur `M_t` lignes/fenêtres** :
  - On divise par `M_t` la bande passante poids demandée à la DDR3.
  - Même si on utilise `macN = 4` et `macK = 8` (`P = 32` MACs), il suffit de traiter des tuiles d'au moins `M_t >= 4` lignes/fenêtres à `75.94 MHz` (ou `M_t >= 2` à `27 MHz`) pour que **le calcul cache totalement le transfert DDR3** !

### 3.3 Points de fonctionnement recommandés pour Tang Primer 20K (`GW2A-18C`)

Capacités disponibles sur la puce : `20,736 LUT4`, `48 MULT18X18`, `46 BSRAM`.
*(Note : le contrôleur DDR3 128-bit + UART bridge seul occupe une base de quelques milliers de LUT4, laissant ~`14k-15k LUT4` et `~40 DSP` utilisables pour le moteur ML selon le design.)*

| Profil | `(macN, macK)` | MACs total (`P`) | Horloge cœur | Débit crête (2 ops/MAC) | `M_t` min (poids `I8`, zéro bulle) | Cible typique |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ultra-compact** | `(1, 8)` | `8` MAC | `27 MHz` | `0.43 GOP/s` | `M_t >= 1` | Petits CNN + très gros FPGA budget libre |
| **Équilibré `27 MHz`** | `(4, 4)` | `16` MAC | `27 MHz` | `0.86 GOP/s` | `M_t >= 1` (à l'aise) | Timing ultra facile, `W4A8` ou `I8`, zéro pression |
| **Équilibré `75.94 MHz`** | `(4, 4)` | `16` MAC | `75.94 MHz` | `2.43 GOP/s` | `M_t >= 2` | Meilleur compromis LUT / vitesse / 0 CDC |
| **Haut débit Tang 20K** | `(4, 8)` | `32` MAC | `75.94 MHz` | `4.86 GOP/s` | `M_t >= 4` | Sature les performances sans goulot DDR3 |

*(Note sur `macK` et `I4` : en `W4A8`, un poids occupe `b_w = 0.5` octet, donc la bande passante effective en poids est doublée et `M_t` min est divisé par 2.)*

### 3.4 Pourquoi `1` cœur GEMM vaut mieux que plusieurs petits cœurs sur Tang 20K

Pour un même budget de `32` MACs :
- **1 cœur `(4, 8)`** = `1` FSM, `1` `PreQuant`, `1` `PostQuant`, `1` générateur d'adresses, `1` `DMAReader` poids avec bursts AXI longs et continus.
- **4 cœurs `(1, 8)`** = x4 logique de contrôle/quantification/adressage + arbitrage AXI entre 4 maîtres concurrents qui fragmentent les bursts DDR3 et créent du jitter.

L'utilisation de `numEngines >= 2` n'a donc d'intérêt que sur de **grands FPGA / ASIC** (lorsqu'un seul tableau dépasse `64+` MACs et devient difficile à router à haute fréquence, ou lorsqu'on dédie un premier petit étage streaming en entrée devant un gros cœur bouclé).

---

## 4. Caractère universel et évolutivité long terme

Au-delà de la réduction des LUT sur Tang Primer 20K, cette architecture est conçue pour pouvoir **évoluer dans le temps sans refonte globale** sur quatre axes indépendants :

1. **Nouveaux types et schémas de quantification** : ajouter plus tard du `FP4`, `INT2`, `BF16` ou de la quantification *group-wise* (type GPTQ/AWQ) ne touche qu'à un cas supplémentaire dans `PreQuant` ou `PostQuant`. Le séquenceur, les DMAs et le cœur `GEMM` n'ont pas à être modifiés.
2. **Nouveaux opérateurs / futurs modèles (Transformers, Attention, résiduels)** : le séquenceur à descripteurs (`LayerDesc`) étant basé sur un identifiant d'opération et des adresses SRAM/DDR, on peut greffer plus tard des blocs auxiliaires dédiés (`LayerNorm`, `Softmax`, `Add` résiduel, `SiLU/GELU`) sur la même SRAM locale Ping-Pong sans toucher au moteur `GEMM`.
3. **Montée en gamme matérielle (FPGA -> gros FPGA / ASIC)** : le même code Scala et le même modèle utilisateur s'adaptent uniquement via les paramètres de dimensionnement (`macN`, `macK`, `tileMax`, `numEngines`, choix `Dataflow` vs `GemmFolded`).
4. **Indépendance vis-à-vis de la mémoire externe** : comme tout communique en AXI4 standard derrière un contrat de bursts alignés, passer plus tard de la DDR3 (`128-bit` @ `75.94 MHz`) à du DDR4, LPDDR ou HBM change uniquement le budget de bande passante $B_{\text{cycle}}$ dans le dimensionnement, pas l'architecture interne.

---

## 5. Exposition à l'API haut niveau (`Accelerator` / `Model`)

La description réseau (`Conv2D`, `Linear`, `ReLU`, `Cast`, etc.) reste inchangée et agnostique de la cible. Le compromis taille/vitesse s'expose via un objet de configuration passé à `Accelerator` :

```scala
sealed trait EngineMode
object EngineMode {
  case object Dataflow   extends EngineMode // 1 bloc par couche (streaming pur actuel)
  case object GemmFolded extends EngineMode // Dataflow repliable (PreQuant -> GEMM -> PostQuant)
}

case class EngineConfig(
  mode: EngineMode = EngineMode.Dataflow,
  macN: Int = 4,                // Colonnes de sortie en parallele
  macK: Int = 4,                // Lanes sur l'axe K (MACs = macN * macK)
  tileMax: (Int, Int, Int) = (32, 32, 64), // Capacite max d'une tuile BSRAM (M, N, K)
  numEngines: Int = 1,          // 1 sur Tang 20K, >1 pour upscale multi-coeurs
  onChipSramBudgetBytes: Int = 32768 // Spill DDR3 auto si activations > budget
)
```

---

## 6. Plan de refactorisation incrémental (sans casser l'existant)

1. **Étape 1 - `MatmulOp` paramétrique (`macN x macK`) & dimensions runtime** :
   - Remplacer `parallelN: Boolean` par `macN: Int` (avec `macK = lanes`).
   - Passer `curM`, `curChunksK`, `curN`, `curLastBeatMask` en signaux de configuration runtime plutôt qu'en `Counter(M/N/chunksK)` figés.
   - Supprimer le double-buffering interne redondant (`bufferB`) quand le producteur fournit déjà une interface BSRAM Ping-Pong.
2. **Étape 2 - Blocs unifiés `[PreQuant]` et `[PostQuant]` spécialisés par modèle** :
   - Unifier le déballage (`I4`/`U4 -> 8b/9b`) dans `PreQuant` et la requantification affine (`mul + shift + RNE + sat` + option `FloatML` si présent dans `modelSpec`) dans `PostQuant`.
   - Générer uniquement les chemins de types réellement présents dans le modèle.
3. **Étape 3 - Séquenceur `LayerDesc` + Générateur d'adresses 2D/1D + SRAM locale** :
   - Ajouter le mode `EngineMode.GemmFolded` à côté de `Sequential` existant (qui reste intact pour ne casser aucun test de non-régression).
   - Connecter le pipeline `[DMAReader poids] + [SRAM activations] -> PreQuant -> GEMM -> PostQuant (+ ReLU/Pool) -> [SRAM / spill DMAWriter]`.
4. **Étape 4 - Validation & montée à `75.94 MHz` (`useAsyncAxiClock = false`)** :
   - Vérifier la bit-exactitude contre les tests existants (`BramAdapter` + `Ddr3`), puis mesurer le Fmax et le gain LUT sur `Model.scala` et sur un réseau multi-couches plus profond.
