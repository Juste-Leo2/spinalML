# Session 2026-12-14 — Divergence toolchain OSS vs Gowin IDE sur DDR3 64-bit (`GW2A-18`)

## 1. Résumé exécutif

Sur `Tang Primer 20K` (`GW2A-LV18PG256C8/I7`, carte testée sur `COM8`, branche `ddr3-gw2a`), deux anomalies distinctes sont apparues en mode **DDR3 64-bit** sous la toolchain **OSS** (`yosys` + `nextpnr-himbaechel` + `gowin_pack`) :

1. **`MNIST` (`examples/Mnist/Model.scala`, `weightLanes = 5`, `11 BSRAM`)** : l'inférence déclenchée via `CSR 0x00 = 1` **bloque à `S = 0x03`** (`accBusy = 1`, `0/10` octets sur `'R'`).
2. **`Universal1DDemo` (`tests/universal/Universal1DDemo.scala`, `0 BSRAM`)** : l'inférence **termine sans bloquer (`S = 0x0b`)**, mais `'R'` renvoie **`[127, 1]` (`0x7f01`)** au lieu de **`[127, 127]` (`0x7f7f`)**, avec le deuxième logit figé à `0x01` même lorsque toute la DDR3 est à zéro.

Des tests A/B contrôlés sur **exactement le même Verilog généré (`rtl/TangPrimer20kDdr3SoC.v`)** compilé avec **Gowin IDE (`gw_sh.exe`)** prouvent que :
- Le RTL généré par SpinalML (`Sequential`, `Linear`, `UartSoC`, `DdrAdapter`) est sain.
- Le contrôleur DDR3 et `Ddr3Axi4Bridge` en 64-bit sont sains (Gowin IDE passe à 100 % sur `MNIST` 64-bit et `Universal1DDemo` 64-bit).
- Les deux défauts proviennent exclusivement de la **chaîne OSS** sur les designs `tang-primer-20k-ddr3` en **64-bit** (alors que `Universal1DDemo` **128-bit** passe sous OSS, et que `MNIST` sans DDR3 sur `tang-primer-20k` passe également sous OSS).

---

## 2. Contexte & état du repo

- Repo `tang-primer-20k-ddr3-axi4` (`main`, commit `06784c0`) synchronisé à l'identique dans `spinalML/src/spinalML/memory/ddr3/`.
- Repo `spinalML` (branche `ddr3-gw2a`), modification locale conservée : `weightLanes = 5` dans `examples/Mnist/Model.scala` (pour tenir dans les ressources de la `GW2A-18` sous OSS).
- Architecture testée : `TangPrimer20kDdr3SoC` → `UartSoC` → `DdrAdapter` → `Axi4CC` → `Ddr3Axi4Bridge` → `Ddr3ControllerCore`.

---

## 3. Matrice complète des observations sur carte (`COM8`)

| Design / Largeur AXI | Chaîne | Ressources notables | Statut (`'S'`) | Résultat matériel (`COM8`) | Verdict |
|---|---|---|---|---|---|
| `MNIST` (`Model`, 64-bit DDR3) | **OSS** (`seed 1`) | `13,641 LUT4`, `6,187 FF`, `11 BSRAM` (`10 DPX9B + 1 SDPX9B`), `5 DSP`, `88.75 MHz` | `0x03` (`accBusy = 1`) | Bloque sur `'R'` (`0/10` octets). `V = 0x01`, `D(0x20000)` et `D(0x10000)` OK même pendant le freeze | **FAIL (freeze)** |
| `MNIST` (`Model`, 64-bit DDR3) | **OSS** (`--freq 27`) | bitstream identique (`SHA-256: 9f7b8c6278cc3547...`) | timeout | Identique (`0/10` octets) | **FAIL (freeze)** |
| `MNIST` (`Model`, 64-bit DDR3) | **OSS** (`--seed 2`) | `SHA-256: ce050811eff92ae5...`, `sys_clk=29.17 MHz` | timeout | Identique (`0/10` octets sur `'R'`) | **FAIL (freeze)** |
| `MNIST` (`Model`, 64-bit DDR3, **même `.v`**) | **Gowin IDE** (`gw_sh`) | même Verilog `TangPrimer20kDdr3SoC.v` | OK | `digit 3 \| HW 3 (50.8%) \| NumPy 3 (58.3%) \| agree: yes` (`max\|dLogit\| = 0.9849`) | **PASS** |
| `MNIST` (`Model`, BSRAM seul, sans DDR3) | **OSS** (`tang-primer-20k`) | mêmes `10 DPX9B + 1 SDPX9B` + `16 DPB` | OK | `digit 3 \| HW 3 (50.8%) \| agree: yes` (logits identiques à l'IDE) | **PASS** |
| `Universal1DDemo` (128-bit DDR3) | **OSS** | `0 BSRAM` | `0x0b` | `R = 7f7f` (`[127, 127]`), bit-exact avec `test_vectors.json` | **PASS** |
| `Universal1DDemo` (64-bit DDR3) | **OSS** (`build/step4_1d_hw_64b/top.fs`) | `12,141 LUT4`, `6,055 FF`, `0 BSRAM`, `12 DSP` (`MULT18X18`), `102.53 MHz` | **`0x0b`** (`done=1`, `out_valid=1`) | Ne bloque pas, mais `'R'` renvoie **`7f01` (`[127, 1]`)** au lieu de `7f7f` (`[127, 127]`) | **FAIL (calcul faux)** |
| `Universal1DDemo` (64-bit DDR3, **même `.v`**) | **Gowin IDE** (`build/step4_1d_hw_64b_ide/.../TangPrimer20kDdr3SoC.fs`) | même Verilog `TangPrimer20kDdr3SoC.v` | **`0x0b`** | `R = 7f7f` (`[127, 127]`), `all_ones` = `[22, 22]`, `bias=[20,40]` seul = `[10, 20]` | **PASS (100 % bit-exact)** |

---

## 4. Sondes de diagnostic détaillées sur `Universal1DDemo` 64-bit

Ce test utilise un tout petit modèle (`Conv1D(2->2, k=3, I16)` → `AvgPool1D(2,2)` → `ReLU` → `Flatten` → `Linear(6->2, I16)` → `Requantize(shift=1, I8)`), avec **`0 BSRAM`** côté modèle.

### 4.1 Vérification mémoire DDR3 et RTL généré
- **Relecture UART `'D'`** après écriture `'W'` de `img` (`16` octets à `0x10000`) et `w64` (`56` octets alignés 64-bit à `0x20000` selon `WeightMemoryLayout.scala`) :
  - `0x10000` : `fc03fb02fa01f900` (exact)
  - `0x10008` : `07ff06fe05fd04fc` (exact)
  - `0x20000`–`0x20030` (`7` mots de 64 bits) : 100 % exacts.
- **Adresses et longueurs DMA dans `rtl/TangPrimer20kDdr3SoC.v`** (conformes au layout 64-bit) :
  - `dMAReader_5` (`Conv1D` weights, `+0x00`) : `len = 16'h0001` (2 beats = 16 B)
  - `dMAReader_6` (`Conv1D` bias, `+0x10`) : `len = 16'h0` (1 beat = 8 B)
  - `dMAReader_7` (`Linear` weights, `+0x18`) : `len = 16'h0002` (3 beats = 24 B)
  - `dMAReader_8` (`Linear` bias, `+0x30`) : `len = 16'h0` (1 beat = 8 B)

### 4.2 Comparaison OSS vs Gowin IDE (même `TangPrimer20kDdr3SoC.v`)

| Vecteur injecté en DDR3 | Oracle attendu (`Requantize(shift=1)` RNE) | OSS (`step4_1d_hw_64b`) | Gowin IDE (`step4_1d_hw_64b_ide`) |
|---|---|---|---|
| `img` + `w64` (vecteurs déterministes) | `[127, 127]` (`0x7f7f`, `lin=[412, 334]`) | **`[127, 1]` (`0x7f01`)** (3/3 runs identiques) | **`[127, 127]` (`0x7f7f`)** |
| `img = 0` + `w64` (`bias=[10, 20]`) | `[21, 18]` (ou `[17, 17]` si `bias=[1, 2]`) | **`[32, 1]` (`0x2001`)** | — |
| `all_ones` (`img=1`, tous poids/biais=`1`) | `[22, 22]` (`0x1616`, `(6*7+1)>>1` RNE) | **`[42, 1]` (`0x2a01`)** | **`[22, 22]` (`0x1616`)** |
| `all_zero` + `Linear bias = [20, 40]` à `0x30` | `[10, 20]` (`0x0a14`) | **`[0, 1]` (`0x0001`)** *(idem si placé à `0x28`, `0x38`, `0x40`)* | **`[10, 20]` (`0x0a14`)** |

**Constats clés sur la corruption OSS en 64-bit :**
- Le 2e logit `R[1]` reste **bloqué à `0x01`** quelle que soit l'entrée (même avec toute la mémoire à zéro).
- Sur `all_zero + bias=[20, 40]`, `R[0]` sort à `0` (`0x00`) au lieu de `10` (`0x0a`), comme si le biais `Linear` (`0x30`, `len=0` soit un read 1 beat sur `dMAReader_8`) ou la phase `BiasAddOp` recevait de mauvaises données.
- Sur `all_ones`, `R[0] = 42` (`0x2a`) au lieu de `22` (`0x16`).

---

## 5. Vérifications annexes / Fausses pistes écartées

- **Simulation Verilator (`SimTop64`) sur `MNIST` 64-bit** : passée avec `0` et `10` cycles de latence simulée (`status = 0x0b`, `rdCount = 257`, `wrCount = 465`).
- **Horloge / contraintes SDC / seed** : `--freq 27` produit un bitstream bit-identique (contraint déjà géré), et `--seed 2` bloque à l'identique sur `MNIST` 64-bit OSS.
- **Warnings `Warning: Failed to route net ... using dedicated routing`** dans `nextpnr-himbaechel` (`Routing globals...`) : présents aussi dans `build/step4_1d_hw/build.log` (102 occurrences sur le build **128-bit OSS qui passe**). `nextpnr` bascule simplement vers un routage classique (`is routed using segments`). Ce n'est pas l'indicateur du bug.

---

## 6. Conclusion & pistes pour la reprise

1. **Verdict** : le problème est **100 % isolé côté toolchain OSS** (Yosys / `nextpnr-himbaechel` / `gowin_pack`), pas côté Scala ni côté contrôleur DDR3.
2. **Pourquoi `Universal1DDemo` 64-bit OSS est une bien meilleure repro que `MNIST` pour débugger la toolchain OSS** :
   - Il ne freeze pas (`S = 0x0b`).
   - Il a **`0 BSRAM`** côté accélérateur.
   - Il échoue de façon simple et déterministe même sur `all_zero + bias=[20, 40]` (`[0, 1]` vs `[10, 20]`).
3. **Prochaines étapes possibles à la reprise** :
   - Tester `MNIST` en **128-bit** (ou recompiler `Model` avec `axiConfig = 128`) sous OSS pour voir si le 128-bit contourne aussi le freeze `S = 0x03`, comme `Universal1DDemo` 128-bit contourne `[127, 1]`.
   - Sur `Universal1DDemo` 64-bit OSS, isoler l'étape OSS coupable :
     - Comparer le JSON / Verilog post-synthèse Yosys (ex. simulation du netlist post-`synth_gowin`, ou test sans `preserve_keep_regs` dans `cli/spinalml_cli/build_runner.py`).
     - Si le post-Yosys est juste, investiguer côté `nextpnr-himbaechel` (`--router router1`, placement DSP/BSRAM) ou `gowin_pack` sur ce cas `0 BSRAM`.
