# Session 2026-12-15 — Isolation des bugs OSS (`RAM16SDP4` + signe `MULT18X18`) sur `Universal1DDemo` 64-bit

Suite de [2026-12-14-oss-64bit-ddr3-toolchain-session.md](2026-12-14-oss-64bit-ddr3-toolchain-session.md).

## 1. Instrumentation mise en place (`UartSoC.scala`)

Ajout de 5 sondes 64-bit temporaires dans `spinalML/src/spinalML/io/UartSoC.scala` (remises à zéro sur écriture `CSR 0x00`, lues via la commande UART `'D'` sur `0xF000_0000`–`0xF000_0020`) :
- `0xF000_0000` : `arFireCnt`, `rFireCnt`, `rLastCnt`, `accOutCnt`, `bridgeOutCnt`
- `0xF000_0008` : `rDataHash` (`rHash.rotateLeft(1) ^ rData64` sur chaque `acc.io.axiMaster.r.fire`)
- `0xF000_0010` : `accOutByte0/1`, `bridgeByte0/1`, `expBeats = sum(ar.len + 1)`, `busyCycles`
- `0xF000_0018` : `lastRData`
- `0xF000_0020` : premier et dernier `(ar.addr[23:0], ar.len)`

Compilation SpinalHDL avec `--soc --board tang-primer-20k-ddr3 --word-width 64`, puis builds **Gowin IDE** (`build/probe_64b_ide`) et **OSS** (`build/probe_64b_oss`) à partir exactement du même `rtl/TangPrimer20kDdr3SoC.v`.

---

## 2. Preuve A/B : la DDR3 et le pont AXI64 ne sont pas en cause

### 2.1 Comparaison des sondes AXI (`COM8`)
- **`all_ones`** : `arFire = 12`, `expBeats = 15`, `rFire = 15`, `rLast = 12`, **`rHash = 0x809f809f809f809f`** — **100 % identique** entre IDE et OSS :
  - Gowin IDE → `R = 1616` (`[22, 22]`)
  - OSS → `R = 3636` (`[54, 54]`) au `run0`, puis `2626` (`[38, 38]`) aux `run1` & `run2`
- **`w64 + img`** :
  - OSS → **`rHash = 0xa9c8f5f7d5564d29`**, qui correspond **bit pour bit au hash théorique Python** de la séquence des 15 beats `[convW0, convW1, convB, linW0, linW1, linW2, linB, img0×4, img1×4]`, avec `0` erreur de relecture `'D'` sur `0x10000..0x20030`.
  - Malgré ce `rHash` exact, OSS sort `1110` (`[17, 16]`) au `run0`, puis `624a` (`[98, 74]`) aux `run1` & `run2` (IDE : `rHash = 0xa9c8f5f7da564d29`, `R = 7f7f` `[127, 127]`).
- Dans tous les cas sous OSS, `accBytes == brBytes == R` (`UartBridge` hors de cause).

---

## 3. Isolation couche par couche sous OSS (`build/probe_64b_oss/top.fs`)

| Cas injecté (`COM8`) | Attendu / IDE | OSS (`probe_64b_oss`) | Conclusion |
|---|---|---|---|
| `lin_only` (`convW=0`, `convB=[2,4]`, `linW=1`, `linB=0`) | `[9, 9]` | **`[9, 9]`** (`run0`, `run1`) | `Conv1D bias`, `AvgPool1D`, `ReLU`, `Flatten`, `Linear`, `Requantize` sains |
| `lin_asym` (`convW=0`, `linW row0=1, row1=2`) | `[9, 18]` | **`[9, 18]`** (`run0`, `run1`, `run2`) | `Linear` lit bien ses deux lignes (`addr=0` et `addr=1`) |
| `A` (`img=1`, `convW=0`, `convB=[2,4]`) | `[9, 9]` | **`[9, 9]`** (`run0`, `run1`) | `dmaImg` + `Seq2Col` OK si `convW=0` |
| `B` (`img=0`, `convW=1`, `convB=[2,4]`) | `[9, 9]` | **`[9, 9]`** (`run0`, `run1`) | OK si `img=0` |
| `C` (`img=1`, `convW[0]=1`, `convB=0`, après `B`) | `[3, 3]` dès `C#0` | **`C#0=[9, 9]`** (résidu de `B` !), **`C#1=[2, 2]`** | Données périmées au changement de poids + perte de moitié |
| `D` (`img=2`, mêmes poids que `C`) | `[6, 6]` dès `D#0` | **`D#0=[3, 3]`**, **`D#1=[3, 3]`** | L'image passe dès `#0`, mais `Conv1D` ne sort que la moitié |

### Balayage poids par poids `convW[0..11] = 2` (attendu `[3, 3]` = `0303`)
- `convW[0..3]` (`o = 0`, poids 0..3) → `run2 = 0303` (mais `convW[0]` donne `0000` au `run0`, `convW[2]` donne `0606` au `run1`).
- `convW[4..5]` (`o = 0`, poids 4..5) → **`run2 = 0606`** (duplication vers `o = 1`).
- `convW[6..11]` (`o = 1`, poids 6..11, soit **`addr = 1`** dans `streamDoubleBuffer_7` et `conv1DLayer_1.matmulOp_2.streamDoubleBuffer_7`) → **`run2 = 0000` sur tous les 6 poids**, avec des résidus des écritures précédentes aux `run0`/`run1`.

Dans `build/probe_64b_oss/build.log`, Yosys `MEMORY_LIBMAP` a mappé tous les `memPing`/`memPong` (`[0:1]` × 48 bits) vers `$__GOWIN_LUTRAM_` (`355` cellules `RAM16SDP4`).

---

## 4. Test avec `synth_gowin -nolutram` (`build/probe_64b_oss_nolutram/top.fs`)

En ajoutant `-nolutram` à `synth_gowin`, Yosys descend de **`355` à `85` `RAM16SDP4`** (seules les 5 FIFOs DDR3 annotées `ram_style = "distributed"` restent en LUTRAM ; tous les `StreamDoubleBuffer` passent en bascules `DFF`).

### 4.1 Bug n°1 confirmé et éliminé par `-nolutram` (`RAM16SDP4`)
Sur `COM8`, tous les cas à entrées/poids non négatifs deviennent **100 % bit-exacts et constants sur `run0 == run1 == run2`** :
- `all_ones` → **`1616` (`[22, 22]`)** × 3 (au lieu de `3636` / `2626`)
- `zero + bias=[20, 40]` → **`0a14` (`[10, 20]`)** × 3
- `convW[0] = 2` → **`0303` (`[3, 3]`)** × 3 (plus de `0000` au `run0`)
- `convW[6] = 2` (`o = 1`, `addr = 1`) → **`0303` (`[3, 3]`)** × 3 (au lieu de `0606 -> 0303 -> 0000`)
- `w64 + pos_img(1..7)` → **`7f7f` (`[127, 127]`)**
- `w64 + all_ones_img` → **`7f7f` (`[127, 127]`)**

### 4.2 Bug n°2 isolé juste derrière : arithmétique signée sur `Conv1D` (`MULT18X18`)
Même avec `-nolutram`, **`w64 + img`** (où `img` contient des octets négatifs `-4..-7` et `rHash = 0xa9c8f5f7d5564d29` est exact) sort **`0001` (`[0, 1]`)** × 3 au lieu de `[127, 127]`.

Tests ciblés sur `COM8` (`probe_64b_oss_nolutram`) :
- `pos_img(+1) + convW(+1) + convB(+10)` → **`3030` (`[48, 48]`)** *(attendu `48, 48`)*
- `neg_img(-1) + convW(+1) + convB(+10)` → **`0000` (`[0, 0]`)** *(attendu `(-6 + 10) = +4` → `0c0c` `[12, 12]`)*
- `pos_img(+1) + negW(-1) + convB(+10)` → **`0000` (`[0, 0]`)** *(attendu `0c0c` `[12, 12]`)*

Dans `build/probe_64b_oss_nolutram/pnr.json`, les 12 primitives `MULT18X18` ont pourtant `ASIGN = $PACKER_VCC`, `BSIGN = $PACKER_VCC`, `AREG = 0`, `BREG = 0`, `OUT_REG = 1`.

---

## 5. Test `-nolutram` + `--no-dsp` (`build/probe_64b_oss_nolutram_nodsp/top.fs`)

Compilation avec `--no-dsp --soc --board tang-primer-20k-ddr3 --word-width 64` puis synthèse `yosys -nolutram` (`4,693 LUT4`, `2,464 ALU`, `85 RAM16SDP4`, `0 MULT18X18`, `Fmax sys_clk = 62.36 MHz`, `pclk = 97.01 MHz`, `fclk = 493.34 MHz`).

- **Résultat sur `COM8`** : tous les tests renvoient **`R = 7f7f` (`[127, 127]`)** — y compris `all_zero` (`0x00`), `all_ones`, `zero + bias`, `neg_img(-1)`, `pos_img(+1)`, `convW[6]=2` — et les sondes montrent que la DDR3 elle-même corrompt désormais les lectures/écritures `'W'`/`'D'` de façon systématique sur ce placement (même après re-flash) :
  - écriture `0x0000000000000000` à `0x10000` → relecture `'D'` = **`0001010101000001`** (octets `1, 2, 3, 4, 7` forcés à `| 0x01`)
  - écriture `0x1122334455667788` à `0x10000` → relecture `'D'` = **`1123334555667789`** (octets `1, 3, 7` passés à `| 0x01`)
- **Conséquence** : la corruption mémoire côté DDR3 (`85 RAM16SDP4` encore présentes dans `wFifo`/`rFifo`/`cmdQueue` de `Ddr3Axi4Bridge` via `ram_style = "distributed"`, ou marge calibration PHY sous OSS) empêche d'isoler proprement `--no-dsp` sur ce bitstream.

---

## 6. Test `0 RAM16SDP4` (`setattr -unset ram_style` + `-nolutram`) + `--no-dsp` (`build/probe_64b_oss_zero_lutram_nodsp`)

Pour supprimer aussi les `85 RAM16SDP4` restantes de `Ddr3Axi4Bridge` (`DistLowLatencyFifo`, dont SpinalHDL émet automatiquement `(* ram_style = "distributed" *)` sur `Mem.readAsync`), ajout de `setattr -unset ram_style; setattr -unset ram_style */m:*` dans Yosys avant `synth_gowin -nodsp -nolutram` (`DistLowLatencyFifo.scala` laissé propre).

- **Synthèse Yosys (`yosys2.log`)** : **`0 RAM16SDP4`**, **`0 MULT18X18`**, `8,256 LUT4` (+ `5,173 LUT3`, `1,732 LUT2`, `456 LUT1`, `2,469 ALU`), `~13k DFF*`.
- **PnR (`nextpnr-himbaechel`, `pnr.log`)** : échec (`pnr_rc = 125`) — `LUT4: 18,535/20,736 (89%)`, `DFF: 13,038/15,552 (83%)`, `ALU: 2,918 (18%)`, `RAM16SDP4: 0` → `ERROR: Unable to find legal placement for all cells, design is probably at utilisation limit.`

---

## 7. Prochaines pistes à la reprise

1. **Corriger le vrai coupable (`nextpnr` / `apycula` sur `RAM16SDP4` et `MULT18X18`)** plutôt que de tout passer en `DFF + LUT`, puisque cumuler `0 RAM16SDP4` et `--no-dsp` sature la GW2A-18 (`89% LUT4 / 83% DFF`).
2. **En test intermédiaire léger (si besoin)** : tester `0 RAM16SDP4` **en gardant les `12 MULT18X18`** (sans `--no-dsp`, ce qui économise ~`4,600` LUT/ALU et tient largement) pour vérifier si passer `Ddr3Axi4Bridge` en FFs stabilise la DDR3 sous OSS quel que soit le placement, et regarder pourquoi `neg_img(-1)` / `negW(-1)` donnent `0` avec `MULT18X18` sous OSS/`apycula`.
