# Session 2026-12-15 (suite) — Isolation `RAM16SDP4`, `router2` vs `router1` et test `MNIST` DDR3 sous OSS

- **Contexte** : Suite de l'investigation ouverte dans [2026-12-15-oss-64bit-lutram-mult18x18-session.md](2026-12-15-oss-64bit-lutram-mult18x18-session.md) sur `GW2A-LV18PG256C8/I7` (`GW2A-18C`), divisée en 2 parties :
  - **Partie 1 (en cours)** : bugs d'exécution/corruption sous toolchain OSS (`yosys` + `nextpnr-himbaechel` + `apicula`, initialement attribués à `RAM16SDP4`).
  - **Partie 2 (différée)** : `MULT18X18` signé sous OSS (`0102` vs `7f7f` sur `Universal1DDemo`).
- **Branches actives** : `fix-gw2a-ram16sdp4` (créées depuis `ddr3-clean` sur `E:\REPO-HW-ML\apicula` et `E:\REPO-HW-ML\nextpnr`, sans modifications commitées à ce stade).
- **Artéfacts de diagnostic générés (hors repos)** : `C:\Users\leona\.gemini\antigravity\brain\ec8b3ccb-f4e4-4644-82b5-2ba2ed613edd\scratch\ram16_probe\`.

---

## 1. Preuves matérielles sur `Universal1DDemo` (`COM8`, sondes `0xF0000000`)

Les registres de sonde instrumentés dans `TangPrimer20kDdr3SoC.v` ont permis d'isoler strictement le périmètre DDR3 / pont AXI vs accélérateur `soc_acc` (`Universal1DDemo`) sur le FPGA réel (`COM8`) :

1. **La DDR3 et la lecture AXI sont 100 % hors de cause sur `probe_64b_oss` (`seed1`) et `seed2`** :
   - Sur `seed2`, la relecture directe `W`/`D` à `0x10000` est 100 % bit-exact (`0000000000000000`, `1122334455667788`, `a0a1a2a3a4a5a6a7`).
   - Après déclenchement avec les vecteurs golden (`test_vectors.json`), les trois builds `probe_64b_oss`, `seed2` et `probe_64b_oss_nolutram` enregistrent exactement les mêmes compteurs et le même hash d'entrée AXI côté `soc_acc` :
     - `0xf0000000` : `Ar=12`, `R=15`, `RLast=12` (`0c000f000c000202` pour `seed1`/`nolutram`, `0c000f000c000000` pour `seed2` car `AccOut=0, BridgeOut=0`).
     - `0xf0000008 = 295856def7ffc890`, `0xf0000018 = 07ff06fe05fd04fc`, `0xf0000020 = 0100000200080001`.
2. **La divergence se produit entièrement à l'intérieur de `soc_acc`**, alors que ses `270` `RAM16SDP4` ne stockent que de la donnée (FIFOs / double-buffers, aucune FSM).

---

## 2. Expérience décisive 2x2 (`nolutram_s2` vs `router1_s1`)

Pour trancher entre un bug spécifique à `RAM16SDP4` et un bug plus général de placement/routage (`nextpnr`) ou de bitstream (`apicula`), deux bitstreams ont été construits à partir des `synth.json` existants et testés sur `COM8` :

| Build | `RAM16SDP4` (`soc_acc`) | `MULT18X18` | Routeur | Seed | Sortie `COM8` (`0xf0000010`) | Sonde AXI (`0xf0000000`) | Verdict Partie 1 |
|---|---:|---:|---|---:|---|---|---|
| `probe_64b_oss` | `270` | `12` | `router2` | `1` | `[4, 20]` (`0414`) | `0c000f000c000202` | **Échec** |
| `seed2` | `270` | `12` | `router2` | `2` | **Deadlock** (`Busy=1`) | `0c000f000c000000` | **Échec** |
| `probe_64b_oss_nolutram` | `0` | `12` | `router2` | `1` | `[1, 2]` (`0102`) | `0c000f000c000202` | **OK** (reste bug DSP Partie 2) |
| **`nolutram_s2`** | **`0`** | **`12`** | **`router2`** | **`2`** | **`[1, 4]` (`0104`)** | **`0c000f000c000202`** | **Échec (malgré 0 `RAM16SDP4` dans `soc_acc`)** |
| **`router1_s1`** | **`270`** | **`12`** | **`router1`** | **`1`** | **`[1, 2]` (`0102`)** | **`0c000f000c000202`** | **OK (identique à `nolutram` s1)** |
| `probe_64b_oss_nolutram_nodsp` *(session préc.)* | `0` | `0` | `router2` | `1` | Corruption `wFifo` (`W`/`D` octets `1,2,3,4,7 \|= 0x01`) | — | **Échec** |

### Détails observés sur les deux nouveaux runs

- **`nolutram_s2`** (`synth.json` de `probe_64b_oss_nolutram`, `--router router2 --seed 2`) :
  - Timing `nextpnr` PASS : `sys_clk` 57.42 MHz (12 MHz), `io_fclk` 623.83 MHz (303.77 MHz), `io_pclk` 100.92 MHz (75.94 MHz).
  - Sondes sur `COM8` : `0xf0000000 = 0c000f000c000202`, `0xf0000010 = 010401040f00ffff`, `0xf0000020 = 0100000200080001`, `0x10000 = fc03fb02fa01f900`.
  - **Preuve** : Même avec **0 `RAM16SDP4` dans `soc_acc`**, un simple changement de seed sous `router2` corrompt la sortie (`[1, 4]` au lieu de `[1, 2]`).
- **`router1_s1`** (`synth.json` identique à `probe_64b_oss`, `--router router1 --seed 1`) :
  - Timing `nextpnr` PASS : `sys_clk` 59.14 MHz (12 MHz), `io_fclk` 623.83 MHz (303.77 MHz), `io_pclk` 100.22 MHz (75.94 MHz), `22 warnings`, `0 errors` (plusieurs warnings *"Failed to route net ... to X0Y32/CLK2 using dedicated routing"* basculés en routage général).
  - Sondes sur `COM8` : `0xf0000000 = 0c000f000c000202`, `0xf0000008 = 295856def7ffc890`, `0xf0000010 = 010201020f00ffff`, `0xf0000018 = 07ff06fe05fd04fc`, `0xf0000020 = 0100000200080001`, `0x10000 = fc03fb02fa01f900`.
  - **Preuve** : À `synth.json` et `--seed 1` strictement identiques, passer de `router2` à `router1` fait fonctionner la DDR3 et les `270` `RAM16SDP4` de `soc_acc` exactement comme `probe_64b_oss_nolutram` (`0414` → `0102`).

---

## 3. Audits statiques (pistes écartées côté packing / bitstream / `RAM16SDP4`)

Vérifiés par scripts d'audit sur `probe_64b_oss`, `seed2` et `probe_64b_oss_nolutram_nodsp` :
1. **Timing Fmax** : les 4 builds (`probe_64b_oss`, `seed2`, `probe_64b_oss_nolutram`, `probe_64b_oss_nolutram_nodsp`) passent `io_pclk` (93–98 MHz vs 75.94 MHz), `io_fclk` (453–624 MHz vs 303.77 MHz) et `sys_clk` (56–62 MHz vs 12 MHz).
2. **Conflits BEL / `pnr.json` vs `top.fs`** :
   - Sur toutes les tuiles `RAM16SDP4` (`355` sur `seed1`/`seed2`, `85` sur `nolutram_nodsp`) : `0` conflit avec d'autres BELs (`Non-(RAM/LUT0..3) = {}`), `CE2 = VCC` partout, tous les `LUT0..3` INITs à `0`, `0` `missing_pip`, `0` `multi_drv`, `0` fil étranger traversant les pins internes des `RAM16SDP4`, `0` BEL manquant sur tout le chip.
   - `gowin_pack` sur `probe_64b_oss/pnr.json` est bit-exact avec `probe_64b_oss/top.fs` (`fc /b` = 0 diff).
   - La netlist dépaquetée par `gowin_unpack` (`seed2_unpacked.v`) contient `355` `RAM16SDP4`, `356 090` assignations, `0` multi-driver, `0` entrée non-drivée (hors `LB`/`VSS`).
3. **Routage long-wire (`LW` : `LT`/`LBO`/`LB`/`LWT`/`LWB`, splitters `(0/17/36/54, 27)`)** : tous les fusibles PIP/splitters correspondent, aucune cellule parasite sur les tuiles `lw_gates`, et des builds sains (`step4_1d_hw`, `probe_64b_oss_nolutram`) utilisent les mêmes ressources `LW`.
4. **Symétrie `wFifo` (`nolutram_nodsp`)** : les octets sains (`0, 5, 6`) et corrompus (`1, 2, 3, 4, 7`, `|= 0x01`) partagent la même structure logique (`DI0 <- LUT3 <- BSRAM`, `DO0 -> LUT3 -> LUT4 -> DFFE`).

---

## 4. Test `MNIST` DDR3 avec `router1` (`mnist_router1`) vs IDE

Utilisation de `E:\spinalML\build\mnist_ddr3\synth.json` (`14 906 LUT4` (71 %), `246 RAM16SDP4`, `11 BSRAM`, `5 MULT18X18` d'après `mnist_ddr3_27mhz/nextpnr.log`) :

1. **Baseline Gowin IDE (`build\mnist_ddr3_ide\impl\pnr\TangPrimer20kDdr3SoC.fs`) sur `COM8`** :
   - `examples\Mnist\inference.py --selftest-only --port COM8` **PASS** :
     - `digit 3 | HW pred 3 (50.8%) | NumPy pred 3 (58.3%) | agree : yes | max|dLogit| : 0.9849`
     - `HW logits : -7.50 -6.00 -5.00 -1.25 -3.25 -2.00 -3.50 -4.50 -3.00 -6.00`.
2. **Test `mnist_router1` (`--router router1 --seed 1`, `BUILD DONE rc=0` en 13m32s)** :
   - Rapport `pnr.log` : `24 warnings, 0 errors`, `io_fclk` 391.24 MHz (`PASS at 303.77 MHz`), `io_pclk` 91.57 MHz (`PASS at 75.94 MHz`), `sys_clk` 29.76 MHz (`constraining clock net 'sys_clk' to 27.00 MHz` au début du log, `PASS at 12.00 MHz` dans le résumé final).
   - **DDR3 / UART fonctionnels avant déclenchement** :
     - `V: 01`, `S: 01`, test `W`/`D` à `0x10000` (`1122334455667788`) OK.
     - Upload `W` des `2936` octets de poids (`Mnist_weights.npz`) à `0x20000` + relecture `D 0x20000 = 1b62bf51a42f050c` (**100 % bit-exact**), upload des `784` octets d'image à `0x10000`, `S: 01`.
   - **Échec après déclenchement (`C 0x00 = 1`)** :
     - `inference.py --selftest-only` lève `TimeoutError: Expected 10 bytes, received 0` sur `'R'`.
     - Requête `'S'` seule (sans `'R'`) 200 ms après `C 0x00 = 1` retourne **`Status: 0x43`** (`0100_0011`).
     - D'après `E:\spinalML\build\mnist_ddr3_ide\src\TangPrimer20kDdr3SoC.v:1218` (`statusByte = {io_statusArValid, io_statusRValid, csrAwValidR, csrWValidR, io_outStream_valid, io_accDone, io_accBusy, 1'b1}`), `0x43` signifie :
       - `io_accBusy = 1` (bit 1 : l'accélérateur reste bloqué)
       - `io_accDone = 0` (bit 2), `io_outStream_valid = 0` (bit 3)
       - **`io_statusRValid = 1` (bit 6)** : le canal AXI `R` côté pont DDR3/accélérateur est actif/bloqué sans handshake complet.

---

## 5. Observation annexe en simulation (`tb_u1d.v`)

- Dans un mini-testbench `iverilog` isolant `Universal1DDemo` seul (`tb_u1d.v`), le RTL comportemental émet bien les `12` requêtes `AR` (`4` poids + `8` image) avant de stagner dans ce TB incomplet (`imgDoubleBuffer_io_tileReady = 0`, `out_cnt = 0`).
- En revanche, le netlist post-Yosys (`synth_gowin -nodsp -top Universal1DDemo`) ne produit que `4` `AR` en simulation `iverilog` (pistes probables : initialisation/GSR/reset des primitives `cells_sim.v` dans le TB, car sur FPGA le même `synth_gowin -nodsp` exécute bien les `12` `AR`).

---

## 6. Synthèse et pistes pour la reprise

1. **`RAM16SDP4` n'est pas le déclencheur unique** : `nolutram_s2` (0 `RAM16SDP4` dans `soc_acc`, `router2 --seed 2`) échoue (`[1, 4]`), et `router1_s1` (`270` `RAM16SDP4`, `--router router1 --seed 1`) fonctionne comme `nolutram` (`[1, 2]`).
2. **`router1` corrige `Universal1DDemo` `seed1`, mais pas encore `MNIST` (`Status = 0x43`, `io_statusRValid=1` + `io_accBusy=1`)** : cela indique que la cause racine concerne un mécanisme général de placement/routage ou bitstream (`nextpnr`/`apicula` sur `GW2A-18C`) qui se manifeste beaucoup plus fortement sous `router2`, et reste capable de casser un chemin critique/hold/horloge/PIP sous `router1` quand le design devient plus dense (`mnist_router1`).
3. **Actions recommandées à la reprise** :
   - Tester `router1` sur `seed2` (`Universal1DDemo`) et sur `probe_64b_oss_nolutram_nodsp` pour voir si `router1` élimine le deadlock `seed2` et la corruption `wFifo |= 0x01`.
   - Différencier `probe_64b_oss` (`router2`, `0414`) vs `router1_s1` (`router1`, `0102`) au niveau `pnr.json` / `top.fs` (à `synth.json` et `--seed 1` identiques) : inspecter les types de wires/PIPs choisis par `router2`, les warnings `CLK2` / dédiés, et la présence éventuelle de **violations de hold** ou d'un PIP mal encodé dans `apicula` pour `GW2A-18C`.
   - Vérifier côté `mnist_router1` pourquoi `io_statusRValid` reste à `1` (chemin `R` DDR3↔`soc_acc`, domaine `sys_clk` / `pclk` / `axi4CC`, ou `24 warnings` de routage).
   - Une fois la Partie 1 résolue, passer à la **Partie 2** (`MULT18X18` signé sous OSS).
