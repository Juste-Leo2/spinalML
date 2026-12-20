# Session 2026-12-20 : Montee en frequence `io_pclk` (`75.94 MHz` sync) et divergence `v8`..`v12` sur MNIST (`Tang Primer 20K DDR3`)

- **Date** : `2026-12-20`
- **Branche** : `perf/clock-timing-75mhz` (dernier commit RTL `9624de5`, plus modifications locales non commitees pour `v12` dans `GemmFoldedEngine.scala` et `--128` dans `examples/Mnist/inference.py`)
- **Cible** : `TangPrimer20kDdr3SoC` (`GW2A-LV18PG256C8/I7`, `GW2A-18C`), AXI4 128 bits, `useAsyncAxiClock = false` (SoC + `GemmFolded` synchrones sur `io_pclk = 75.94 MHz`, `io_fclk = 303.77 MHz`)
- **Mode de flashage** : SRAM volatile uniquement (`cli/main.py flash ... --board tang-primer-20k-ddr3`, sans `--flash`)

---

## 1. Resume des tests materiels sur `COM8` (`--128`)

Tous les tests ont ete executes avec :
```powershell
.\.venv\Scripts\python.exe examples\Mnist\inference.py --selftest-only --port COM8 --128
```
La reference NumPy (`SW logits`) pour l'image selftest `digit 3` est :
`-7.75 -6.25 -5.00 -1.50 -3.75 -2.50 -3.75 -5.00 -4.00 -7.25` (prediction `3`, confiance `57.6%`).

| Bitstream | Mode horloge SoC | `io_pclk` PnR (`cible 75.94 MHz`) | `io_fclk` PnR (`cible 303.77 MHz`) | Selftest MNIST `COM8 --128` | Comportement observe |
|---|---|---:|---:|---|---|
| `out/mnist_t2_hw/top.fs` | Async `27 MHz` (`useAsyncAxiClock = true`) | `99.83 MHz` (PASS) | `391.24 MHz` (PASS) | `digit 3`, `max\|dLogit\| = 0.0000` | Bit-exact (`logits bit-exact : yes`) |
| `out/mnist_sync75_hw_v8/top.fs` | Sync `75.94 MHz` (`useAsyncAxiClock = false`) | `69.50 MHz` (FAIL) | `482.63 MHz` (PASS) | Run 1 : `digit 6`, `2.5000` (`MISS`) ; Run 2 : `digit 2`, `2.7500` (`MISS`) | Erreurs variables d'un run a l'autre (gigue) |
| `out/mnist_sync75_hw_v9/top.fs` | Sync `75.94 MHz` (`useAsyncAxiClock = false`) | `68.91 MHz` (FAIL) | `620.35 MHz` (PASS) | Run 1 : `digit 3`, `0.2500` (`-5.25` au lieu de `-5.00`) ; Run 2 : **`digit 3`, `0.0000`** | Quasiment exact puis bit-exact au run 2 |
| `out/mnist_sync75_hw_v10/top.fs` | Sync `75.94 MHz` (`9624de5` : `cmdReadyReg` + pre-clear `dmaW`) | `75.52 MHz` (FAIL, `-73 ps`) | `623.83 MHz` (PASS) | Run 1 : `digit 3`, `4.0000` (`-3.75 -3.50 -2.25 -1.25 ...`) ; Run 2 : `digit 3`, `4.0000` (`-3.75 -3.25 -2.50 -1.25 ...`) | Decalage net des logits + legere gigue entre runs |
| `out/mnist_sync75_hw_v12/top.fs` | Sync `75.94 MHz` (`9624de5` + pipeline `planValidReg` / `planBeatsReg` 2 cycles) | **`83.06 MHz` (PASS, `+7.12 MHz`)** | `581.40 MHz` (PASS) | 3 runs sur 2 flashs SRAM (apres debranchement/rebranchement) : `digit 6`, `6.5000` (`-1.25 -0.25 -0.50 -0.75 -1.50 -0.50 +0.25 -0.50 -1.75 -1.75`) | **100 % deterministe**, gigue nulle, mais logits faux |

---

## 2. Mesures PnR et chemin critique sur `v12`

Extrait de `out/mnist_sync75_hw_v12/build.log` et du resume CLI :
- **Placement / routage `nextpnr-himbaechel`** : `HeAP 105.25s`, `SA 77.80s` (`wirelen = 99898`), `router2` converge en `15` iterations (`37.22s`, `overused = 0`), temps total de build `546.3s`.
- **Timing `io_pclk`** : `83.06 MHz` (`12.04 ns` = `4.84 ns` logique + `7.20 ns` routage, `PASS at 75.94 MHz`).
- **Nouveau chemin critique `io_pclk` (`12.04 ns`)** : le chemin `FoldedAxiBurst.plan` / `FoldedAxiWriter` (`v10`) a completement disparu ; la pointe actuelle part de `fsm_stateReg_DFFRE_Q_2` et traverse `inChanCnt` / `addrGen` jusqu'a `sramA.0.3_DOB_2_DFFE_Q.D`.
- **Ressources `nextpnr` (`build.log`)** : `13279 LUT4` (`64%`), `6584 DFF` (`42%`), `3696 ALU`, `16 BSRAM` (`34%`), `160 RAM16SDP4` (`24%`) ; resume CLI : `11,527 LUT4`, `5,624 FF`, `16 BSRAM`, `25 MULT`. *(Rappel : dans `build.log`, `v9` avait `13081 LUT4` / `6564 DFF` et `v10` avait `13061 LUT4` / `6564 DFF`.)*

---

## 3. Contre-verifications deja effectuees sur `v12`

1. **Integrite DDR3 UART (`'W'` / `'D'`) sur `v12` (`COM8`)** :
   - Ecriture de l'image selftest (`784 B` a `0x10000`) et des poids 128 bits (`6448 B` a `0x20000`) suivie d'une relecture beat par beat (`'D'`, `len = 0`) : `IMG: checked 784B, mismatches=0`, `WEIGHTS: checked 6448B, mismatches=0`.
   - L'envoi UART et le stockage DDR3 (lectures/ecritures single-beat) sont donc sains sur `v12`.
2. **Preuve formelle sur `v12`** :
   - `FoldedAxiDmaFormal` : `FoldedAxiReaderFormal_bmc` -> `PASS 0 0`, `FoldedAxiWriterFormal_bmc` -> `PASS 0 0`.
3. **Suite de tests Verilator existante sur `v12` (`-j 1`)** :
   - `GemmFoldedEngineTest` : `3/3` tests reussis (`All tests passed.`).
   - `FoldedAcceleratorTest` + `UartSoCTest` : `4/4` tests reussis (`All tests passed.`, dont `MNIST W4A8` en AXI 128 bits avec stress `DramChaos` : `deviation = 0.000`).

---

## 4. Analyse et pistes pour la suite

Le point cle est le contraste entre :
- `v9` (`68.91 MHz`) qui donne `0.2500` puis `0.0000` (bit-exact) sur la carte,
- `v10` (`75.52 MHz`) qui decale les logits (`4.0000`) juste apres l'ajout de `cmdReadyReg` + pre-clear `dmaW`,
- `v12` (`83.06 MHz`) qui elimine toute gigue entre runs mais donne une erreur **100 % deterministe** (`6.5000`).

Une simple insuffisance de Fmax sur `io_pclk` n'explique pas facilement pourquoi `v9` (`68.91 MHz`) reussit tandis que `v12` (`83.06 MHz`) echoue de maniere totalement deterministe. Deux hypotheses restent ouvertes :
1. **Interaction materielle avec le pont DDR3 reel (`DdrAdapter` -> `Axi4ToDdrBurst` -> `Ddr3BurstBridge` -> `Ddr3Controller`)** : `FoldedAcceleratorTest` utilise un esclave AXI4 ideal et `UartSoCTest` ne fait qu'elaborer `TangPrimer20kDdr3SoC` sans le simuler, ce qui laisse la chaine AXI->burst DDR3 reelle hors couverture des tests actuels (en particulier en bursts multi-beats apres `cmdReadyReg` / `planValidReg`).
2. **Effet de placement/routage ou timing controleur DDR3 en mode synchrone** (`io_pclk` passe de `99.83 MHz` sur `mnist_t2_hw` a `83.06 MHz` sur `v12`, sous `nextpnr-himbaechel --ignore-rel-clk` et `router2`).

Prochaines etapes envisagees a la reprise :
- Ajouter/lancer une simulation Verilator incluant `GemmFoldedEngine` + `DdrAdapter` + `Axi4ToDdrBurst` + `Ddr3BurstBridge` (modele DDR burst), et/ou
- Isoler sur carte l'impact exact du delta `v9 -> v10` (`cmdReadyReg`) et de `useAsyncAxiClock = true` sur la base RTL actuelle.
