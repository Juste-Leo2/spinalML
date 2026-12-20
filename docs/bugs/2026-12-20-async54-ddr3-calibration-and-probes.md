# Session 2026-12-20 (suite) : Async 54 MHz, centrage `wstep` et effet `enableDiagProbes`

- **Date** : `2026-12-20`
- **Branche** : `perf/clock-timing-75mhz` (suite de [2026-12-20-sync75-folded-mnist-v8-v12-session.md](2026-12-20-sync75-folded-mnist-v8-v12-session.md))
- **Cible** : `TangPrimer20kDdr3SoC` (`GW2A-LV18PG256C8/I7`, `GW2A-18C`), AXI4 128 bits, `router2` uniquement
- **Flashage** : SRAM volatile uniquement (`cli\main.py flash ... --board tang-primer-20k-ddr3`, jamais `--flash`)
- **Reference SW** (`digit 3`) : `-7.75 -6.25 -5.00 -1.50 -3.75 -2.50 -3.75 -5.00 -4.00 -7.25` (`57.6%`)
- **Probes golden** (`0xF000_0000..0xF000_0020`) : `0x00=2b00c4012b000a0a`, `0x08=4f90fa9c9fd8dd7f` (`pRDataHash` **63:0 uniquement**), `0x10=e1e7e1e7c401ffff`, `0x18=3efeffff06000028`, `0x20=3000000110201802`

---

## 1. Tableau recapitulative de tous les cas testes (`COM8 --128`)

| Bitstream | Horloge SoC | `enableDiagProbes` | Calibration `wstep` | PnR Fmax (`host` / `io_pclk` / `io_fclk`) | DDR3 `'W'`/`'D'` | `pRDataHash` (`63:0`) | Resultat MNIST `COM8 --128` | Nature de l'erreur |
|---|---|---|---|---|---|---|---|---|
| `out/mnist_t2_hw/top.fs` | Async `27.00 MHz` | `true` | Zigzag (`±56`, 1er `8`) | N/A / `99.83` / `391.24 MHz` | OK | `4f90fa9c9fd8dd7f` | **3/3 bit-exact (`0.0000`)** | Aucune |
| `out/mnist_sync75_hw_v8/top.fs` | Sync `75.94 MHz` | `false` | Zigzag (`±56`, 1er `8`) | N/A / `69.50` (FAIL) / `482.63 MHz` | N/A | N/A | MISS (`2.50` / `2.75`) | Gigue variable |
| `out/mnist_sync75_hw_v9/top.fs` | Sync `75.94 MHz` | `false` | Zigzag (`±56`, 1er `8`) | N/A / `68.91` (FAIL) / `620.35 MHz` | N/A | N/A | `0.2500` puis **`0.0000`** | Quasi exact puis exact |
| `out/mnist_sync75_hw_v10/top.fs` | Sync `75.94 MHz` | `false` | Zigzag (`±56`, 1er `8`) | N/A / `75.52` (FAIL, -73 ps) / `623.83 MHz` | N/A | N/A | `4.0000` (`-3.75 -3.50 ...`) | Decale + legere gigue |
| `out/mnist_sync75_hw_v12/top.fs` | Sync `75.94 MHz` | `false` | Zigzag (`±56`, 1er `8`) | N/A / **`83.06`** (PASS) / `581.40 MHz` | `0` erreur | N/A | MISS `6` (`6.5000`, `-1.25 -0.25 ... +0.25 ...`) | **Deterministe**, logits ecrases, `digit 6 = +0.25` |
| `out/mnist_async67_hw/top.fs` | Async `67.50 MHz` | `false` | Zigzag (`±56`, 1er `8`) | `77.67` / `100.37` / `382.85 MHz` | `0` erreur | N/A | MISS `1` (`7.00` / `7.25`, `-0.75 +0.25 ...`) | Legere gigue, logits ecrases |
| `out/mnist_async54_hw/top.fs` | Async `54.00 MHz` | `false` | Zigzag (`±56`, 1er `8`) | `71.50` / `93.17` / `623.83 MHz` | `0` erreur | N/A | MISS `7` (`4.25` / `4.50`, `-2.75/-2.0/-3.25`) | Gigue entre runs sans re-upload |
| `out/mnist_async54_probe_hw/top.fs` | Async `54.00 MHz` | **`true`** | Zigzag (`±56`, 1er `8`) | `63.38` / `92.00` / `421.94 MHz` | OK | `4f90fa9c9fd8dd7f` | **10/10 bit-exact (`0.0000`)** (+5 runs initiaux) | Aucune (reflashe et reverifie) |
| `out/mnist_async54_centered_hw/top.fs` | Async `54.00 MHz` | `false` | Monotone centre (`±64`, pas `2`) | `61.65` / `87.63` / `481.46 MHz` | **`0` erreur** (pre et post) | N/A | MISS `6` (`7.0000`, `-0.75 0.0 -0.5 ... +0.25 ...`) | **100 % deterministe** (3/3 runs sans re-upload) |
| `out/mnist_async54_centered_probe_hw/top.fs` | Async `54.00 MHz` | **`true`** | Monotone centre (`±64`, pas `2`) | **`80.81`** / **`97.70`** / **`512.82 MHz`** | OK | `4f90fa9c9fd8dd7f` (10/10) | **1/10 bit-exact**, 9/10 `±0.25` (`digits 2, 3, 5`) | Petite gigue `±0.25`, **hash `63:0` identique** |
| `out/mnist_async54_hash128_hw/top.fs` | Async `54.00 MHz` | **`true`** (hash `128b`) | Monotone centre (`±64`, pas `2`) | `66.39` / `98.39` / `623.83 MHz` | OK | `lo=4f90fa9c9fd8dd7f` **et** `hi=fe94365a9d2bb3b2` (13/13) | **0/10 bit-exact** (gigue `±0.25..1.5` entre runs) | **DDR3 100 % innocentee** : memes 128 bits en entree, sorties differentes dans `GemmFoldedEngine` |

---

## 2. Observations cles

1. **La marge PnR n'explique pas les erreurs** :
   `mnist_async54_centered_probe_hw` a les meilleures marges temporelles de toute la serie (`host = 80.81 MHz` vs `54`, `io_pclk = 97.70 MHz` vs `75.94`, `io_fclk = 512.82 MHz` vs `303.77`), et pourtant ne passe que **`1/10`** au bit pres.
2. **`enableDiagProbes = true` n'est pas un vrai correctif** :
   Meme avec les probes actives, `centered_probe_hw` derive de `±0.25` sur 9 runs sur 10. L'effet observe (`4/4` builds `false` en echec, `3/3` builds `true` avec bon chiffre predit) indique une sensibilite au placement/routage ou a une optimisation Yosys, pas une resolution de la cause racine.
3. **Les echecs `enableDiagProbes = false` sont souvent 100 % deterministes et identiques en forme** :
   `v12`, `async67` et `async54_centered` ecrasent tous les logits autour de `-1.5 .. +0.25` avec `digit 6 = +0.25`, alors que la relecture DDR3 single-beat (`'W'`/`'D'`) donne **`0` erreur** avant et apres inference.
4. **Resultat decisif de `mnist_async54_hash128_hw` (13/13 runs identiques en entree)** :
   Avec le hash complet **128 bits** (`0x08` = `63:0` et `0x18` = `127:64`), **les deux hashs** (`lo=4f90fa9c9fd8dd7f`, `hi=fe94365a9d2bb3b2`), les compteurs (`0x00=2b00c4012b000a0a`, 43 AR / 452 R / 43 RLAST / 10 sorties) et les adresses (`0x20=3000000110201802`) sont **100 % identiques sur 13/13 runs consecutifs**.
   Et pourtant, les logits de sortie **varient d'un run a l'autre** (`-5.5` vs `-5.25` vs `-5.0`, `-2.75` vs `-3.0` vs `-3.25`, `-3.5` vs `-4.0` vs `-4.5`), et `0x10` confirme que `pAccOutByte0/1 == pBridgeByte0/1`.
   **Conclusion : la DDR3, le PHY, la calibration (`wstep` / `rclkpos` / `rclksel`), les rafales AXI et `StreamFifoCC` sont 100 % hors de cause.** Le probleme se situe **entre `acc.io.axiMaster.r` et `acc.io.outStream`**, donc dans `GemmFoldedEngine` (ou la modelisation timing/synthese Gowin de ses primitives).

---

## 3. Analyse des causes restantes (`GemmFoldedEngine`)

### Piste 1 : Marge timing reelle vs estimation `nextpnr` (Gowin `GW2A-18C`)
- `nextpnr` estime `hostPll.io_clkout` entre `61` et `81 MHz`, mais ce score est **inversement correle** au succes (`63.38 MHz` -> `10/10 exact` ; `80.81 MHz` -> `1/10 exact` ; `66.39 MHz` -> `0/10 exact`).
- Les primitives internes de `GemmFoldedEngine` (**16 `BSRAM`** `sramA`/`sramB`, **22 `MULT18X18` + 3 `MULT9X9`**, **4 `Mem.readAsync`** `biasMem`/`mulMem` en `RAM16SDP4`) peuvent avoir des delais reels ou des contraintes mal modelises par `nextpnr`/Apicula.

### Piste 2 : Bug de synthese / reset / `readAsync` / hold-time
- A garder en tete si baisser la frequence `hostPll` (ex. `40.50 MHz` = `1.5 × 27 MHz`) ne stabilise pas **tous** les seeds.

---

## 4. Suite recommandee

1. **Test rapide `hostPll = 40.50 MHz` (`1.5 × 27 MHz`)** :
   - Parametrer `Gowin_HostPll` a `40.50 MHz` (`idivSel=1, fbdivSel=2, odivSel=16`, `PFD=13.5 MHz`, `VCO=648 MHz`) et tester avec `enableDiagProbes = false` sur plusieurs runs.
   - Si ca devient **100 % stable** (y compris sans probes et sur plusieurs seeds) : le modele timing `nextpnr` pour `GemmFoldedEngine` est simplement optimiste autour de `54 MHz`.
   - Si ca **echoue encore** a `40.50 MHz` : ce n'est pas un probleme de setup Fmax -> inspecter en priorite `sramA`/`sramB` (`BSRAM`), `biasMem`/`mulMem` (`readAsync`), les `MULT18X18` et les resets internes de `GemmFoldedEngine`, avec des probes internes.
2. **Ne plus toucher a la calibration DDR3** (validee bit-exacte sur les 128 bits, 13/13 runs).
3. **Remarque sur le code actuel** : le nouveau balayage `wstep` centre dans `Ddr3ControllerCore.scala` est sain et conserve (valide 13/13 runs identiques sur les 128 bits).
4. **Durcissement futur (hors debug actuel)** : une fois `GemmFoldedEngine` 100 % stable, ajouter aussi le **centrage lecture (`rclkpos` / `rclksel`)** sur le plus large plateau de `8` consecutifs (au lieu de verrouiller au premier `8`) pour renforcer encore la marge DDR3 a chaud.
