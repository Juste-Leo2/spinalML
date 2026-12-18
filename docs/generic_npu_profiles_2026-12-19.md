# Piste architecture : profils NPU génériques programmables (phase 3 différée)

- **Date** : 2026-12-19
- **Branche / état de référence** : `feat/folded-instr-scaling` (`cce3d79`)
  - Phase 1 (`5a4728a`) : `instrRom` passé de `Vec` combinatoire à `Mem.readSync` via `FoldedInstrCodec`.
  - Phase 2 (`121f59d`) : boucles matérielles `(n, m, k)` par couche GEMM (`weights.bin` inchangé). Benchmark `BigFolded50M` (~53,6 Mo `I8`) : **26 instructions (7,3 Ko)**, `Model.v = 460,2 Ko`, élaboration Verilog `5,2 s`, synthèse Yosys `96,6 s`, `LUT4 = 11 992 / 20 736 (57,8 %)`.
  - Fix test (`cce3d79`) : initialisation des signaux `ctrl.*` dans `UniversalTestHarness.scala`.
- **Documents liés** :
  - `docs/folded_instr_rom_scaling_2026-12-18.md`
  - `docs/functional_dag_api_2026-12-18.md`

## 1. Décision : reporter la phase 3 (streaming d'instructions DDR3)

Les phases 1 et 2 règlent déjà le problème de scaling mémoire/élaboration/Yosys. La phase 3 (piste 2 : charger les instructions compactes `FoldedHwInstr` depuis la DDR3 via `FoldedAxiReader` au lieu d'une `instrRom` interne) devient surtout pertinente comme **brique d'un chantier plus large** : des **bitstreams NPU génériques pré-synthétisés**, programmables uniquement depuis Python/`weights.bin` sans resynthétiser le FPGA.

L'implémenter isolément maintenant obligerait probablement à recasser le format `weights.bin` au moment d'introduire l'API DAG et le compilateur Python/ONNX `spinalML`.

## 2. Deux modes complémentaires

1. **Mode spécialisé par modèle (existant)** :
   - Le modèle est décrit en Scala (`Seq[LayerSpec]` / futur DAG).
   - `pruneUnusedOps = true` élague les unités inutilisées et dimensionne `SRAM_A`, `addrCfg` et les largeurs de bits au plus juste.
   - Meilleur compromis LUT / Fmax sur un petit FPGA (GW2A-18).
2. **Mode profil NPU générique (à concevoir plus tard)** :
   - Le graphe du réseau (ordre des couches, connexions résiduelles `Add`, spill/reload `DMA_STORE_A`/`DMA_LOAD_A`, poids, biais, scales, shifts) est entièrement décrit dans le flux d'instructions et de poids en DDR3.
   - Un seul bitstream `.fs` est synthétisé par profil (ex. `tang20k_i8_full.fs`, `tang20k_fp8_full.fs`, `tang20k_bf16_full.fs`).
   - Le code Scala devient facultatif pour l'utilisateur final : la librairie Python `spinalML` (et son export ONNX) compile vers `weights.bin` + `config.json`.

### Refonte de l'API haut niveau associée (deux responsabilités séparées)

Pour éviter de mélanger définition du matériel et définition du réseau, cette piste implique une API haut niveau dédiée à la **déclaration du profil matériel** :
- **Quantifications / types de données supportés** (activation, poids `W4`/`W8`, float `FP8`/`BF16`, politique d'arrondi).
- **Opérations et unités embarquées** (ALU vectorielle, SFU, pooling, `Softmax`, `LayerNorm`, `CompactFlatten`, DMA spill).
- **Capacités et plafonds physiques** (budget `SRAM_A`, `macN`, `macK`, `vecLanes`, `tileMax`, largeurs d'adresses / boucles).

L'API de description de réseau (future API DAG / fonctionnelle en Scala et Python/ONNX) cible alors simplement un profil existant au lieu d'en piloter directement la synthèse.

## 3. Prérequis techniques pour un vrai bitstream réutilisable

La phase 3 seule ne suffit pas à rendre un bitstream 100 % générique ; il faudra aussi figer :

1. **Layout d'instruction fixe par profil** : `instrBits` et positions des champs `FoldedHwInstr` déterminés par le profil matériel (et non plus par les min/max du `FoldedPlan` d'un seul modèle, comme `gemmLoopWidths(plan)` ou `ddrOffW`).
2. **Header versionné dans `weights.bin`** (aligné AXI4) :
   - `magic` / version du format / identifiant (ou hash) du profil cible,
   - `instrOffset`, `instrCount`,
   - `weightsOffset`, `spillRequiredBytes`,
   - métadonnées d'I/O dynamiques : `inputWords`, `inputBaseWord`, `outputWords`, `outputBaseWord` (actuellement codés en dur dans `stateLoadInput` et `stateEmitOutput`).
3. **Vérification côté hôte (`config.json` / CLI / Python)** : refuser proprement de charger un `weights.bin` si son `profileId` ou ses besoins `SRAM_A`/opérateurs dépassent le bitstream déployé.
4. **Streaming d'instructions dans `GemmFoldedEngine`** : remplacer `instrRom` (`Mem.readSync`) par un fetch `FoldedAxiReader` (direct ou petit cache/buffer de quelques instructions) et retirer la logique ROM distribuée.

## 4. Note comparative (Ethos-U / Kendryte KPU)

- **Ethos-U** (Arm) et **KPU** (Kendryte) sont des **ASICs** : ils n'ont pas de LUTs à reconfigurer. Leur silicium est figé une fois pour toutes (blocs MAC, SRAM interne, DMA, unités d'activation/pooling), et un compilateur (ex. Vela pour Ethos-U) produit un flux de commandes + tenseurs de poids en mémoire externe.
- L'intérêt de cette approche sur **FPGA** (comme la Tang Primer 20K / GW2A-18) est de combiner les deux mondes : **reconfigurer au besoin le profil matériel** (type `I8`/`FP8`/`BF16`, ops exactes, budget `SRAM_A`) **et** éviter de relancer Yosys/nextpnr pour chaque nouveau réseau qui tient dans un profil déjà synthétisé.
