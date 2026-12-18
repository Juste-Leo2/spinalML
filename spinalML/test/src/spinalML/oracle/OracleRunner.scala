// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinalML.oracle.OracleHarness._

/** Single entry point running Verilator sims across registered op families and exporting JSON oracle traces. */
object OracleRunner {
  def main(args: Array[String]): Unit = {
    val cfg = parseArgs(args)
    val allSpecs: Seq[OracleSpec] = ElementwiseOracle.specs ++ GemmConvOracle.specs
    val selected = allSpecs.filter(s => matchesFilter(s, cfg.filter))

    println(s"[OracleRunner] out=${cfg.outDir}, seed=${cfg.seed}, matched=${selected.length}/${allSpecs.length}")
    for (spec <- selected) {
      println(s"[OracleRunner] Running ${spec.caseId} (op=${spec.op})...")
      spec.run(cfg)
    }
    println("[OracleRunner] Done.")
    System.out.flush()
    System.exit(0)
  }
}
