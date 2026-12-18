// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.oracle

import spinalML.oracle.OracleHarness._

/** Single entry point running Verilator sims across registered op families and exporting JSON oracle traces. */
object OracleRunner {
  def main(args: Array[String]): Unit = {
    try {
      val cfg = parseArgs(args)
      val allSpecs: Seq[OracleSpec] = ElementwiseOracle.specs ++ NonLinearOracle.specs ++ QuantCastOracle.specs ++ ReductionOracle.specs ++ TensorOpsOracle.specs ++ PoolingOracle.specs ++ LayersOracle.specs ++ AttentionOracle.specs
      val selected = allSpecs.filter(s => matchesFilter(s, cfg.filter))

      println(s"[OracleRunner] out=${cfg.outDir}, seed=${cfg.seed}, matched=${selected.length}/${allSpecs.length}")
      for (spec <- selected) {
        println(s"[OracleRunner] Running ${spec.caseId} (op=${spec.op})...")
        spec.run(cfg)
        cleanupCaseWorkspace(cfg.outDir, spec.caseId)
      }
      println("[OracleRunner] Done.")
      System.out.flush()
      System.exit(0)
    } catch {
      case t: Throwable =>
        t.printStackTrace(System.err)
        System.err.flush()
        System.exit(1)
    }
  }
}
