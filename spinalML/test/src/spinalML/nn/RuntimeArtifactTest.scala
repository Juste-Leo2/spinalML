// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.nn

import org.scalatest.funsuite.AnyFunSuite

class RuntimeArtifactTest extends AnyFunSuite {

  test("resolveWeightBaseAddr keeps 0x20000 when input fits below it") {
    assert(RuntimeArtifact.resolveWeightBaseAddr(0x10000L, 784L) == 0x20000L)   // MNIST
    assert(RuntimeArtifact.resolveWeightBaseAddr(0x10000L, 4096L) == 0x20000L)  // RPS
    assert(RuntimeArtifact.resolveWeightBaseAddr(0x10000L, 65536L) == 0x20000L) // exact fit
  }

  test("resolveWeightBaseAddr aligns past large image buffers on 64 KiB boundary") {
    // SqueezeNet: 224*224*3 = 150,528 B (0x24C00) -> img end = 0x34C00 -> 0x40000
    assert(RuntimeArtifact.resolveWeightBaseAddr(0x10000L, 150528L) == 0x40000L)
  }

  test("resolveWeightBaseAddr leaves disjoint preferred address untouched") {
    assert(RuntimeArtifact.resolveWeightBaseAddr(0x10000L, 150528L, 0x100000L) == 0x100000L)
    assert(RuntimeArtifact.resolveWeightBaseAddr(0x80000L, 4096L, 0x20000L) == 0x20000L)
  }

  test("validateNoSpillOverlap accepts disjoint regions and rejects overlap") {
    RuntimeArtifact.validateNoSpillOverlap(0x40000L, 1461376L, 0x04000000L)
    RuntimeArtifact.validateNoSpillOverlap(0x40000L, 1461376L, 0L) // no spill region
    intercept[IllegalArgumentException] {
      RuntimeArtifact.validateNoSpillOverlap(0x40000L, 0x400000L, 0x100000L)
    }
  }
}
