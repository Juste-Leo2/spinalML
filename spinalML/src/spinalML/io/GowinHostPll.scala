// Copyright (c) 2026 Léonard Adamo (Juste-Leo2) - SPDX-License-Identifier: MIT

package spinalML.io

import spinal.core._

/**
 * Generic Gowin `rPLL` BlackBox for host/SoC clocking (independent from `memory/ddr3/`).
 *
 * Uses `rpll_host` instance naming so DDR3 board constraints anchoring `*pll/rpll_inst`
 * onto `PLL_L[0]` remain untouched and exclusive to the DDR3 controller PLL.
 */
class GowinSysRpll(
  idivSel: Int,
  fbdivSel: Int,
  odivSel: Int,
  fclkin: String = "27",
  psdaSel: String = "0000",
  device: String = "GW2A-18C"
) extends BlackBox {
  setBlackBoxName("rPLL")
  addGeneric("FCLKIN", fclkin)
  addGeneric("DYN_IDIV_SEL", "false")
  addGeneric("IDIV_SEL", idivSel)
  addGeneric("DYN_FBDIV_SEL", "false")
  addGeneric("FBDIV_SEL", fbdivSel)
  addGeneric("DYN_ODIV_SEL", "false")
  addGeneric("ODIV_SEL", odivSel)
  addGeneric("PSDA_SEL", psdaSel)
  addGeneric("DYN_DA_EN", "false")
  addGeneric("DUTYDA_SEL", "1000")
  addGeneric("CLKOUT_FT_DIR", B"1'b1")
  addGeneric("CLKOUTP_FT_DIR", B"1'b1")
  addGeneric("CLKOUT_DLY_STEP", 0)
  addGeneric("CLKOUTP_DLY_STEP", 0)
  addGeneric("CLKFB_SEL", "internal")
  addGeneric("CLKOUT_BYPASS", "false")
  addGeneric("CLKOUTP_BYPASS", "false")
  addGeneric("CLKOUTD_BYPASS", "false")
  addGeneric("DYN_SDIV_SEL", 2)
  addGeneric("CLKOUTD_SRC", "CLKOUT")
  addGeneric("CLKOUTD3_SRC", "CLKOUT")
  addGeneric("DEVICE", device)

  val io = new Bundle {
    val CLKIN    = in Bool()
    val CLKFB    = in Bool()
    val RESET    = in Bool()
    val RESET_P  = in Bool()
    val FBDSEL   = in Bits(6 bits)
    val IDSEL    = in Bits(6 bits)
    val ODSEL    = in Bits(6 bits)
    val PSDA     = in Bits(4 bits)
    val DUTYDA   = in Bits(4 bits)
    val FDLY     = in Bits(4 bits)
    val CLKOUT   = out Bool()
    val LOCK     = out Bool()
    val CLKOUTP  = out Bool()
    val CLKOUTD  = out Bool()
    val CLKOUTD3 = out Bool()
  }
  noIoPrefix()
}

/** Validated Gowin rPLL divider configuration for a target host clock. */
case class GowinPllParams(
  idivSel: Int,
  fbdivSel: Int,
  odivSel: Int,
  fclkinStr: String,
  actualOutHz: Long
)

object GowinHostPll {
  private val validOdivs = Seq(2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128)

  /**
   * Computes valid Gowin GW2A `rPLL` dividers (`IDIV_SEL`, `FBDIV_SEL`, `ODIV_SEL`)
   * synthesizing `targetOutHz` from `inHz` within Gowin PFD/VCO/CLKOUT operating bounds.
   */
  def solve(inHz: BigInt, targetOutHz: BigInt, device: String = "GW2A-18C"): GowinPllParams = {
    require(inHz > 0 && targetOutHz > 0, s"PLL frequencies must be positive (in=$inHz, out=$targetOutHz)")
    val inD  = inHz.toDouble
    val tgtD = targetOutHz.toDouble
    val fclkinStr = if (inHz % 1000000 == 0) (inHz / 1000000).toString else f"${inD / 1e6}%.3f"

    var best: Option[(Double, Int, Double, GowinPllParams)] = None
    for (idiv <- 0 to 63) {
      val pfdHz = inD / (idiv + 1)
      if (pfdHz >= 3e6 && pfdHz <= 400e6) {
        for (fbdiv <- 0 to 63) {
          val outHz = pfdHz * (fbdiv + 1)
          if (outHz >= 3.125e6 && outHz <= 600e6) {
            val relErr = math.abs(outHz - tgtD) / tgtD
            if (relErr <= 0.005) {
              for (odiv <- validOdivs) {
                val vcoHz = outHz * odiv
                if (vcoHz >= 400e6 && vcoHz <= 1200e6) {
                  val vcoMidDist = math.abs(vcoHz - 800e6)
                  val cand = GowinPllParams(idiv, fbdiv, odiv, fclkinStr, math.round(outHz))
                  val better = best match {
                    case None => true
                    case Some((bErr, bIdiv, bDist, _)) =>
                      (relErr < bErr - 1e-9) ||
                      (math.abs(relErr - bErr) <= 1e-9 && (idiv < bIdiv || (idiv == bIdiv && vcoMidDist < bDist)))
                  }
                  if (better) best = Some((relErr, idiv, vcoMidDist, cand))
                }
              }
            }
          }
        }
      }
    }

    best.map(_._4).getOrElse(
      throw new IllegalArgumentException(
        s"Cannot synthesize ${tgtD / 1e6} MHz from ${inD / 1e6} MHz on Gowin rPLL ($device) within PFD/VCO bounds"
      )
    )
  }
}

/**
 * Independent Gowin rPLL wrapper for the SoC / Accelerator clock domain.
 * Defaults to 40.50 MHz from a 27.00 MHz board crystal (IDIV=1, FBDIV=2, ODIV=16, VCO=648 MHz).
 */
class GowinHostPll(
  val inHz: BigInt = BigInt(27000000),
  val outHz: BigInt = BigInt(40500000),
  val device: String = "GW2A-18C"
) extends Component {
  val params = GowinHostPll.solve(inHz, outHz, device)

  val io = new Bundle {
    val clkin  = in Bool()
    val clkout = out Bool()
    val lock   = out Bool()
  }

  val rpll_host = new GowinSysRpll(
    idivSel  = params.idivSel,
    fbdivSel = params.fbdivSel,
    odivSel  = params.odivSel,
    fclkin   = params.fclkinStr,
    psdaSel  = "0000",
    device   = device
  )
  rpll_host.io.CLKIN   := io.clkin
  rpll_host.io.CLKFB   := False
  rpll_host.io.RESET   := False
  rpll_host.io.RESET_P := False
  rpll_host.io.FBDSEL  := B(0, 6 bits)
  rpll_host.io.IDSEL   := B(0, 6 bits)
  rpll_host.io.ODSEL   := B(0, 6 bits)
  rpll_host.io.PSDA    := B(0, 4 bits)
  rpll_host.io.DUTYDA  := B(0, 4 bits)
  rpll_host.io.FDLY    := B(0, 4 bits)

  io.clkout := rpll_host.io.CLKOUT
  io.lock   := rpll_host.io.LOCK
}

/**
 * Async-assert, 2-stage sync-deassert reset synchronizer bridging an external
 * POR / PLL-lock signal into the PLL-generated `socClock` domain.
 */
case class PllResetSync(socClock: Bool, rawReset: Bool) extends Area {
  val syncCd = ClockDomain(
    clock  = socClock,
    reset  = rawReset,
    config = ClockDomainConfig(resetKind = ASYNC, resetActiveLevel = HIGH)
  )
  val syncArea = new ClockingArea(syncCd) {
    val rstSync1 = RegInit(True)
    val rstSync2 = RegInit(True)
    rstSync1 := False
    rstSync2 := rstSync1
  }
  val syncReset: Bool = syncArea.rstSync2
}
