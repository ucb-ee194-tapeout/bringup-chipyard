package chipyard.fpga.sophialake

import chisel3._
import chisel3.util._
import freechips.rocketchip.diplomacy._
import org.chipsalliance.cde.config.{Parameters}
import freechips.rocketchip.tilelink._
import freechips.rocketchip.prci._
import freechips.rocketchip.subsystem.{SystemBusKey}

import sifive.fpgashells.shell.xilinx._
import sifive.fpgashells.shell._
import sifive.fpgashells.clocks._
import sifive.fpgashells.ip.xilinx.{IBUF, PowerOnResetFPGAOnly}

import sifive.blocks.devices.uart._

import chipyard._
import chipyard.harness._

/** Opt-in (default false = unchanged RTL): synchronize MIG init_calib_complete into the harness bus clock
  * before it releases ddrBlockDuringReset (campaign CDC-AUDIT.md, finding M1). */
case object SophiaLakeDDRCalibSyncKey extends org.chipsalliance.cde.config.Field[Boolean](false)
class WithDDRCalibSync extends org.chipsalliance.cde.config.Config((site, here, up) => {
  case SophiaLakeDDRCalibSyncKey => true
})

class SophiaLakeHarness(override implicit val p: Parameters) extends SophiaLakeShell {
  def dp = designParameters

  val clockOverlay = dp(ClockInputOverlayKey).map(_.place(ClockInputDesignInput())).head
  val harnessSysPLL = dp(PLLFactoryKey)
  val harnessSysPLLNode = harnessSysPLL()
  // Double, not Int: bus clocks like 142.857 MHz must match the chiptop clock map exactly.
  val dutFreqMHz = dp(SystemBusKey).dtsFrequency.get.toDouble / 1e6
  /** The board oscillator (the shell's sys_clock overlay) feeding the harness PLL. */
  val boardClockFreqMHz = 50.0
  val dutClock = ClockSinkNode(freqMHz = dutFreqMHz)
  println(s"Sophia Lake FPGA Base Clock Freq: ${dutFreqMHz} MHz")
  val dutWrangler = LazyModule(new ResetWrangler())
  val dutGroup = ClockGroup()
  dutClock := dutWrangler.node := dutGroup := harnessSysPLLNode

  harnessSysPLLNode := clockOverlay.overlayOutput.node

  val ddrOverlay = dp(DDROverlayKey).head.place(DDRDesignInput(dp(ExtTLMem).get.master.base, dutWrangler.node, harnessSysPLLNode)).asInstanceOf[DDRSophiaLakePlacedOverlay]
  val ddrClient = TLClientNode(Seq(TLMasterPortParameters.v1(Seq(TLMasterParameters.v1(
    name = "chip_ddr",
    sourceId = IdRange(0, 1 << dp(ExtTLMem).get.master.idBits)
  )))))
  val ddrBlockDuringReset = LazyModule(new TLBlockDuringReset(4))
  ddrOverlay.overlayOutput.ddr := ddrBlockDuringReset.node := ddrClient


  val ledOverlays = dp(LEDOverlayKey).map(_.place(LEDDesignInput()))
  val all_leds = ledOverlays.map(_.overlayOutput.led)
  val status_leds = all_leds.take(2)
  println(s"SJADK: Status leds: ${status_leds}, all leds: ${all_leds}")

  override lazy val module = new HarnessLikeImpl

  class HarnessLikeImpl extends Impl with HasHarnessInstantiators {
    all_leds.foreach(_ := DontCare)
    clockOverlay.overlayOutput.node.out(0)._1.reset := ~resetPin

    val clk_100mhz = clockOverlay.overlayOutput.node.out.head._1.clock
    /** The raw board oscillator (boardClockFreqMHz), e.g. for an MMCM that must not depend on the bus clock. */
    def boardClock: Clock = clk_100mhz

    // Blink the status LEDs for sanity
    withClockAndReset(clk_100mhz, dutClock.in.head._1.reset) {
      val period = (BigInt(100) << 20) / status_leds.size
      val counter = RegInit(0.U(log2Ceil(period).W))
      val pulse = RegInit(0.U(1.W))
      counter := Mux(counter === (period-1).U, 0.U, counter + 1.U)
      when (counter === 0.U) {
        pulse := ~pulse
      }

      status_leds(0) := pulse
    }

    status_leds(1) := resetPin

    harnessSysPLL.plls.foreach(_._1.getReset.get := pllReset)

    def referenceClockFreqMHz = dutFreqMHz
    def referenceClock = dutClock.in.head._1.clock
    def referenceReset = dutClock.in.head._1.reset
    def success = { require(false, "Unused"); false.B }

    childClock := harnessBinderClock
    childReset := harnessBinderReset


    ddrOverlay.mig.module.clock := harnessBinderClock
    ddrOverlay.mig.module.reset := harnessBinderReset
    ddrBlockDuringReset.module.clock := harnessBinderClock
    // MIG init_calib_complete is in the MIG UI clock domain; ddrBlockDuringReset runs on the harness bus
    // clock. SophiaLakeDDRCalibSyncKey (opt-in, default off = previous RTL) adds a 3-flop synchronizer
    // (CDC-AUDIT.md finding M1). Its chain is named output_chain/sync_*, so cdc-harden.xdc marks it ASYNC_REG.
    val ddrCalibDone =
      if (dp(SophiaLakeDDRCalibSyncKey))
        withClockAndReset(harnessBinderClock, harnessBinderReset) {
          freechips.rocketchip.util.SynchronizerShiftReg(ddrOverlay.mig.module.io.port.init_calib_complete, 3, Some("ddr_calib_sync"))
        }
      else ddrOverlay.mig.module.io.port.init_calib_complete
    ddrBlockDuringReset.module.reset := harnessBinderReset.asBool || !ddrCalibDone

    instantiateChipTops()
  }
}
