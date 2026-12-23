package chipyard.fpga.sophialake

import scala.collection.mutable

import chisel3._
import chisel3.util._
import chisel3.experimental.{ExtModule, IntParam, DoubleParam, StringParam}

import org.chipsalliance.cde.config._
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.resources.{SimpleDevice}
import freechips.rocketchip.regmapper._
import freechips.rocketchip.subsystem._
import freechips.rocketchip.tilelink._
import freechips.rocketchip.util.{ElaborationArtefacts, ResetCatchAndSync, SynchronizerShiftReg}

import sifive.fpgashells.shell._
import sifive.fpgashells.ip.xilinx.{IDDR, ODDR, IDELAYE2, IDELAYCTRL}

import testchipip.serdes._
import testchipip.soc.{SubsystemInjector, SubsystemInjectorKey}

import chipyard.iobinders._
import chipyard.harness._

//==========================================================
// Radiance chip link on the Puffin card at 175 MHz
//
// A registered PHY for the 32-bit decoupled serial-TL link, which the FPGA
// clocks (the chip side is DecoupledExternalSync):
//   - One MMCM on the harness reference makes the link logic clock (CLKOUT2,
//     also the serial-TL PHY clock of the chiptop), the forwarded clock with a
//     dynamic fine phase shift (CLKOUT0, 1/56 of the VCO period per step) and
//     the IDELAYCTRL reference (CLKOUT1, near 200 MHz).
//   - Every FPGA-driven lane (out.bits, out.valid, in.ready) leaves from an
//     IOB flop. The chip's out.ready goes from the pad through one LUT to these
//     flops (full rate), so the loop forwarded clock -> chip -> out.ready ->
//     FPGA must fit in one link period. The host finds the forwarded-clock
//     phase where it does.
//   - Every chip-driven lane (in.bits, in.valid) goes through an IDELAYE2
//     (32 taps of 78 ps) and an IDDR; per lane, the host picks rising edge n,
//     falling edge n or falling edge n - 1.
//   - The receive side pairs each beat with the in.ready value the FPGA drove
//     rxLat cycles earlier.
//
// Settings registers on the periphery bus (base 0x2_0000_0000, 4 KiB), the
// same offsets as the wire probe of the bringup tools (fpga-flow/stl-dramtest):
//   0x000 id (ro, 0x57505242)  0x0C8 clkInv  0x0CC linkStat (ro)
//   0x0D0 psTarget (signed 16 bit, MMCM fine-shift steps; reset value from
//         PuffinLinkRegsParams.phaseSteps)  0x0D4 rxLat
//   0x0D8 soft reset (write 0x5EED)
//   0x0E4 linkInfo (ro): bits 15:0 link clock in 0.1 MHz, 31:16 VCO in MHz
//   0x500 + 4 * lane, lane 0..33 (in.bits, in.valid, out.ready): bits 4:0
//         IDELAY tap (not out.ready), bits 6:5 sample (0 rise n, 1 fall n,
//         2 fall n - 1)
// linkStat: 15:0 current phase step (signed), 16 MMCM locked, 17 phase step in
//   progress, 18 IDELAYCTRL ready, 19 receive overflow (sticky until a soft
//   reset), 31 this PHY is present.
// A soft reset resets the FPGA system (buses, serdesser, link datapath) and
// keeps the settings, the DDR controller and the link MMCM.
//==========================================================

object PuffinLink {
  val nData = 32
  /** Chip-driven lanes with a sample setting: in.bits, in.valid, out.ready. */
  val nRx = nData + 2
  /** Per-lane receive setting: bits 4:0 delay tap, bits 6:5 sample edge. */
  val rxCfgBits = 7

  /** The serial-TL port: SophiaLakeSerialTL.chipLink with 32-bit phits and
    * flits, and the PHY clock at the link frequency. */
  def serialTL(linkMHz: Int): SerialTLParams =
    SophiaLakeSerialTL.chipLink(phitWidth = nData, flitWidth = nData, freqMHz = linkMHz)

  /** MMCM settings: link clock `clockMHz` on CLKOUT0 and CLKOUT2, IDELAYCTRL
    * reference near 200 MHz on CLKOUT1. The VCO is the highest one in
    * 600..1200 MHz that divides to both (175 MHz from 50 MHz: VCO 1050 MHz,
    * reference 210 MHz, phase step 17.0 ps). */
  case class MmcmPlan(refMHz: Double, clockMHz: Double, vcoMaxMHz: Double = 1200,
                      idelayRefsMHz: Seq[Double] = Seq(200.0)) {
    // vcoMaxMHz: 1200 is the -1 limit; DS181 Table 37 gives 1440 for -2 and 1600 for -3.
    // idelayRefsMHz: IDELAYCTRL reference targets (+/-10 MHz); DS181 Table 25 allows 200 and 300
    // (and 400 on -2/-3). The defaults keep the original plan for existing configs.
    private val options = for {
      m8 <- 16 to 512
      mult = m8 / 8.0
      vco = refMHz * mult
      if vco >= 600 && vco <= vcoMaxMHz
      div = vco / clockMHz
      if math.abs(div - math.round(div)) < 1e-9 && div >= 2 && div <= 128
      target <- idelayRefsMHz
      refDiv = math.round(vco / target).toInt
      if refDiv >= 1 && math.abs(vco / refDiv - target) <= 10.0
    } yield (mult, vco, math.round(div).toInt, refDiv, target)
    require(options.nonEmpty, s"no MMCM setting for a $clockMHz MHz link from $refMHz MHz")
    val (mult, vcoMHz, linkDivide, refDivide, _) =
      options.minBy { case (_, vco, _, refDiv, target) =>
        (math.abs(vco / refDiv - target) / target, target != 200.0, -vco) }
    val refOutMHz: Double = vcoMHz / refDivide
    val stepPs: Double = 1e6 / vcoMHz / 56
  }

  /** XDC commands without an XDC helper, written to <long name>.extra.shell.xdc,
    * which the shell's Vivado script adds when it exists. Evaluated after
    * elaboration, like the shell's own constraints (pin names are known then). */
  private val xdc = mutable.ArrayBuffer[() => String]()
  def addXdc(command: => String): Unit = {
    if (xdc.isEmpty) ElaborationArtefacts.add("extra.shell.xdc", xdc.map(_()).mkString("", "\n", "\n"))
    xdc += (() => command)
  }

  /** Link logic clocks that the PHY binder makes, for the clock instantiator. */
  private val clocks = mutable.ArrayBuffer[(Double, Clock)]()
  def provideClock(freqMHz: Double, clock: Clock): Unit = clocks += ((freqMHz, clock))
  def clock(freqMHz: Double): Option[Clock] = clocks.find(c => math.abs(c._1 - freqMHz) < 1e-6).map(_._2)
}

//----------------------------------------------------------
// Xilinx primitives (ExtModules: this project builds without the Chisel plugin)
//----------------------------------------------------------

class BUFG extends ExtModule {
  val O = IO(Output(Clock())).suggestName("O")
  val I = IO(Input(Clock())).suggestName("I")
}

/** MMCME2_ADV with a fine phase shift on CLKOUT0; CLKOUT0 to CLKOUT2 used. */
class MMCME2_ADV(clkinPeriodNs: Double, mult: Double, out0Divide: Int, out1Divide: Int, out2Divide: Int)
    extends ExtModule(Map(
      "BANDWIDTH"           -> StringParam("OPTIMIZED"),
      "CLKIN1_PERIOD"       -> DoubleParam(clkinPeriodNs),
      "CLKFBOUT_MULT_F"     -> DoubleParam(mult),
      "DIVCLK_DIVIDE"       -> IntParam(1),
      "CLKOUT0_DIVIDE_F"    -> DoubleParam(out0Divide),
      "CLKOUT1_DIVIDE"      -> IntParam(out1Divide),
      "CLKOUT2_DIVIDE"      -> IntParam(out2Divide),
      "CLKOUT0_USE_FINE_PS" -> StringParam("TRUE"),
      "COMPENSATION"        -> StringParam("ZHOLD"),
      "STARTUP_WAIT"        -> StringParam("FALSE"))) {
  val CLKOUT0  = IO(Output(Clock())).suggestName("CLKOUT0")
  val CLKOUT1  = IO(Output(Clock())).suggestName("CLKOUT1")
  val CLKOUT2  = IO(Output(Clock())).suggestName("CLKOUT2")
  val CLKFBOUT = IO(Output(Clock())).suggestName("CLKFBOUT")
  val LOCKED   = IO(Output(Bool())).suggestName("LOCKED")
  val PSDONE   = IO(Output(Bool())).suggestName("PSDONE")
  val CLKIN1   = IO(Input(Clock())).suggestName("CLKIN1")
  val CLKIN2   = IO(Input(Bool())).suggestName("CLKIN2")
  val CLKINSEL = IO(Input(Bool())).suggestName("CLKINSEL")
  val CLKFBIN  = IO(Input(Clock())).suggestName("CLKFBIN")
  val RST      = IO(Input(Bool())).suggestName("RST")
  val PWRDWN   = IO(Input(Bool())).suggestName("PWRDWN")
  val PSCLK    = IO(Input(Clock())).suggestName("PSCLK")
  val PSEN     = IO(Input(Bool())).suggestName("PSEN")
  val PSINCDEC = IO(Input(Bool())).suggestName("PSINCDEC")
  val DCLK     = IO(Input(Bool())).suggestName("DCLK")
  val DEN      = IO(Input(Bool())).suggestName("DEN")
  val DWE      = IO(Input(Bool())).suggestName("DWE")
  val DADDR    = IO(Input(UInt(7.W))).suggestName("DADDR")
  val DI       = IO(Input(UInt(16.W))).suggestName("DI")
}

//----------------------------------------------------------
// Settings registers (chiptop) and their harness side
//----------------------------------------------------------

/** Settings and status between the registers and the PHY, as a Record with
  * explicit elements (no Chisel plugin). `directed` = true gives the register
  * block's port directions; false gives plain wires for the harness. */
class PuffinLinkSignals(val directed: Boolean) extends Record {
  import PuffinLink._
  private def in(w: Int): UInt  = if (directed) Input(UInt(w.W)) else UInt(w.W)
  private def out(w: Int): UInt = if (directed) Output(UInt(w.W)) else UInt(w.W)
  val hardReset = in(1)       // the harness reset: power-up and FPGA_RST only
  val softRst   = in(1)       // the harness holds the FPGA system in soft reset (unused here)
  val linkStat  = in(32)
  val linkInfo  = in(32)
  val clkInv    = out(1)      // 1 = forward the link clock inverted
  val psTarget  = out(16)
  val rxLat     = out(3)
  val rxCfg     = out(nRx * rxCfgBits)
  val softReq   = out(1)      // request a soft reset of the FPGA system
  val elements = scala.collection.immutable.SeqMap(
    "hardReset" -> hardReset, "softRst" -> softRst, "linkStat" -> linkStat, "linkInfo" -> linkInfo, "clkInv" -> clkInv,
    "psTarget" -> psTarget, "rxLat" -> rxLat, "rxCfg" -> rxCfg, "softReq" -> softReq)
  override def cloneType: this.type = new PuffinLinkSignals(directed).asInstanceOf[this.type]
}

/** `phaseSteps`: the forwarded-clock phase after power-on (psTarget reset value,
  * MMCM fine-shift steps), so that the link works without host calibration. */
case class PuffinLinkRegsParams(base: BigInt = BigInt("200000000", 16), phaseSteps: Int = 0) {
  require(phaseSteps >= -32768 && phaseSteps < 32768)
}
case object PuffinLinkRegsKey extends Field[Option[PuffinLinkRegsParams]](None)

class PuffinLinkRegs(params: PuffinLinkRegsParams, beatBytes: Int)(implicit p: Parameters) extends LazyModule {
  import PuffinLink._
  val device = new SimpleDevice("serial-tl-link", Seq("ucb-bar,serial-tl-link"))
  val regNode = TLRegisterNode(address = Seq(AddressSet(params.base, 0xfff)), device = device, beatBytes = beatBytes)
  /** The subsystem-level IO, set by the injector; read by the IOBinder. */
  var outerIO: Option[ModuleValue[PuffinLinkSignals]] = None

  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    val io = IO(new PuffinLinkSignals(directed = true)).suggestName("io")
    // Settings survive a soft reset: reset by the harness reset only.
    val hardRst  = ResetCatchAndSync(clock, io.hardReset.asBool)
    val clkInv   = withReset(hardRst) { RegInit(false.B) }
    val psTarget = withReset(hardRst) { RegInit((params.phaseSteps & 0xffff).U(16.W)) }
    val rxLat    = withReset(hardRst) { RegInit(2.U(3.W)) }
    val rxCfg    = withReset(hardRst) { Seq.fill(nRx)(RegInit(0.U(rxCfgBits.W))) }
    val softReq  = RegInit(false.B)
    io.clkInv   := clkInv
    io.psTarget := psTarget
    io.rxLat    := rxLat
    io.rxCfg    := Cat(rxCfg.reverse)
    io.softReq  := softReq
    def rw(r: UInt) = RegField(r.getWidth, r)
    def ro(x: UInt) = RegField.r(x.getWidth, x)
    regNode.regmap((Seq(
      0x000 -> Seq(ro(0x57505242L.U(32.W))),
      0x0C8 -> Seq(rw(clkInv)),
      0x0CC -> Seq(ro(io.linkStat)),
      0x0D0 -> Seq(rw(psTarget)),
      0x0D4 -> Seq(rw(rxLat)),
      // Write 0x5EED: the harness resets the FPGA system about 1.3 ms later.
      0x0D8 -> Seq(RegField.w(32, RegWriteFn((v: Bool, d: UInt) => {
        when (v && d === 0x5EED.U) { softReq := true.B }
        true.B }))),
      0x0E4 -> Seq(ro(io.linkInfo))) ++
      (0 until nRx).map(i => (0x500 + 4 * i) -> Seq(rw(rxCfg(i))))): _*)
  }
}

object PuffinLinkRegs {
  def find(lm: LazyModule): Seq[PuffinLinkRegs] = lm.getChildren.flatMap {
    case r: PuffinLinkRegs => Seq(r)
    case c => find(c)
  }
}

case object PuffinLinkRegsInjector extends SubsystemInjector((p, baseSubsystem) => {
  p(PuffinLinkRegsKey).foreach { params =>
    implicit val q: Parameters = p
    val pbus = baseSubsystem.locateTLBusWrapper(PBUS)
    val regs = pbus { LazyModule(new PuffinLinkRegs(params, pbus.beatBytes)) }
    pbus.coupleTo("serial-tl-link-regs") { regs.regNode := TLFragmenter(pbus.beatBytes, pbus.blockBytes) := _ }
    val innerIO = pbus { InModuleBody {
      val io = IO(new PuffinLinkSignals(directed = true)).suggestName("serial_tl_link")
      regs.module.io <> io
      io
    } }
    regs.outerIO = Some(InModuleBody {
      val io = IO(new PuffinLinkSignals(directed = true)).suggestName("serial_tl_link")
      innerIO.getWrappedValue <> io
      io
    })
  }
})

class WithPuffinLinkRegs(params: PuffinLinkRegsParams = PuffinLinkRegsParams()) extends Config((site, here, up) => {
  case PuffinLinkRegsKey => Some(params)
  case SubsystemInjectorKey => up(SubsystemInjectorKey) + PuffinLinkRegsInjector
})

case class PuffinLinkRegsPort(val getIO: () => PuffinLinkSignals) extends Port[PuffinLinkSignals]

class WithPuffinLinkRegsPunchthrough extends ComposeIOBinder({
  (system: BaseSubsystem) => {
    val ports = PuffinLinkRegs.find(system).flatMap(_.outerIO).map { inner =>
      val port = IO(chiselTypeOf(inner.getWrappedValue)).suggestName("serial_tl_link")
      port <> inner.getWrappedValue
      PuffinLinkRegsPort(() => port)
    }
    (ports, Nil)
  }
})

/** Wires between the register port binder, the PHY binder and the reset
  * binder, which the harness may run in any order. */
object PuffinLinkTap {
  private val taps = mutable.HashMap[(HasHarnessInstantiators, Int), PuffinLinkSignals]()
  def apply(th: HasHarnessInstantiators, chipId: Int): PuffinLinkSignals =
    taps.getOrElseUpdate((th, chipId), {
      val w = Wire(new PuffinLinkSignals(directed = false)).suggestName(s"serial_tl_link_tap_$chipId")
      w.hardReset := th.referenceReset.asBool
      w.softRst := false.B
      w.linkStat := 0.U
      w.linkInfo := 0.U
      w.clkInv := 0.U
      w.psTarget := 0.U
      w.rxLat := 0.U
      w.rxCfg := 0.U
      w.softReq := false.B
      w
    })
}

class WithPuffinLinkRegsHarness extends HarnessBinder({
  case (th: HasHarnessInstantiators, port: PuffinLinkRegsPort, chipId: Int) => {
    val tap = PuffinLinkTap(th, chipId)
    port.io.hardReset := tap.hardReset
    port.io.softRst   := tap.softRst
    port.io.linkStat  := tap.linkStat
    port.io.linkInfo  := tap.linkInfo
    tap.clkInv   := port.io.clkInv
    tap.psTarget := port.io.psTarget
    tap.rxLat    := port.io.rxLat
    tap.rxCfg    := port.io.rxCfg
    tap.softReq  := port.io.softReq
  }
})

/** The harness reset of the FPGA system, plus the soft reset the host requests
  * (0x0D8). The harness waits 2^delayLog2 cycles, so that the UART-TSI write
  * that requested it completes, then holds the FPGA system in reset for
  * 2^holdLog2 cycles. */
class WithPuffinLinkSoftReset(delayLog2: Int = 16, holdLog2: Int = 12) extends HarnessBinder({
  case (th: HasHarnessInstantiators, port: ResetPort, chipId: Int) => {
    val tap = PuffinLinkTap(th, chipId)
    val soft = withClockAndReset(th.referenceClock, th.referenceReset) {
      val req = SynchronizerShiftReg(tap.softReq.asBool, 3)
      val reqPrev = RegNext(req, false.B)
      val sIdle :: sWait :: sHold :: Nil = Enum(3)
      val state = RegInit(sIdle)
      val count = RegInit(0.U((delayLog2 max holdLog2).W))
      switch (state) {
        is (sIdle) { when (req && !reqPrev) { state := sWait; count := 0.U } }
        is (sWait) {
          count := count + 1.U
          when (count(delayLog2 - 1, 0).andR) { state := sHold; count := 0.U }
        }
        is (sHold) {
          count := count + 1.U
          when (count(holdLog2 - 1, 0).andR) { state := sIdle }
        }
      }
      state === sHold
    }
    tap.softRst := soft
    port.io := (th.referenceReset.asBool || soft).asAsyncReset
  }
})

//----------------------------------------------------------
// Clocks
//----------------------------------------------------------

/** Chiptop clocks at the reference frequency come from the reference; any
  * other frequency must be a link clock that the PHY binder provided. */
class PuffinLinkClockInstantiator extends HarnessClockInstantiator {
  def instantiateHarnessClocks(refClock: Clock, refClockFreqMHz: Double): Unit = {
    for ((name, (freqHz, clock)) <- clockMap) {
      val freqMHz = freqHz / 1e6
      PuffinLink.clock(freqMHz) match {
        case Some(c) if freqMHz != refClockFreqMHz => clock := c
        case _ =>
          require(freqMHz == refClockFreqMHz,
            s"clock $name needs $freqMHz MHz; only the link clock may differ from the $refClockFreqMHz MHz reference")
          clock := refClock
      }
    }
  }
}

class WithPuffinLinkClockInstantiator extends Config((site, here, up) => {
  case HarnessClockInstantiatorKey => () => new PuffinLinkClockInstantiator
})

//----------------------------------------------------------
// PHY
//----------------------------------------------------------

/** The registered link PHY. `chipPins`: the FPGA pins of the link (default
  * Radiance; an Atlas die uses SophiaLakePins.fa26ChipLink). `readyBudgetNs`: the
  * time allowed from the chip's out.ready at the pin to the IOB flops; the rest
  * of the link period is the input delay constraint. */
class WithPuffinLinkPhy(
  clockMHz: Double = 175,
  chipPins: DecoupledSerialTLPins = SophiaLakePins.radianceChipLink,
  readyBudgetNs: Double = 2.5,
  rxDepth: Int = 16,
  ioStandard: String = "LVCMOS18",
  vcoMaxMHz: Double = 1200,
  idelayRefsMHz: Seq[Double] = Seq(200.0)
) extends HarnessBinder({
  case (th: HasHarnessInstantiators, port: SerialTLPort, chipId: Int) => {
    import PuffinLink._
    val ath  = SophiaLakePins.harness(th)
    val tap  = PuffinLinkTap(th, chipId)
    val plan = MmcmPlan(th.referenceClockFreqMHz, clockMHz, vcoMaxMHz, idelayRefsMHz)
    require(clockMHz != th.referenceClockFreqMHz, "the link clock must differ from the reference")
    require(rxDepth >= 12)
    port.io match {
      case io: DecoupledInternalSyncPhitIO =>
        require(io.phitWidth == nData)
        val hardRst = tap.hardReset.asBool

        val mmcm = Module(new MMCME2_ADV(1000.0 / th.referenceClockFreqMHz, plan.mult,
          plan.linkDivide, plan.refDivide, plan.linkDivide)).suggestName("stl_link_mmcm")
        mmcm.CLKIN1   := th.referenceClock
        mmcm.CLKIN2   := false.B
        mmcm.CLKINSEL := true.B
        mmcm.RST      := hardRst
        mmcm.PWRDWN   := false.B
        mmcm.DCLK     := false.B
        mmcm.DEN      := false.B
        mmcm.DWE      := false.B
        mmcm.DADDR    := 0.U
        mmcm.DI       := 0.U
        val fbBuf = Module(new BUFG)
        fbBuf.I := mmcm.CLKFBOUT
        mmcm.CLKFBIN := fbBuf.O
        val fwdBuf = Module(new BUFG).suggestName("stl_fwd_bufg")
        fwdBuf.I := mmcm.CLKOUT0
        val refBuf = Module(new BUFG).suggestName("stl_ref_bufg")
        refBuf.I := mmcm.CLKOUT1
        val logicBuf = Module(new BUFG).suggestName("stl_link_bufg")
        logicBuf.I := mmcm.CLKOUT2
        provideClock(clockMHz, logicBuf.O)

        // The chiptop drives clock_out from its serial-TL PHY clock: the same net.
        val linkClock = io.clock_out
        val clk = linkClock.asUInt.asBool
        val linkHardRst = ResetCatchAndSync(linkClock, hardRst)
        val linkRst = ResetCatchAndSync(linkClock, hardRst || tap.softRst.asBool)
        mmcm.PSCLK := linkClock
        def iddr(d: Bool, name: Option[String] = None): (Bool, Bool) = {
          val x = Module(new IDDR(DDR_CLK_EDGE = "SAME_EDGE_PIPELINED"))
          name.foreach(x.suggestName(_))
          x.io.C := clk; x.io.CE := true.B; x.io.D := d; x.io.R := false.B; x.io.S := false.B
          (x.io.Q1, x.io.Q2)
        }
        def pick(cfg: UInt, q1: Bool, q2: Bool): Bool = {
          val q2Prev = RegNext(q2)
          Mux(cfg(6, 5) === 1.U, q2, Mux(cfg(6, 5) === 2.U, q2Prev, q1))
        }
        def laneCfg(i: Int): UInt = tap.rxCfg(i * rxCfgBits + rxCfgBits - 1, i * rxCfgBits)

        // Phase-shift controller: step the MMCM until it reaches psTarget.
        val (psCurrent, psBusy) = withClockAndReset(linkClock, linkHardRst) {
          val t1 = RegNext(tap.psTarget)
          val t2 = RegNext(t1)
          val t3 = RegNext(t2)
          val target  = t3.asSInt
          val current = RegInit(0.S(16.W))
          val busy    = RegInit(false.B)
          val incdec  = RegInit(false.B)
          val up = target > current
          val go = !busy && mmcm.LOCKED && t2 === t3 && current =/= target
          when (go) { busy := true.B; incdec := up }
          when (busy && mmcm.PSDONE) {
            busy := false.B
            current := Mux(incdec, current + 1.S, current - 1.S)
          }
          // PSDONE comes many cycles after PSEN, so registering PSEN is safe.
          mmcm.PSEN     := RegNext(go, false.B)
          mmcm.PSINCDEC := RegNext(up, false.B)
          (current, busy)
        }

        val idelayCtrl = Module(new IDELAYCTRL).suggestName("stl_idelayctrl")
        idelayCtrl.io.REFCLK := refBuf.O.asUInt.asBool
        idelayCtrl.io.RST    := hardRst || !mmcm.LOCKED

        val fwdClock = fwdBuf.O
        val inv = withClock(fwdClock) { RegNext(RegNext(tap.clkInv.asBool)) }
        val clkOddr = Module(new ODDR(DDR_CLK_EDGE = "SAME_EDGE")).suggestName("stl_clk_oddr")
        clkOddr.io.C  := fwdClock
        clkOddr.io.CE := true.B
        clkOddr.io.D1 := !inv
        clkOddr.io.D2 := inv
        clkOddr.io.R  := false.B
        clkOddr.io.S  := false.B

        val outBits  = IO(Output(UInt(nData.W))).suggestName("serial_tl_out_bits_phit")
        val outValid = IO(Output(Bool())).suggestName("serial_tl_out_valid")
        val inReady  = IO(Output(Bool())).suggestName("serial_tl_in_ready")
        val clockOut = IO(Output(Bool())).suggestName("serial_tl_clock_out")
        val inBits   = IO(Input(UInt(nData.W))).suggestName("serial_tl_in_bits_phit")
        val inValid  = IO(Input(Bool())).suggestName("serial_tl_in_valid")
        val outReady = IO(Input(Bool())).suggestName("serial_tl_out_ready")
        clockOut := clkOddr.io.Q

        withClockAndReset(linkClock, linkRst) {
          // The chip's out.ready: from the pad for the transmit decision, and an
          // IDDR sample (the host's edge choice) for the status.
          val readyIn = iddr(outReady, Some("stl_ready_iddr"))

          val tx = Module(new PuffinLinkTx(nData)).suggestName("stl_tx")
          tx.enqValid := io.out.valid
          tx.enqBits  := io.out.bits.phit
          io.out.ready := tx.enqReady
          tx.outReady := outReady

          // Receive queue; in.ready drops when fewer than 10 entries are free. It is
          // a register made from the next count, so no compare sits before its IOB flop.
          val rxq = Module(new Queue(new Phit(nData), rxDepth))
          val countNext = rxq.io.count +& rxq.io.enq.fire.asUInt - rxq.io.deq.fire.asUInt
          val rdyN = RegNext(countNext <= (rxDepth - 10).U, true.B)
          val rdyL = RegNext(rdyN, false.B)

          // FPGA-driven lanes from IOB flops.
          val padQ = (tx.padNext.asBools :+ rdyN).map(d => RegNext(d, false.B))
          outBits  := VecInit(padQ.take(nData)).asUInt
          outValid := padQ(nData)
          inReady  := padQ(nData + 1)

          // Chip-driven lanes: IDELAY, IDDR, per-lane sample choice.
          val rx = (inBits.asBools :+ inValid).zipWithIndex.map { case (pin, i) =>
            val cfg = laneCfg(i)
            val dly = Module(new IDELAYE2(
              HIGH_PERFORMANCE_MODE = true, IDELAY_TYPE = "VAR_LOAD",
              REFCLK_FREQUENCY = plan.refOutMHz)).suggestName(s"stl_rx_idelay_$i")
            dly.io.C := clk
            dly.io.CE := false.B
            dly.io.CINVCTRL := false.B
            dly.io.DATAIN := false.B
            dly.io.IDATAIN := pin
            dly.io.INC := false.B
            dly.io.LD := true.B
            dly.io.LDPIPEEN := false.B
            dly.io.REGRST := false.B
            dly.io.CNTVALUEIN := cfg(4, 0)
            val (q1, q2) = iddr(dly.io.DATAOUT)
            RegNext(pick(cfg, q1, q2))
          }

          // Pair each beat with the in.ready value the chip saw.
          val beatValid = rx(nData)
          val readyHist = Wire(Vec(8, Bool()))
          readyHist(0) := rdyL
          (1 until 8).foreach(k => readyHist(k) := RegNext(readyHist(k - 1), false.B))
          val fire = beatValid && readyHist(tap.rxLat)
          rxq.io.enq.valid := fire
          rxq.io.enq.bits.phit := VecInit(rx.take(nData)).asUInt
          val overflow = RegInit(false.B)
          when (fire && !rxq.io.enq.ready) { overflow := true.B }
          io.in.valid := rxq.io.deq.valid
          io.in.bits  := rxq.io.deq.bits
          rxq.io.deq.ready := io.in.ready

          tap.linkStat := Cat(1.U(1.W), 0.U(11.W), overflow, idelayCtrl.io.RDY, psBusy, mmcm.LOCKED,
            psCurrent.asUInt)
          tap.linkInfo := Cat(math.round(plan.vcoMHz).U(16.W), math.round(clockMHz * 10).U(16.W))
        }

        //------------------------------------------------------
        // Constraints
        //------------------------------------------------------
        val placed =
          Seq((chipPins.clock, IOPin(clockOut)), (chipPins.outValid, IOPin(outValid)),
              (chipPins.outReady, IOPin(outReady)), (chipPins.inValid, IOPin(inValid)),
              (chipPins.inReady, IOPin(inReady))) ++
          chipPins.outPhit.zipWithIndex.map { case (pin, i) => (pin, IOPin(outBits, i)) } ++
          chipPins.inPhit.zipWithIndex.map { case (pin, i) => (pin, IOPin(inBits, i)) }
        SophiaLakePins.addPins(ath, placed, ioStandard, iob = false)
        ((0 until nData).map(IOPin(outBits, _)) ++ Seq(IOPin(outValid), IOPin(inReady))).foreach(ath.xdc.addIOB)
        val mmcmPin = (p: String) => s"[get_pins -hier -filter {NAME =~ *stl_link_mmcm/$p}]"
        val linkClk = s"[get_clocks -of_objects ${mmcmPin("CLKOUT2")}]"
        def readyPort = IOPin(outReady).sdcPin
        addXdc(f"set_input_delay -clock $linkClk -max ${1000.0 / clockMHz - readyBudgetNs}%.3f $readyPort")
        addXdc(s"set_false_path -hold -from $readyPort")
        // The IDDR sample of out.ready is placed by the host's sample choice, like the data lanes.
        addXdc(s"set_false_path -from $readyPort -to [get_cells -hier -filter {NAME =~ *stl_ready_iddr}]")
        addXdc(s"set_clock_groups -asynchronous -group [get_clocks -of_objects ${mmcmPin("CLKOUT0")}]")
        // Link logic and bus clocks meet only in async queues and quasi-static settings.
        addXdc(s"set_clock_groups -asynchronous -group $linkClk -group [get_clocks -of_objects ${mmcmPin("CLKIN1")}]")
        println(f"Puffin link PHY: $clockMHz MHz from ${th.referenceClockFreqMHz} MHz, VCO ${plan.vcoMHz}%.1f MHz, " +
          f"phase step ${plan.stepPs}%.2f ps (${plan.linkDivide * 56} per period), IDELAY reference ${plan.refOutMHz}%.2f MHz")
    }
  }
})

/** Transmit side at full rate. The queue is in flops with a registered head,
  * enqReady is a registered credit and the enqueue has a register stage. The
  * word on the pads (pres) is a register copy of the IOB flops, so each lane is
  * one LUT of the chip's out.ready and registers: the word advances to the
  * queue head when the chip took the word on the pads or the pads are idle.
  * padNext bits nData-1..0 are out.bits, bit nData is out.valid. */
class PuffinLinkTx(nData: Int) extends Module {
  val enqValid = IO(Input(Bool())).suggestName("enqValid")
  val enqBits  = IO(Input(UInt(nData.W))).suggestName("enqBits")
  val enqReady = IO(Output(Bool())).suggestName("enqReady")
  val outReady = IO(Input(Bool())).suggestName("outReady")
  val padNext  = IO(Output(UInt((nData + 1).W))).suggestName("padNext")

  val txq = Module(new PuffinLinkFlopQueue(nData, 4)).io
  // A word accepted in cycle n enters the queue in cycle n + 1; count <= 1 in
  // cycle n - 1 leaves room for it.
  val credit = RegNext(txq.count <= 1.U, false.B)
  txq.enq.valid := RegNext(enqValid && credit, false.B)
  txq.enq.bits  := RegNext(enqBits)
  enqReady := credit
  val presV = RegInit(false.B)
  val presD = RegInit(0.U(nData.W))
  val sel = outReady || !presV
  when (sel) { presV := txq.deq.valid; presD := txq.deq.bits }
  txq.deq.ready := sel
  padNext := Mux(sel, Cat(txq.deq.valid, txq.deq.bits), Cat(presV, presD))
}

/** A queue with its entries in flops. The head entry and the valid bit are
  * registers loaded each cycle from the next head (with this cycle's write),
  * so only their D inputs depend on deq.ready. Entries must be a power of 2. */
class PuffinLinkFlopQueue(width: Int, entries: Int) extends Module {
  require(isPow2(entries) && entries >= 2)
  val io = IO(new QueueIO(UInt(width.W), entries)).suggestName("io")
  val ram = Reg(Vec(entries, UInt(width.W)))
  val enqPtr = RegInit(0.U(log2Ceil(entries).W))
  val deqPtr = RegInit(0.U(log2Ceil(entries).W))
  val maybeFull = RegInit(false.B)
  val full = enqPtr === deqPtr && maybeFull
  when (io.enq.fire) { ram(enqPtr) := io.enq.bits; enqPtr := enqPtr + 1.U }
  when (io.deq.fire) { deqPtr := deqPtr + 1.U }
  when (io.enq.fire =/= io.deq.fire) { maybeFull := io.enq.fire }
  io.enq.ready := !full
  val ramNext = VecInit((0 until entries).map(i => Mux(io.enq.fire && enqPtr === i.U, io.enq.bits, ram(i))))
  val enqPtrNext = Mux(io.enq.fire, enqPtr + 1.U, enqPtr)
  val deqPtrNext = Mux(io.deq.fire, deqPtr + 1.U, deqPtr)
  val maybeFullNext = Mux(io.enq.fire =/= io.deq.fire, io.enq.fire, maybeFull)
  io.deq.valid := RegNext(enqPtrNext =/= deqPtrNext || maybeFullNext, false.B)
  io.deq.bits := RegNext(Mux(io.deq.fire, ramNext(deqPtr + 1.U), ramNext(deqPtr)))
  io.count := Mux(full, entries.U, (enqPtr - deqPtr).pad(io.count.getWidth))
}

//----------------------------------------------------------
// Config
//----------------------------------------------------------

/** Radiance on the Puffin card with a 175 MHz serial-TL link: the registered
  * PHY above, settings registers at 0x2_0000_0000, FPGA buses at 50 MHz and
  * UART-TSI at 921600 baud. The chip's core clock comes from outside this
  * design (the Puffin clock chip or an external generator). The link works
  * after power-on with the default phase below, rising-edge receive and no
  * input delay; a host can move them through the settings registers. */
class SophiaLakeRadianceLink175Config extends Config(
  new WithPuffinLinkSoftReset ++
  new WithPuffinLinkRegsHarness ++
  new WithPuffinLinkPhy(clockMHz = 175) ++
  new WithPuffinLinkRegsPunchthrough ++
  // Radiance die on Puffin, rising-edge receive, no input delay: phases -7 to 100
  // pass and -14 and 105 fail (17.01 ps steps), so 46 is the window center.
  new WithPuffinLinkRegs(PuffinLinkRegsParams(phaseSteps = 46)) ++
  new WithSerialTL(Seq(PuffinLink.serialTL(175))) ++
  new WithPuffinLinkClockInstantiator ++
  new SophiaLakeConfig(freqMHz = 50))

/** Penguin26 (the Atlas die) on the Puffin card with the same 175 MHz PHY as
  * SophiaLakeRadianceLink175Config. Only the pin map differs: the Atlas die uses
  * the FA26 link pins, not the Radiance map with its even bits swapped. Not yet
  * run on a board: the power-on phase is Radiance's window center until a sweep
  * on penguin26 gives its own. */
class SophiaLakePenguin26Link175Config extends Config(
  new WithPuffinLinkSoftReset ++
  new WithPuffinLinkRegsHarness ++
  new WithPuffinLinkPhy(clockMHz = 175, chipPins = SophiaLakePins.fa26ChipLink) ++
  new WithPuffinLinkRegsPunchthrough ++
  // TODO: replace with the center of penguin26's measured window.
  new WithPuffinLinkRegs(PuffinLinkRegsParams(phaseSteps = 46)) ++
  new WithSerialTL(Seq(PuffinLink.serialTL(175))) ++
  new WithPuffinLinkClockInstantiator ++
  new SophiaLakeConfig(freqMHz = 50))

/** SophiaLakePenguin26Link175Config with TSI over the FTDI in SPI mode instead of UART. */
class SophiaLakePenguin26Link175SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26Link175Config)

/** Penguin26 on the Puffin card with the 175 MHz PHY's design at another link clock, UART-TSI (as
  * link_sweep.py needs). `linkMHz` must be reachable by MmcmPlan from the 50 MHz reference with a
  * ~200 MHz IDELAYCTRL reference (200 MHz: VCO 1200). The power-on PHY settings are phaseSteps
  * here and rx_lat 2, which do not work on penguin26: apply the settings below after programming. */
class SophiaLakePenguin26LinkConfig(linkMHz: Int, phaseSteps: Int = 0, vcoMaxMHz: Double = 1200,
    idelayRefsMHz: Seq[Double] = Seq(200.0)) extends Config(
  new WithPuffinLinkSoftReset ++
  new WithPuffinLinkRegsHarness ++
  new WithPuffinLinkPhy(clockMHz = linkMHz, chipPins = SophiaLakePins.fa26ChipLink,
    vcoMaxMHz = vcoMaxMHz, idelayRefsMHz = idelayRefsMHz) ++
  new WithPuffinLinkRegsPunchthrough ++
  new WithPuffinLinkRegs(PuffinLinkRegsParams(phaseSteps = phaseSteps)) ++
  new WithSerialTL(Seq(PuffinLink.serialTL(linkMHz))) ++
  new WithPuffinLinkClockInstantiator ++
  new SophiaLakeConfig(freqMHz = 50))

/** Penguin26 serial-TL at 200 MHz. Verified on silicon (2026-12-22, SophiaLake C1 + Puffin): a
  * link_sweep.py phase sweep plus a 120 s bulk write/read soak of 16 MiB of FPGA DDR from the chip
  * (about 5 GB each way, 0 errors).
  *
  * The chip core must run at 200 MHz or 500 MHz. The PHY settings differ between the two, and the
  * bitstream does not power up with either, so apply them after programming the FPGA
  * (`link_sweep.py --apply <json>` with {"settings": {...}}, or the PHY registers at 0x2_0000_0000):
  *
  *   chip VCORE 0.85 V, core clock 200 MHz:
  *     {"phase": 153, "rx_edge": 0, "rx_tap": 16, "clk_inv": 0, "rx_lat": 4}   (rx rise n, tap 16)
  *
  *   chip VCORE 1.0 V, core clock 500 MHz:
  *     {"phase": 149, "rx_edge": 1, "rx_tap": 0, "clk_inv": 0, "rx_lat": 4}    (rx fall n, tap 0)
  *
  * rx_lat must be 4: 3 and 5 hang under bulk traffic at the 200 MHz core point (at 500 MHz, 3 also
  * passes; 5 hangs). link_sweep.py only does single SBA reads, which never make the FPGA refuse a
  * chip word, so it passes at any rx_lat and cannot find this. Check a new setting with bulk
  * traffic. (175 MHz needs rx_lat 3.) With the core at 500 MHz, run link_sweep.py with
  * --reset-tcl reset-halt: srst-haltreq leaves openocd's hart state unknown there.
  * 250 MHz has a 2-point phase window and 300 MHz does not meet FPGA timing. See
  * SophiaLakePenguin26Link225Config for the highest link clock verified so far. */
class SophiaLakePenguin26Link200Config extends SophiaLakePenguin26LinkConfig(200)

/** Penguin26 serial-TL at 225 MHz: the highest link clock verified so far (2026-12-23, SophiaLake
  * C1 + Puffin, chip VCORE 1.0 V / core clock 500 MHz). Passed a link_sweep.py phase sweep (34 of
  * 56 points, 2.7 of 4.44 ns) and a 120 s bulk write/read soak of 16 MiB of FPGA DDR from the chip
  * (about 5 GB each way, 0 errors).
  *
  * 225 MHz is not reachable with a ~200 MHz IDELAYCTRL reference, so it uses the 300 MHz one
  * (DS181 Table 25 allows 200/300 MHz, and 400 MHz on -2/-3): VCO 900 MHz, link /4, reference /3.
  * IDELAY taps are then 52.08 ps (1/(64 x 300 MHz)), so run link_sweep.py with --tap-ps 52.083.
  *
  * PHY settings to apply after programming, chip at 1.0 V / 500 MHz:
  *   {"phase": 97, "rx_edge": 0, "rx_tap": 20, "clk_inv": 0, "rx_lat": 4}   (rx rise n, tap 20)
  * rx_lat 5 also passes, 3 hangs under bulk traffic. 230 MHz has a 60% single-read phase window but
  * hangs under bulk traffic at every phase and rx_lat tried, so the limit lies between 225 and 230. */
class SophiaLakePenguin26Link225Config extends SophiaLakePenguin26LinkConfig(225,
  vcoMaxMHz = 1440, idelayRefsMHz = Seq(200.0, 300.0))

