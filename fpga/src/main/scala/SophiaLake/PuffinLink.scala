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
//   0x0E8 throttle (diagnostic; per 16 link cycles, bits 3:0 = cycles the receive queue does not
//         drain, bits 7:4 = cycles the transmit side takes no word; 0 = off)
//   0x0F8 (wo) snapshot the traffic counters; 0x100 + 4 * i (ro) snapshot of counter i, in
//         PuffinLink.counterNames order (link clock, free-running, cleared by a soft reset)
//   0x500 + 4 * lane, lane 0..33 (in.bits, in.valid, out.ready): bits 4:0
//         IDELAY tap (not out.ready), bits 6:5 sample (0 rise n, 1 fall n,
//         2 fall n - 1)
//   0x0F0 (ro, latency-histogram builds only: PuffinLinkRegsParams(latHist = true)) layout version:
//         bits 7:0 = 2 (latency counters present), 15:8 = number of snapshot counters. Reads 0 elsewhere.
//         The latency counters follow the 25 base counters (PuffinLink.latCounterNames, from 0x164).
// linkStat: 15:0 current phase step (signed), 16 MMCM locked, 17 phase step in
//   progress, 18 IDELAYCTRL ready, 19 receive overflow (sticky until a soft
//   reset), 20 bad header (a header-slot phit >= 5: lost framing; sticky),
//   21 backpressured (the chip offered a beat while ready was low; sticky),
//   31 this PHY is present.
// A soft reset resets the FPGA system (buses, serdesser, link datapath) and
// keeps the settings, the DDR controller and the link MMCM.
//==========================================================

object PuffinLink {
  val nData = 32
  /** Chip-driven lanes with a sample setting: in.bits, in.valid, out.ready. */
  val nRx = nData + 2
  /** Per-lane receive setting: bits 4:0 delay tap, bits 6:5 sample edge. */
  val rxCfgBits = 7
  /** TileLink channels on the link (testchipip TLSerdesser: A..E); PhitArbiter headers are 0..4. */
  val nTlChannels = 5
  /** PhitArbiter header values (TLSerdesser channel order, both directions). */
  val chA = 4; val chD = 1
  /** Diagnostic traffic counters, snapshotted together on a write of 0x0F8 and read at 0x100 + 4 * i:
    * link clock cycles; beats received / sent; cycles a chip beat was refused; flits received on
    * channel A (chip requests and write data) and D (replies to FPGA-initiated TSI); flits sent on
    * channel D (read data and acks to the chip) and A (FPGA TSI requests to the chip). A TileLink
    * record (one data beat of 8 bytes, or a header-only message) is 3 flits. */
  val counterNames = Seq("cycles", "rxBeats", "txBeats", "bpCycles", "rxFlitsA", "rxFlitsD", "txFlitsD", "txFlitsA") ++
    // TileLink message decode (testchipip TLChannelCompactor records: 3 flits; flit0 bit 1 = header record).
    // Chip requests (A, chip -> FPGA): Get / Put (Full or Partial) by size <= 8 B, 16 B, 32 B, 64 B.
    Seq("get8", "get16", "get32", "get64", "put8", "put16", "put32", "put64") ++
    // Responses (D, FPGA -> chip): AccessAckData, AccessAck.
    Seq("ackData", "ack") ++
    // Requests inside the FPGA (A header received, D header not yet sent): sum over cycles, and cycles
    // spent at 0, 1, 2, 3, 4 and >= 5 in flight. Sum / requests = mean FPGA-side residency in cycles.
    Seq("inflightSum", "inflight0", "inflight1", "inflight2", "inflight3", "inflight4", "inflight5p")
  val nCounters = counterNames.size
  /** Opt-in latency counters (PuffinLinkRegsParams(latHist = true)), snapshot indices from nCounters (25).
    * Latency of a chip Get, in link cycles, from its acceptance (the A header record's last flit enters
    * the receive queue; the decoder's request point) to the D header record's first flit accepted for
    * sending (first) and to the last flit of its last data record (last). Matched by TileLink source
    * (256-entry timestamp table). Sums and max wrap/saturate at 32 bits. Histograms: latBucketEdges.
    * first-beat histograms split by Get size (32 B: Atlas DMA, 64 B: CPU refills); last-beat over all Gets. */
  val latBucketEdges = Seq(16, 20, 24, 28, 32, 40, 48, 64, 80, 96, 112, 128, 160, 192, 256)
  val nLatBuckets = latBucketEdges.size + 1
  val latCounterNames = Seq("latGets", "latFirstSum", "latLastSum", "latFirstMax", "latLastMax") ++
    (0 until nLatBuckets).map(i => s"latFirst32_$i") ++ (0 until nLatBuckets).map(i => s"latFirst64_$i") ++
    (0 until nLatBuckets).map(i => s"latLast_$i")
  def nCountersFor(latHist: Boolean): Int = nCounters + (if (latHist) latCounterNames.size else 0)
  val latLayoutVersion = 2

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
class PuffinLinkSignals(val directed: Boolean, val nSnap: Int = PuffinLink.nCounters) extends Record {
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
  val rxThrottle = out(8)     // diagnostic: 3:0 receive, 7:4 transmit cycles blocked of every 16 (0 = off)
  val snapToggle = out(1)     // diagnostic: flips on each write of 0x0F8; the PHY then snapshots its counters
  val snap      = in(32 * nSnap)  // the counter snapshot (link clock), PuffinLink.counterNames (++ latCounterNames) order
  val elements = scala.collection.immutable.SeqMap(
    "hardReset" -> hardReset, "softRst" -> softRst, "linkStat" -> linkStat, "linkInfo" -> linkInfo, "clkInv" -> clkInv,
    "psTarget" -> psTarget, "rxLat" -> rxLat, "rxCfg" -> rxCfg, "softReq" -> softReq, "rxThrottle" -> rxThrottle,
    "snapToggle" -> snapToggle, "snap" -> snap)
  override def cloneType: this.type = new PuffinLinkSignals(directed, nSnap).asInstanceOf[this.type]
}

/** `phaseSteps`: the forwarded-clock phase after power-on (psTarget reset value,
  * MMCM fine-shift steps), so that the link works without host calibration. */
case class PuffinLinkRegsParams(base: BigInt = BigInt("200000000", 16), phaseSteps: Int = 0,
    latHist: Boolean = false) {  // latHist: opt-in Get latency counters (see PuffinLink.latCounterNames)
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
    val nSnap = nCountersFor(params.latHist)
    val io = IO(new PuffinLinkSignals(directed = true, nSnap)).suggestName("io")
    // Settings survive a soft reset: reset by the harness reset only.
    val hardRst  = ResetCatchAndSync(clock, io.hardReset.asBool)
    val clkInv   = withReset(hardRst) { RegInit(false.B) }
    val psTarget = withReset(hardRst) { RegInit((params.phaseSteps & 0xffff).U(16.W)) }
    val rxLat    = withReset(hardRst) { RegInit(2.U(3.W)) }
    val rxCfg    = withReset(hardRst) { Seq.fill(nRx)(RegInit(0.U(rxCfgBits.W))) }
    val softReq  = RegInit(false.B)
    val rxThrottle = withReset(hardRst) { RegInit(0.U(8.W)) }
    io.rxThrottle := rxThrottle
    val snapToggle = RegInit(false.B)
    io.snapToggle := snapToggle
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
      0x0E4 -> Seq(ro(io.linkInfo)),
      0x0E8 -> Seq(rw(rxThrottle)),
      // Any write: snapshot the PHY counters (they are readable about 20 ns later).
      0x0F8 -> Seq(RegField.w(32, RegWriteFn((v: Bool, d: UInt) => {
        when (v) { snapToggle := !snapToggle }
        true.B })))) ++
      (if (params.latHist) Seq(0x0F0 -> Seq(ro((latLayoutVersion | (nSnap << 8)).U(32.W)))) else Nil) ++
      (0 until nSnap).map(i => (0x100 + 4 * i) -> Seq(ro(io.snap(32 * i + 31, 32 * i)))) ++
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
      val io = IO(new PuffinLinkSignals(directed = true, PuffinLink.nCountersFor(params.latHist))).suggestName("serial_tl_link")
      regs.module.io <> io
      io
    } }
    regs.outerIO = Some(InModuleBody {
      val io = IO(new PuffinLinkSignals(directed = true, PuffinLink.nCountersFor(params.latHist))).suggestName("serial_tl_link")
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
      val latHist = th.p(PuffinLinkRegsKey).exists(_.latHist)
      val w = Wire(new PuffinLinkSignals(directed = false, PuffinLink.nCountersFor(latHist))).suggestName(s"serial_tl_link_tap_$chipId")
      w.hardReset := th.referenceReset.asBool
      w.softRst := false.B
      w.linkStat := 0.U
      w.linkInfo := 0.U
      w.clkInv := 0.U
      w.psTarget := 0.U
      w.rxLat := 0.U
      w.rxCfg := 0.U
      w.softReq := false.B
      w.rxThrottle := 0.U
      w.snapToggle := 0.U
      w.snap := 0.U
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
    port.io.snap      := tap.snap
    tap.rxThrottle := port.io.rxThrottle
    tap.snapToggle := port.io.snapToggle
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
    // Compare to 1 kHz: the bus frequency goes through a truncated Hz value in the DTS, so a
    // 1000/7 MHz bus reads back as 142.857142 MHz here and 142.857142857... in the clock map.
    def same(a: Double, b: Double) = math.abs(a - b) < 1e-3
    for ((name, (freqHz, clock)) <- clockMap) {
      val freqMHz = freqHz / 1e6
      PuffinLink.clock(freqMHz) match {
        case Some(c) if !same(freqMHz, refClockFreqMHz) => clock := c
        case _ =>
          require(same(freqMHz, refClockFreqMHz),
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
  idelayRefsMHz: Seq[Double] = Seq(200.0),
  mmcmFromBoardClock: Boolean = false
) extends HarnessBinder({
  case (th: HasHarnessInstantiators, port: SerialTLPort, chipId: Int) => {
    import PuffinLink._
    val ath  = SophiaLakePins.harness(th)
    val tap  = PuffinLinkTap(th, chipId)
    // mmcmFromBoardClock: clock the MMCM from the 50 MHz board oscillator instead of the bus
    // (reference) clock, so the link plan does not depend on the bus frequency (e.g. a 142.857 MHz
    // bus cannot make 200 MHz on the 1/8 multiplier grid). The link logic crosses to the bus
    // through the serial-TL PHY's async queues either way.
    val impl = th.asInstanceOf[SophiaLakeHarness#HarnessLikeImpl]
    val (mmcmInMHz, mmcmIn) =
      if (mmcmFromBoardClock) (ath.boardClockFreqMHz, impl.boardClock)
      else (th.referenceClockFreqMHz, th.referenceClock)
    val plan = MmcmPlan(mmcmInMHz, clockMHz, vcoMaxMHz, idelayRefsMHz)
    // A fast-bus design may also run its front and periphery buses at the board oscillator
    // frequency (SophiaLakePenguin26FastBusConfig); offer that clock to the clock instantiator.
    if (mmcmFromBoardClock) {
      provideClock(ath.boardClockFreqMHz, impl.boardClock)
      // The board clock (sys_clock) now clocks logic directly (the 50 MHz front/periphery buses),
      // but the shell puts it in no clock group, so Vivado would time its async crossings to the
      // bus, DDR and SPI-TSI clocks as synchronous paths. They all go through AsyncQueues.
      addXdc("set_clock_groups -asynchronous -group [get_clocks sys_clock]")
    }
    require(clockMHz != th.referenceClockFreqMHz, "the link clock must differ from the reference")
    require(rxDepth >= 12)
    port.io match {
      case io: DecoupledInternalSyncPhitIO =>
        require(io.phitWidth == nData)
        val hardRst = tap.hardReset.asBool

        val mmcm = Module(new MMCME2_ADV(1000.0 / mmcmInMHz, plan.mult,
          plan.linkDivide, plan.refDivide, plan.linkDivide)).suggestName("stl_link_mmcm")
        mmcm.CLKIN1   := mmcmIn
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

          // Diagnostic throttle (0x0E8): in each 16-cycle window, block the receive queue's drain
          // for bits 3:0 cycles (it fills and in.ready toggles: forced backpressure at any bus clock)
          // and the transmit enqueue for bits 7:4 cycles (FPGA -> chip bandwidth (16 - n) / 16).
          val thr = RegNext(RegNext(tap.rxThrottle))  // quasi-static setting from the register domain
          // rxOpen / txOpen are registers (the compare is done a cycle ahead on the next count), so
          // only one flop gates each ready: the gating adds no logic to the 5 ns PHY paths.
          val thrCnt = RegInit(0.U(4.W))
          val thrCntNext = thrCnt + 1.U
          thrCnt := thrCntNext
          val rxOpen = RegNext(thrCntNext >= thr(3, 0), true.B)
          val txOpen = RegNext(thrCntNext >= thr(7, 4), true.B)

          val tx = Module(new PuffinLinkTx(nData)).suggestName("stl_tx")
          tx.enqValid := io.out.valid && txOpen
          tx.enqBits  := io.out.bits.phit
          io.out.ready := tx.enqReady && txOpen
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
          io.in.valid := rxq.io.deq.valid && rxOpen
          io.in.bits  := rxq.io.deq.bits
          rxq.io.deq.ready := io.in.ready && rxOpen

          // Diagnostics (sticky until a soft reset). The chip's PhitArbiter sends a header phit
          // (the channel number, zero-extended) before each flit; flits are one phit wide, so
          // accepted beats alternate header, data. A dropped, duplicated or bit-flipped beat
          // puts a data word in a header slot: badHeader. backpressured: the chip offered a
          // beat while the paired ready was low (the receive queue pushed back at least once).
          val hdrSlot = RegInit(true.B)
          when (fire) { hdrSlot := !hdrSlot }
          val badHeader = RegInit(false.B)
          when (fire && hdrSlot && rxq.io.enq.bits.phit >= nTlChannels.U) { badHeader := true.B }
          val backpressured = RegInit(false.B)
          when (beatValid && !readyHist(tap.rxLat)) { backpressured := true.B }

          // Traffic counters (profiling; read over the register port while the chip runs):
          // beats received from the chip, beats accepted for sending to the chip, and cycles the
          // chip offered a beat that the FPGA refused.
          // Per-channel flit counts decode the alternating header/data stream in each direction.
          val txFire = io.out.valid && io.out.ready
          val txHdrSlot = RegInit(true.B)
          when (txFire) { txHdrSlot := !txHdrSlot }
          val rxCh = RegInit(0.U(3.W)); when (fire && hdrSlot) { rxCh := rxq.io.enq.bits.phit(2, 0) }
          val txCh = RegInit(0.U(3.W)); when (txFire && txHdrSlot) { txCh := io.out.bits.phit(2, 0) }
          val rxData = fire && !hdrSlot
          val txData = txFire && !txHdrSlot
          val incs = Seq(true.B, fire, txFire, beatValid && !readyHist(tap.rxLat),
            rxData && rxCh === chA.U, rxData && rxCh === chD.U, txData && txCh === chD.U, txData && txCh === chA.U)

          // Message decode, one cycle behind (registered inputs). Each channel's data phits form 3-flit
          // records; a per-channel flit index finds record starts (reset with the link).
          val rxAv = RegNext(rxData && rxCh === chA.U, false.B); val rxPh = RegNext(rxq.io.enq.bits.phit)
          val txDv = RegNext(txData && txCh === chD.U, false.B); val txPh = RegNext(io.out.bits.phit)
          val rxAIdx = RegInit(0.U(2.W)); val rxAHead = RegInit(false.B)
          when (rxAv) {
            rxAIdx := Mux(rxAIdx === 2.U, 0.U, rxAIdx + 1.U)
            when (rxAIdx === 0.U) { rxAHead := rxPh(1) }
          }
          val txDIdx = RegInit(0.U(2.W))
          when (txDv) { txDIdx := Mux(txDIdx === 2.U, 0.U, txDIdx + 1.U) }
          // A header: flit2 [23:21] opcode (Get 4, PutFull 0, PutPartial 1), [17:10] size (log2 bytes).
          val aHdr  = rxAv && rxAIdx === 2.U && rxAHead
          val aOp   = rxPh(23, 21); val aSize = rxPh(17, 10)
          val isGet = aHdr && aOp === 4.U
          val isPut = aHdr && (aOp === 0.U || aOp === 1.U)
          def sz(m: Bool, lo: Int, hi: Int) = m && aSize >= lo.U && aSize <= hi.U
          // D header: flit0 [1] head, [31:29] opcode (AccessAckData 1, AccessAck 0), [26:19] size.
          val dHdr  = txDv && txDIdx === 0.U && txPh(1)
          val dOp   = txPh(31, 29)
          val reqIn = aHdr && (aOp === 4.U || aOp === 0.U || aOp === 1.U)
          val rspOut = dHdr && (dOp === 0.U || dOp === 1.U)
          val inflight = RegInit(0.U(8.W))
          inflight := inflight + reqIn.asUInt - rspOut.asUInt
          val decIncs = Seq(sz(isGet, 0, 3), sz(isGet, 4, 4), sz(isGet, 5, 5), sz(isGet, 6, 15),
            sz(isPut, 0, 3), sz(isPut, 4, 4), sz(isPut, 5, 5), sz(isPut, 6, 15),
            dHdr && dOp === 1.U, dHdr && dOp === 0.U)
          val occIncs = Seq(0, 1, 2, 3, 4).map(k => inflight === k.U) :+ (inflight >= 5.U)

          // Increments are registered first so the counters stay off the PHY's timing paths.
          val amounts: Seq[UInt] = (incs ++ decIncs).map(i => RegNext(i, false.B).asUInt) ++
            Seq(RegNext(inflight, 0.U)) ++ occIncs.map(i => RegNext(i, false.B).asUInt)
          require(amounts.size == nCounters)
          val baseCounters = amounts.map { a => val c = RegInit(0.U(32.W)); c := c + a; c }

          // Opt-in Get latency counters (PuffinLinkRegsParams(latHist = true)). Inputs are the decoder's
          // registered flits; every stage below is registered (table read -> latency -> bucket -> count).
          val latHist = th.p(PuffinLinkRegsKey).exists(_.latHist)
          val latCounters: Seq[UInt] = if (!latHist) Nil else {
            val now = RegInit(0.U(16.W)); now := now + 1.U
            // A header flit2: [9:2] source. Gets only.
            val aSrc = rxPh(9, 2)
            val tsTab = Mem(256, UInt(17.W))  // {valid Get, timestamp}
            when (isGet) { tsTab(aSrc) := Cat(1.U(1.W), now) }
            // D header flit0: [18:11] source, [26:19] size, [31:29] opcode (AccessAckData 1).
            val dSrc = txPh(18, 11); val dSize = txPh(26, 19)
            val ent = tsTab(dSrc)
            val dStart = dHdr && dOp === 1.U && ent(16)
            // message length in flits: header record + max(1, 2^size / 8) data records, 3 flits each
            val nData = Mux(dSize <= 3.U, 1.U, (1.U << (dSize.min(6.U) - 3.U)(2, 0)))
            val flitsLeft = RegInit(0.U(5.W)); val msgTs = Reg(UInt(16.W)); val msgOn = RegInit(false.B)
            val lastV = WireDefault(false.B)
            when (txDv) {
              when (dHdr) { flitsLeft := (nData * 3.U) + 2.U; msgTs := ent(15, 0); msgOn := dStart }
              .elsewhen (flitsLeft =/= 0.U) {
                flitsLeft := flitsLeft - 1.U
                when (flitsLeft === 1.U) { lastV := msgOn; msgOn := false.B }
              }
            }
            // stage 1: latencies
            val fV = RegNext(dStart, false.B); val fLat = RegNext(now - ent(15, 0))
            val f32 = RegNext(dSize === 5.U); val f64 = RegNext(dSize === 6.U)
            val lV = RegNext(lastV, false.B); val lLat = RegNext(now - msgTs)
            // stage 2: buckets (one-hot from a thermometer of the edges)
            def oneHot(l: UInt): UInt = {
              val t = latBucketEdges.map(e => l >= e.U)           // t(i): l >= edge i
              val ge = true.B +: t; val lt = t.map(!_) :+ true.B   // bucket i: l >= edge(i-1) and l < edge(i)
              VecInit((0 until nLatBuckets).map(i => ge(i) && lt(i))).asUInt
            }
            val fV2 = RegNext(fV, false.B); val fOH = RegNext(oneHot(fLat)); val fL2 = RegNext(fLat)
            val f32b = RegNext(f32); val f64b = RegNext(f64)
            val lV2 = RegNext(lV, false.B); val lOH = RegNext(oneHot(lLat)); val lL2 = RegNext(lLat)
            def cnt(inc: Bool): UInt = { val c = RegInit(0.U(32.W)); when (inc) { c := c + 1.U }; c }
            def acc(v: Bool, x: UInt): UInt = { val c = RegInit(0.U(32.W)); when (v) { c := c + x }; c }
            def mx(v: Bool, x: UInt): UInt = { val c = RegInit(0.U(32.W)); when (v && x > c) { c := x }; c }
            Seq(cnt(fV2), acc(fV2, fL2), acc(lV2, lL2), mx(fV2, fL2), mx(lV2, lL2)) ++
              (0 until nLatBuckets).map(i => cnt(fV2 && f32b && fOH(i))) ++
              (0 until nLatBuckets).map(i => cnt(fV2 && f64b && fOH(i))) ++
              (0 until nLatBuckets).map(i => cnt(lV2 && lOH(i)))
          }
          require(latCounters.size == (if (latHist) latCounterNames.size else 0))
          val counters = baseCounters ++ latCounters
          // Snapshot on each flip of the register-domain toggle (synchronized; quasi-static result).
          val snapSync = SynchronizerShiftReg(tap.snapToggle.asBool, 3)
          val snapTake = snapSync =/= RegNext(snapSync, false.B)
          val snapRegs = counters.map(c => RegEnable(c, 0.U(32.W), snapTake))
          tap.snap := Cat(snapRegs.reverse)

          tap.linkStat := Cat(1.U(1.W), 0.U(9.W), backpressured, badHeader, overflow, idelayCtrl.io.RDY,
            psBusy, mmcm.LOCKED, psCurrent.asUInt)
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
        // With the MMCM on the board clock, CLKIN1 is no longer the bus clock, so declare the link
        // clock async to the bus (harness PLL) clock too. Without this Vivado timed the serial-TL
        // PHY's link<->bus async queues as synchronous: false setup/hold failures (-1.8/-0.5 ns at
        // an 111 MHz bus) wherever the bus is not an integer fraction of 200 MHz.
        if (mmcmFromBoardClock)
          addXdc(s"set_clock_groups -asynchronous -group $linkClk -group " +
            "[get_clocks -of_objects [get_pins -hier -filter {NAME =~ *harnessSysPLLNode/clk_out1}]]")
        println(f"Puffin link PHY: $clockMHz MHz from ${mmcmInMHz} MHz, VCO ${plan.vcoMHz}%.1f MHz, " +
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
    idelayRefsMHz: Seq[Double] = Seq(200.0), busMHz: Double = 50) extends Config(
  new WithPuffinLinkSoftReset ++
  new WithPuffinLinkRegsHarness ++
  new WithPuffinLinkPhy(clockMHz = linkMHz, chipPins = SophiaLakePins.fa26ChipLink,
    vcoMaxMHz = vcoMaxMHz, idelayRefsMHz = idelayRefsMHz, mmcmFromBoardClock = busMHz != 50) ++
  new WithPuffinLinkRegsPunchthrough ++
  new WithPuffinLinkRegs(PuffinLinkRegsParams(phaseSteps = phaseSteps)) ++
  new WithSerialTL(Seq(PuffinLink.serialTL(linkMHz))) ++
  new WithPuffinLinkClockInstantiator ++
  new SophiaLakeConfig(freqMHz = busMHz))

/** Penguin26 serial-TL at 200 MHz. Verified on silicon (2026-12-22, SophiaLake C1 + Puffin): a
  * link_sweep.py phase sweep plus a 120 s bulk write/read soak of 16 MiB of FPGA DDR from the chip
  * (about 5 GB written plus read back in total, 41-42 MB/s combined, 0 errors).
  *
  * The chip core must run at 200 MHz or 500 MHz. The PHY settings differ between the two, and the
  * bitstream does not power up with either, so apply them after programming the FPGA
  * (`link_sweep.py --apply <json>` with {"settings": {...}}, or the PHY registers at 0x2_0000_0000):
  *
  *   chip VCORE 0.85 V, core clock 200 MHz:
  *     {"phase": 153, "rx_edge": 0, "rx_tap": 16, "clk_inv": 0, "rx_lat": 4}   (rx rise n, tap 16)
  *
  *   chip VCORE 1.0 V, core clock 500 MHz:
  *     {"phase": 149, "rx_edge": 1, "rx_tap": 0, "clk_inv": 0, "rx_lat": 3}    (rx fall n, tap 0)
  *
  * rx_lat only matters while the FPGA's receive queue pushes back (in.ready low), and then it must
  * match the chip exactly, or each ready transition drops or duplicates a word and the framing is
  * lost (linkStat bit 20 on diag builds). At 1.0 V / 500 MHz the correct value is 3: with forced
  * backpressure (0x0E8 throttle) on a bus-100 build, TinyLlama passes at 3 and hangs at 4 (bad
  * header) and 5; on bus-50 and bus-83.3 builds it passes at 3 and hangs at 4 and 5. CPU-only soaks
  * (stl-memtest, memlat) rarely fill the queue and pass at 3, 4 and 5; a bus-100 build never pushes
  * back during TinyLlama, so 4 also passes there. Select rx_lat with backpressure: Atlas DMA
  * traffic, or a throttled diag build. (At the 0.85 V / 200 MHz point above, 4 was chosen from
  * soaks only and is unverified under backpressure. 175 MHz needs rx_lat 3.) link_sweep.py only
  * does single SBA reads and passes at any rx_lat. With the core at 500 MHz, run link_sweep.py with
  * --reset-tcl reset-halt: srst-haltreq leaves openocd's hart state unknown there.
  * 250 MHz has a 2-point phase window and 300 MHz does not meet FPGA timing. See
  * SophiaLakePenguin26Link225Config for the highest link clock verified so far. */
class SophiaLakePenguin26Link200Config extends SophiaLakePenguin26LinkConfig(200)

/** Penguin26 serial-TL at 225 MHz: the highest link clock verified so far (2026-12-23, SophiaLake
  * C1 + Puffin, chip VCORE 1.0 V / core clock 500 MHz). Passed a link_sweep.py phase sweep (34 of
  * 56 points, 2.7 of 4.44 ns) and a 120 s bulk write/read soak of 16 MiB of FPGA DDR from the chip
  * (about 5 GB written plus read back in total, 41-42 MB/s combined, 0 errors).
  *
  * 225 MHz is not reachable with a ~200 MHz IDELAYCTRL reference, so it uses the 300 MHz one
  * (DS181 Table 25 allows 200/300 MHz, and 400 MHz on -2/-3): VCO 900 MHz, link /4, reference /3.
  * IDELAY taps are then 52.08 ps (1/(64 x 300 MHz)), so run link_sweep.py with --tap-ps 52.083.
  *
  * PHY settings to apply after programming, chip at 1.0 V / 500 MHz:
  *   {"phase": 97, "rx_edge": 0, "rx_tap": 20, "clk_inv": 0, "rx_lat": 4}   (rx rise n, tap 20)
  * rx_lat 5 also passes, 3 hangs under bulk traffic. 230 MHz has a 60% single-read phase window but
  * hangs under bulk traffic at every phase and rx_lat tried, so the limit lies between 225 and 230.
  *
  * NOT RECOMMENDED (follow-up, Dec 2026) — kept for reference only:
  *  1. It fails under load. Nicolas saw the 225 MHz link fail under load with the FPGA bus at 100 MHz.
  *     The soak above ran with a 50 MHz FPGA bus and never back-pressured the 16-entry receive queue,
  *     which is the only condition under which rx_lat matters (each received beat is paired with
  *     readyHist(rxLat)). The same trap exists at 200 MHz: rx_lat 4 looked fine there until the queue
  *     was forced to push back (throttle register 0x0E8), then it corrupted the serial framing (sticky
  *     bad-header bit 20 in linkStat) and rx_lat 5 wedged the FPGA; rx_lat 3 is the correct value at
  *     200 MHz on every build. At 225 MHz rx_lat 3 hangs, so no setting has been shown safe under load.
  *  2. It does not improve performance. The chip's memory traffic is latency x concurrency bound, not
  *     link-bandwidth bound (link ~20 % utilized): a 2-layer TinyLlama run took the same time at 225 MHz
  *     as at 200 MHz with the same 50 MHz FPGA bus (within 0.5 %).
  * Use the 200 MHz link with rx_lat 3 (PHY 149/1/0/3) and the faster FPGA-side configs in
  * FastBusExperiments*.scala / HitPathExperiments.scala instead (see README.md). */
class SophiaLakePenguin26Link225Config extends SophiaLakePenguin26LinkConfig(225,
  vcoMaxMHz = 1440, idelayRefsMHz = Seq(200.0, 300.0))


// Link-frequency experiments, NOT RECOMMENDED (see the note on SophiaLakePenguin26Link225Config: the
// rx_lat 4 "passes" were never back-pressured, and a faster link doesn't speed up the workload):
// 210 passed a soak (phase 121, rx rise tap 28, rx_lat 4) but was never tested under backpressure;
// 230 hangs under bulk traffic; 240/250 untested or failing; 225 with SPI-TSI for fast loads.
class SophiaLakePenguin26Link210Config extends SophiaLakePenguin26LinkConfig(210)
class SophiaLakePenguin26Link230Config extends SophiaLakePenguin26LinkConfig(230)
class SophiaLakePenguin26Link240Config extends SophiaLakePenguin26LinkConfig(240)
class SophiaLakePenguin26Link250Config extends SophiaLakePenguin26LinkConfig(250)
class SophiaLakePenguin26Link225SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26Link225Config)

// FPGA bus clock experiments (uncommitted): 200 MHz link with the FPGA-side bus (and so the path
// to the DDR controller, whose user side runs at 100 MHz) above the default 50 MHz.
class SophiaLakePenguin26Link200Bus100Config extends SophiaLakePenguin26LinkConfig(200, busMHz = 100)
class SophiaLakePenguin26Link200Bus125Config extends SophiaLakePenguin26LinkConfig(200, busMHz = 125)
class SophiaLakePenguin26Link200Bus100SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26Link200Bus100Config)
class SophiaLakePenguin26Link200SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26Link200Config)
class SophiaLakePenguin26Link200Bus125SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26Link200Bus125Config)
class SophiaLakePenguin26Link200Bus142SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26LinkConfig(200, busMHz = 1000.0 / 7))
class SophiaLakePenguin26Link200Bus166SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26LinkConfig(200, busMHz = 1000.0 / 6))

/** Insert a TLBuffer between the front bus's async crossing and the system-bus crossbar. In the
  * 100 MHz split-clock build every remaining failing path (87 endpoints, -0.246 ns) ran from the
  * crossbar arbitration (serial-TL vs front-bus requests) into the front-bus crossing's output
  * register enable, or from the memory port's D response into the crossing's D-side memory. Same
  * topology as rocket-chip's HierarchicalBusTopologyParams, plus `inject` on FBUS -> SBUS. */
class WithBufferedFbusToSbus extends Config((site, here, up) => {
  case TLNetworkTopologyLocated(InSubsystem) => up(TLNetworkTopologyLocated(InSubsystem)).map {
    case h: HierarchicalBusTopologyParams =>
      val drive = h.driveClocksFromSBus
      new TLBusWrapperTopology(
        instantiations = List((PBUS, h.pbus), (FBUS, h.fbus), (CBUS, h.cbus)),
        connections = List(
          (SBUS, CBUS, TLBusWrapperConnection.crossTo(h.xTypes.sbusToCbusXType, if (drive) Some(true) else None)),
          (CBUS, PBUS, TLBusWrapperConnection.crossTo(h.xTypes.cbusToPbusXType, if (drive) Some(true) else None)),
          (FBUS, SBUS, TLBusWrapperConnection(h.xTypes.fbusToSbusXType, if (drive) Some(false) else None,
            org.chipsalliance.diplomacy.nodes.BIND_QUERY, flipRendering = true)(
            masterNodeView = { case (w, q) => w.crossOutHelper(h.xTypes.fbusToSbusXType)(q) },
            inject = { q => TLBuffer()(q) }))))
    case t => t
  }
})

/** A TLBuffer between the system bus and the coherence manager. At a 100 MHz bus the worst path ran
  * from the head of a crossbar input buffer (serial-TL or fbus) through the sbus crossbar's arbiter and
  * address decode into the broadcast hub and back as ready: 14-15 logic levels, ~9.7 ns of 10 ns. The
  * buffer registers that ready (one more bus cycle, ~10 ns, on each memory access).
  * Note: this closes timing but does NOT improve performance: the extra cycle on every memory access
  * made a 2-layer TinyLlama run ~2 % slower than without it. The faster builds remove the coherence
  * hub altogether instead (WithSbusToMbusDirect in FastBusExperiments.scala). */
class WithBufferedSbusToCoh extends Config((site, here, up) => {
  case TLNetworkTopologyLocated(InSubsystem) => up(TLNetworkTopologyLocated(InSubsystem)).map {
    case c: CoherentBusTopologyParams =>
      new TLBusWrapperTopology(
        instantiations = c.instantiations,
        connections = (SBUS, COH, TLBusWrapperConnection(freechips.rocketchip.prci.NoCrossing, Some(true),
          org.chipsalliance.diplomacy.nodes.BIND_STAR)(inject = { q => TLBuffer()(q) })) +: c.connections.tail)
    case t => t
  }
})

/** Penguin26 link with a fast FPGA bus (sbus/mbus/obus/serial-TL at `busMHz`) while the front bus
  * (TSI host only: tsi2tl's address logic is the slowest path in the design, -5.4 ns at 100 MHz) and the
  * periphery bus (link PHY registers) stay at the 50 MHz board clock behind async crossings. TSI
  * loads are limited by the FTDI SPI/UART far below 50 MHz, so the slow front bus costs nothing. */
class SophiaLakePenguin26FastBusConfig(linkMHz: Int, busMHz: Double) extends Config(
  // The chip's requests into FPGA DDR (the serial-TL client) master on the front bus by default;
  // move them to the system bus so they stay on the fast clock (testchipip also requires the
  // client and manager buses to share a frequency). Only the TSI host is left on the front bus.
  new WithSerialTL(Seq(PuffinLink.serialTL(linkMHz).copy(
    client = Some(SerialTLClientParams(masterWhere = SBUS))))) ++
  // Two clock groups instead of one "uncore": the fast buses, and the 50 MHz front/periphery buses.
  new chipyard.clocking.WithClockGroupsCombinedByName(
    ("uncore", Seq("sbus", "mbus", "cbus", "obus", "implicit", "clock_tap"), Seq("tile")),
    ("slowio", Seq("pbus", "fbus"), Nil)) ++
  new WithBufferedFbusToSbus ++
  new WithBufferedSbusToCoh ++
  new chipyard.config.WithFrontBusFrequency(50) ++
  new chipyard.config.WithPeripheryBusFrequency(50) ++
  new chipyard.config.WithFbusToSbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new chipyard.config.WithCbusToPbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new SophiaLakePenguin26LinkConfig(linkMHz, busMHz = busMHz))

class SophiaLakePenguin26Link200FastBus100SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26FastBusConfig(200, 100))
class SophiaLakePenguin26Link200FastBus111SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26FastBusConfig(200, 1000.0 / 9))
class SophiaLakePenguin26Link200FastBus80SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26FastBusConfig(200, 80))
class SophiaLakePenguin26Link200FastBus83SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26FastBusConfig(200, 1000.0 / 12))
class SophiaLakePenguin26Link200FastBus90SPIConfig extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new SophiaLakePenguin26FastBusConfig(200, 1000.0 / 11))
