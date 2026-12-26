package chipyard.fpga.sophialake

import org.chipsalliance.cde.config._
import org.chipsalliance.diplomacy.nodes.BIND_QUERY
import freechips.rocketchip.diplomacy.{BufferParams, LazyModule}
import freechips.rocketchip.subsystem._
import freechips.rocketchip.tilelink._

/* Hit-path latency experiments (campaign 2026-12-25, hit-path owner). Every config here is
 * y125pflean2 (P26Y125PfLean: no FPGA hub, streamed MIG reads, no TLBuffer before TLToAXI4,
 * SBUS->OBUS buffer, read-ahead line buffer, 2-flop MIG crossing, no serial-TL flit queues) with
 * one change. See fpga-sweep/campaign/HITPATH.md for the stage table these changes come from.
 * Existing configs are untouched; all knobs here default to the existing behavior. */

/** WithSbusToMbusDirect with the request-side buffer selectable too: SBUS -> TLBuffer(a, d) ->
  * read-ahead line buffer -> MBUS. In y125pflean2 this buffer is TLBuffer(default, default): one
  * bus cycle (8 ns) on the request and one on the response of EVERY access, hits included. It was
  * added for the coherence-hub topology (the hub's ready path); the line buffer now has its own
  * registered input stage, so the request buffer is only a timing convenience. */
class WithSbusToMbusDirectBuf(a: BufferParams, d: BufferParams, prefetch: LinePrefetchParams)
    extends Config((site, here, up) => {
  case TLNetworkTopologyLocated(InSubsystem) => up(TLNetworkTopologyLocated(InSubsystem)).map {
    case c: CoherentBusTopologyParams =>
      new TLBusWrapperTopology(
        instantiations = List((MBUS, c.mbus)),
        connections = List((SBUS, MBUS, TLBusWrapperConnection(c.sbusToMbusXType,
          if (c.driveMBusClockFromSBus) Some(true) else None, BIND_QUERY)(
          slaveNodeView = { case (w, p) => w.crossInHelper(c.sbusToMbusXType)(p) },
          inject = { q =>
            implicit val p: Parameters = q
            TLLinePrefetcher(prefetch) := TLBuffer(a, d)
          }))))
    case t => t
  }
})

/** y125pflean2 rebuilt from its parts with the SBUS -> MBUS buffer set to (a, d). (A topology
  * override placed on top of P26Y125PfLean cannot work: the topology below it is already a
  * TLBusWrapperTopology, so the SBUS -> MBUS connection is chosen here, in the same place
  * SophiaLakePenguin26FastBusXConfig(hub = "direct") chooses it.) P26H125Mbuf(default, default)
  * is y125pflean2 (RTL-checked). */
class P26H125Mbuf(a: BufferParams, d: BufferParams) extends Config(
  new WithSerialTLFlitBuffer(0) ++ new WithMIGLatency(true, true, crossingSync = 2) ++ new WithBufferedSbusToObus ++
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new testchipip.serdes.WithSerialTL(Seq(PuffinLink.serialTL(200).copy(
    client = Some(testchipip.serdes.SerialTLClientParams(masterWhere = SBUS))))) ++
  new chipyard.clocking.WithClockGroupsCombinedByName(
    ("uncore", Seq("sbus", "mbus", "cbus", "obus", "implicit", "clock_tap"), Seq("tile")),
    ("slowio", Seq("pbus", "fbus"), Nil)) ++
  new WithBufferedFbusToSbus ++
  new WithSbusToMbusDirectBuf(a, d, LinePrefetchParams()) ++
  new WithNTrackersPerBank(4) ++
  new chipyard.config.WithFrontBusFrequency(50) ++
  new chipyard.config.WithPeripheryBusFrequency(50) ++
  new chipyard.config.WithFbusToSbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new chipyard.config.WithCbusToPbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new SophiaLakePenguin26LinkConfig(200, busMHz = 125))
class P26H125MbufCtl  extends P26H125Mbuf(BufferParams.default, BufferParams.default)  // = y125pflean2 (control)
class P26H125MbufNone extends P26H125Mbuf(BufferParams.none, BufferParams.none)       // -1 cycle A, -1 cycle D
class P26H125MbufA0   extends P26H125Mbuf(BufferParams.none, BufferParams.default)    // -1 cycle A
class P26H125MbufD0   extends P26H125Mbuf(BufferParams.default, BufferParams.none)    // -1 cycle D
class P26H125MbufDFlow extends P26H125Mbuf(BufferParams.default, BufferParams.flow)   // D may pass through in the same cycle

/* ---- Serial-TL attachment built locally (PuffinSerialTL.scala) ---- */
/** Equivalence control: PuffinSerialTL with testchipip's defaults (client TLBuffer, 3-flop PHY sync).
  * Expected: the same hardware as y125pflean2 (checked by RTL diff, not meant for silicon). */
class P26H125StlRe     extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions()) ++ new P26Y125PfLean)
/** No TLBuffer between the serdesser client and the SBUS (A and D): -1 bus cycle each way, every access. */
class P26H125StlNoBuf  extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++ new P26Y125PfLean)
class P26H125StlA0     extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.default)) ++ new P26Y125PfLean)
class P26H125StlD0     extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.default, BufferParams.none)) ++ new P26Y125PfLean)
/** 2-flop synchronizers in the serial-TL PHY's link<->bus AsyncQueues (client buffer kept). */
class P26H125StlSync2  extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(phySync = 2)) ++ new P26Y125PfLean)
/** Combined: SBUS->MBUS buffer removed + serial-TL client buffer removed + 2-flop serial PHY sync. */
class P26H125Hit extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none, phySync = 2)) ++
  new P26H125Mbuf(BufferParams.none, BufferParams.none))
/** Combined without the 2-flop PHY change (conservative CDC). */
class P26H125HitS3 extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++
  new P26H125Mbuf(BufferParams.none, BufferParams.none))
/** Timing-feasible combination: serial-TL client buffer removed + SBUS->MBUS request buffer removed
  * (its response buffer kept: removing it failed timing, -0.88 ns, on the memory-port D -> prefetcher
  * arbiter -> crossbar -> fbus/serial-out path). */
class P26H125HitA extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++
  new P26H125Mbuf(BufferParams.none, BufferParams.default))

/* ---- Round 2 (coordinator 2026-12-25 evening) ---- */
/** h125hita + 2-flop synchronizers in the serial-TL PHY's link<->bus AsyncQueues (control: h125hita). */
class P26H125HitA2 extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none, phySync = 2)) ++
  new P26H125Mbuf(BufferParams.none, BufferParams.default))

/** WithSbusToMbusDirectBuf for the frozen pass-3a line cache (TLLineCacheV1, the z125lc16 module). */
class WithSbusToMbusDirectBufLCv1(a: BufferParams, d: BufferParams, lc: LineCacheV1Params)
    extends Config((site, here, up) => {
  case TLNetworkTopologyLocated(InSubsystem) => up(TLNetworkTopologyLocated(InSubsystem)).map {
    case c: CoherentBusTopologyParams =>
      new TLBusWrapperTopology(
        instantiations = List((MBUS, c.mbus)),
        connections = List((SBUS, MBUS, TLBusWrapperConnection(c.sbusToMbusXType,
          if (c.driveMBusClockFromSBus) Some(true) else None, BIND_QUERY)(
          slaveNodeView = { case (w, p) => w.crossInHelper(c.sbusToMbusXType)(p) },
          inject = { q =>
            implicit val p: Parameters = q
            LazyModule(new TLLineCacheV1(lc)).node := TLBuffer(a, d)
          }))))
    case t => t
  }
})

/** z125lc16 (P26Z125LC16: TLLineCacheV1 16 lines + runtime regs, lean trims) rebuilt from its parts with
  * the SBUS -> MBUS buffer set to (a, d). P26H125LC16Ctl reproduces z125lc16 (RTL-checked). */
class P26H125MbufLCv1(a: BufferParams, d: BufferParams, lc: LineCacheV1Params) extends Config(
  new WithLineCacheV1Regs ++
  new WithSerialTLFlitBuffer(0) ++ new WithMIGLatency(true, true, crossingSync = 2) ++ new WithBufferedSbusToObus ++
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new testchipip.serdes.WithSerialTL(Seq(PuffinLink.serialTL(200).copy(
    client = Some(testchipip.serdes.SerialTLClientParams(masterWhere = SBUS))))) ++
  new chipyard.clocking.WithClockGroupsCombinedByName(
    ("uncore", Seq("sbus", "mbus", "cbus", "obus", "implicit", "clock_tap"), Seq("tile")),
    ("slowio", Seq("pbus", "fbus"), Nil)) ++
  new WithBufferedFbusToSbus ++
  new WithSbusToMbusDirectBufLCv1(a, d, lc) ++
  new WithNTrackersPerBank(4) ++
  new chipyard.config.WithFrontBusFrequency(50) ++
  new chipyard.config.WithPeripheryBusFrequency(50) ++
  new chipyard.config.WithFbusToSbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new chipyard.config.WithCbusToPbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new SophiaLakePenguin26LinkConfig(200, busMHz = 125))
object HitPathLC { val lc16 = LineCacheV1Params(nLines = 16, maxDepth = 8, maxFills = 12) }
class P26H125LC16Ctl extends P26H125MbufLCv1(BufferParams.default, BufferParams.default, HitPathLC.lc16)  // = z125lc16
/** z125lc16 + serial-TL client buffer off + SBUS->MBUS request buffer off (the h125hita changes). */
class P26H125LC16HitA extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++
  new P26H125MbufLCv1(BufferParams.none, BufferParams.default, HitPathLC.lc16))

/** Opt-in Get latency histograms in PuffinLink (PuffinLink.latCounterNames, version register 0x0F0). */
class WithPuffinLinkLatHist extends Config((site, here, up) => {
  case PuffinLinkRegsKey => up(PuffinLinkRegsKey).map(_.copy(latHist = true))
})
/** h125lchita + latency histograms. */
class P26H125LC16HitAHist extends Config(new WithPuffinLinkLatHist ++ new P26H125LC16HitA)

/** P26H125Mbuf with the MIG crossing depth as a parameter (migSync = 3: the conservative-CDC line,
  * c125pfq0 = y125pf2 + no flit queues). P26H125MbufS(default, default, 3) reproduces c125pfq0. */
class P26H125MbufS(a: BufferParams, d: BufferParams, migSync: Int) extends Config(
  new WithSerialTLFlitBuffer(0) ++ new WithMIGLatency(true, true, crossingSync = migSync) ++ new WithBufferedSbusToObus ++
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new testchipip.serdes.WithSerialTL(Seq(PuffinLink.serialTL(200).copy(
    client = Some(testchipip.serdes.SerialTLClientParams(masterWhere = SBUS))))) ++
  new chipyard.clocking.WithClockGroupsCombinedByName(
    ("uncore", Seq("sbus", "mbus", "cbus", "obus", "implicit", "clock_tap"), Seq("tile")),
    ("slowio", Seq("pbus", "fbus"), Nil)) ++
  new WithBufferedFbusToSbus ++
  new WithSbusToMbusDirectBuf(a, d, LinePrefetchParams()) ++
  new WithNTrackersPerBank(4) ++
  new chipyard.config.WithFrontBusFrequency(50) ++
  new chipyard.config.WithPeripheryBusFrequency(50) ++
  new chipyard.config.WithFbusToSbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new chipyard.config.WithCbusToPbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new SophiaLakePenguin26LinkConfig(200, busMHz = 125))
class P26H125Q0Ctl extends P26H125MbufS(BufferParams.default, BufferParams.default, 3)   // = c125pfq0 (control)
/** c125pfq0 (3-flop MIG crossing) + the h125hita changes: serial-TL client buffer off, SBUS->MBUS request buffer off. */
class P26H125HitAQ extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++
  new P26H125MbufS(BufferParams.none, BufferParams.default, 3))
/** h125hitaq + MIG init_calib_complete synchronized into the bus clock (CDC-AUDIT.md M1). */
class P26H125HitAQCal extends Config(new WithDDRCalibSync ++ new P26H125HitAQ)
/** z125lc16 + serial-TL client buffer off only (fallback: h125lchita missed by -0.047 ns on a TSI D path). */
class P26H125LC16Stl extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++ new P26Z125LC16)
class P26H125LC16StlHist extends Config(new WithPuffinLinkLatHist ++ new P26H125LC16Stl)
/** h125hita (silicon-proven) + latency histograms. */
class P26H125HitAHist extends Config(new WithPuffinLinkLatHist ++ new P26H125HitA)
