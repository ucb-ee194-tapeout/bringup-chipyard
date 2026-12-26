package chipyard.fpga.sophialake

import org.chipsalliance.cde.config._
import org.chipsalliance.diplomacy.nodes.{BIND_STAR, BIND_QUERY}
import freechips.rocketchip.diplomacy.BufferParams
import freechips.rocketchip.prci.NoCrossing
import freechips.rocketchip.subsystem._
import freechips.rocketchip.tilelink._
import testchipip.serdes._

/* Overnight FPGA bus experiments (2026-12-24). Every config here is the tm2 architecture
 * (SophiaLakePenguin26FastBusConfig: split clocks, fbus/pbus at 50 MHz, serial-TL client on the
 * sbus, buffered fbus->sbus, link at 200 MHz, SPI-TSI, PuffinLink diagnostics) with one knob changed.
 * The existing configs are untouched. */

/** The SBUS -> coherence-manager connection with a TLBuffer whose request channels (A, C, E) are
  * always registered and whose response channels (B, D) use `bd` (default: 2-entry registered;
  * BufferParams.flow: may pass a response through in the same cycle; BufferParams.none: no buffer). */
class WithSbusToCohBuffer(bd: BufferParams) extends Config((site, here, up) => {
  case TLNetworkTopologyLocated(InSubsystem) => up(TLNetworkTopologyLocated(InSubsystem)).map {
    case c: CoherentBusTopologyParams =>
      new TLBusWrapperTopology(
        instantiations = c.instantiations,
        connections = (SBUS, COH, TLBusWrapperConnection(NoCrossing, Some(true), BIND_STAR)(
          inject = { q => TLBuffer(BufferParams.default, bd)(q) })) +: c.connections.tail)
    case t => t
  }
})

/** No coherence manager: the FPGA system has no caching masters (NoCoresConfig; the chip's own
  * broadcast hub is the point of coherence and serializes same-line requests), so the broadcast hub
  * only adds trackers, a data queue and logic. The system bus drives the memory bus directly through
  * a TLBuffer (`bd` for the response channels). TileLink lets a manager reorder requests from
  * different sources; same-source order is kept by the AXI4 ID mapping downstream. */
class WithSbusToMbusDirect(bd: BufferParams, prefetch: Option[LinePrefetchParams] = None,
    lineCache: Option[LineCacheParams] = None, lineCacheV1: Option[LineCacheV1Params] = None,
    lineCacheFast: Option[LineCacheFastParams] = None) extends Config((site, here, up) => {
  case TLNetworkTopologyLocated(InSubsystem) => up(TLNetworkTopologyLocated(InSubsystem)).map {
    case c: CoherentBusTopologyParams =>
      new TLBusWrapperTopology(
        instantiations = List((MBUS, c.mbus)),
        connections = List((SBUS, MBUS, TLBusWrapperConnection(c.sbusToMbusXType,
          if (c.driveMBusClockFromSBus) Some(true) else None, BIND_QUERY)(
          slaveNodeView = { case (w, p) => w.crossInHelper(c.sbusToMbusXType)(p) },
          inject = { q => (prefetch, lineCache) match {
            case (None, None) if lineCacheFast.isDefined =>
              // no A buffer: the fast line cache's input register is the request register
              implicit val p: Parameters = q
              freechips.rocketchip.diplomacy.LazyModule(new TLLineCacheFast(lineCacheFast.get)).node := TLBuffer(BufferParams.none, bd)
            case (None, None) if lineCacheV1.isDefined =>
              implicit val p: Parameters = q
              freechips.rocketchip.diplomacy.LazyModule(new TLLineCacheV1(lineCacheV1.get)).node := TLBuffer(BufferParams.default, bd)
            case (None, Some(lc)) =>
              implicit val p: Parameters = q
              freechips.rocketchip.diplomacy.LazyModule(new TLLineCache(lc)).node := TLBuffer(BufferParams.default, bd)
            case (None, None) => TLBuffer(BufferParams.default, bd)(q)
            // SBUS -> TLBuffer -> read-ahead line buffer -> MBUS (every DRAM access, chip or TSI, passes it)
            case (Some(pf), _) =>
              implicit val p: Parameters = q
              TLLinePrefetcher(pf) := TLBuffer(BufferParams.default, bd)
          } }))))
    case t => t
  }
})

/** tm2 with knobs. hub: "buf" (tm2: TLBuffer on SBUS->COH, response side `bd`), "direct" (no
  * coherence manager), "bufferless" (tm2 buffer + bufferless broadcast trackers). */
class SophiaLakePenguin26FastBusXConfig(busMHz: Double, hub: String = "buf",
    bd: BufferParams = BufferParams.default, trackers: Int = 4,
    prefetch: Option[LinePrefetchParams] = None, lineCache: Option[LineCacheParams] = None,
    lineCacheV1: Option[LineCacheV1Params] = None, lineCacheFast: Option[LineCacheFastParams] = None) extends Config(
  new WithSophiaLakeFTDISPITSI ++
  new testchipip.tsi.WithSPITSIClient ++
  new WithNoUARTTSI ++
  new WithSerialTL(Seq(PuffinLink.serialTL(200).copy(
    client = Some(SerialTLClientParams(masterWhere = SBUS))))) ++
  new chipyard.clocking.WithClockGroupsCombinedByName(
    ("uncore", Seq("sbus", "mbus", "cbus", "obus", "implicit", "clock_tap"), Seq("tile")),
    ("slowio", Seq("pbus", "fbus"), Nil)) ++
  new WithBufferedFbusToSbus ++
  (hub match {
    case "buf"        => new WithSbusToCohBuffer(bd)
    case "direct"     => new WithSbusToMbusDirect(bd, prefetch, lineCache, lineCacheV1, lineCacheFast)
    case "bufferless" => new WithSbusToCohBuffer(bd) ++ new WithBufferlessBroadcastHub
  }) ++
  new WithNTrackersPerBank(trackers) ++
  new chipyard.config.WithFrontBusFrequency(50) ++
  new chipyard.config.WithPeripheryBusFrequency(50) ++
  new chipyard.config.WithFbusToSbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new chipyard.config.WithCbusToPbusCrossingType(freechips.rocketchip.prci.AsynchronousCrossing()) ++
  new SophiaLakePenguin26LinkConfig(200, busMHz = busMHz))

// 100 MHz
class P26X100Base     extends SophiaLakePenguin26FastBusXConfig(100)                                   // = tm2 arch (+ decoder)
class P26X100DFlow    extends SophiaLakePenguin26FastBusXConfig(100, bd = BufferParams.flow)
class P26X100DNone    extends SophiaLakePenguin26FastBusXConfig(100, bd = BufferParams.none)
class P26X100T8       extends SophiaLakePenguin26FastBusXConfig(100, trackers = 8)
class P26X100T2       extends SophiaLakePenguin26FastBusXConfig(100, trackers = 2)
class P26X100Direct   extends SophiaLakePenguin26FastBusXConfig(100, hub = "direct")
class P26X100DirectDNone extends SophiaLakePenguin26FastBusXConfig(100, hub = "direct", bd = BufferParams.none)
class P26X100Bufferless extends SophiaLakePenguin26FastBusXConfig(100, hub = "bufferless")
// 111.1 MHz (1000 / 9) and 125 MHz
class P26X111Base     extends SophiaLakePenguin26FastBusXConfig(1000.0 / 9)
class P26X111Direct   extends SophiaLakePenguin26FastBusXConfig(1000.0 / 9, hub = "direct")
class P26X125Base     extends SophiaLakePenguin26FastBusXConfig(125)
class P26X125Direct   extends SophiaLakePenguin26FastBusXConfig(125, hub = "direct")

/** MIG path latency options (sifive.fpgashells.shell.xilinx.SophiaLakeMIGLatencyKey). */
class WithMIGLatency(streamReads: Boolean, noTLBuffer: Boolean, crossingSync: Int = 3) extends Config((site, here, up) => {
  case sifive.fpgashells.shell.xilinx.SophiaLakeMIGLatencyKey =>
    sifive.fpgashells.shell.xilinx.SophiaLakeMIGLatencyParams(streamReads, noTLBuffer, crossingSync)
})
// No coherence hub + streamed MIG reads (+ no TLBuffer before TLToAXI4)
class P26X100DirectStream      extends Config(new WithMIGLatency(true, false) ++ new P26X100Direct)
class P26X100DirectStreamNoBuf extends Config(new WithMIGLatency(true, true) ++ new P26X100Direct)
class P26X100Stream            extends Config(new WithMIGLatency(true, false) ++ new P26X100Base)
class P26X111DirectStream      extends Config(new WithMIGLatency(true, false) ++ new P26X111Direct)
// Wave 4: lowest-latency combinations at higher bus clocks (PLL VCO 1000: 125 = /8, 142.9 = /7)
class P26X125DirectStream      extends Config(new WithMIGLatency(true, false) ++ new P26X125Direct)
class P26X125DirectStreamNoBuf extends Config(new WithMIGLatency(true, true) ++ new P26X125Direct)
class P26X142Direct            extends SophiaLakePenguin26FastBusXConfig(1000.0 / 7, hub = "direct")
class P26X142DirectStream      extends Config(new WithMIGLatency(true, false) ++ new P26X142Direct)

/** TLBuffer on SBUS -> OBUS (the FPGA's TSI host -> chip direction; no memory traffic). At 125 MHz the
  * worst bus path ran from the fbus crossbar input buffer into the obus serial-TL out source-ID map.
  * Same connection as testchipip OffchipBusTopologyConnectionParams (address filter kept; this config
  * has no replication region), with a buffer in front. */
class WithBufferedSbusToObus extends Config((site, here, up) => {
  case TLNetworkTopologyLocated(InSubsystem) => up(TLNetworkTopologyLocated(InSubsystem)).map {
    case o: testchipip.soc.OffchipBusTopologyConnectionParams if o.replicationBase.isEmpty =>
      new TLBusWrapperTopology(instantiations = Nil, connections = List((o.location, testchipip.soc.OBUS,
        TLBusWrapperConnection(driveClockFromMaster = Some(true))(inject = { (q: Parameters) =>
          implicit val p: Parameters = q
          val filter = if (o.blockRange.isEmpty) TLTempNode() else TLFilter(TLFilter.mSubtract(o.blockRange))
          filter := TLBuffer()
        }))))
    case t => t
  }
})
class P26X125DirectStreamObuf extends Config(new WithBufferedSbusToObus ++ new P26X125DirectStream)
class P26X142DirectStreamObuf extends Config(new WithBufferedSbusToObus ++ new P26X142DirectStream)

/* ---- Pass 2 (2026-12-25 afternoon): see fpga-sweep/RESULTS-pass2.md ----
 * Base: x125directstreamnobuf (no hub, streamed MIG reads, no TLBuffer before TLToAXI4; TinyLlama
 * 2.0297 B) + the SBUS->OBUS buffer (TSI path only; it fixed the 125 MHz fbus->obus path). */

/** Serial-TL PHY flit queues (testchipip DecoupledSerialPhy: one Queue(flitBufferSz) per channel per
  * direction, between the link<->bus AsyncQueues and the TLSerdesser, in the bus clock domain).
  * 0 = no queue: removes one bus cycle on the request path and one on the response path. The
  * link-side AsyncQueues (8 phits per channel) and PuffinLink's receive queue still buffer; the
  * serial protocol, PHY and rx_lat are unchanged. */
class WithSerialTLFlitBuffer(entries: Int) extends Config((site, here, up) => {
  case SerialTLKey => up(SerialTLKey).map { s => s.phyParams match {
    case d: DecoupledInternalSyncSerialPhyParams => s.copy(phyParams = d.copy(flitBufferSz = entries))
    case _ => s
  }}
})

class P26Y125Base extends Config(new WithMIGLatency(true, true) ++ new WithBufferedSbusToObus ++
  new SophiaLakePenguin26FastBusXConfig(125, hub = "direct"))
/** + read-ahead line buffer (16 x 64 B lines, 2 lines ahead) on SBUS -> MBUS. */
class P26Y125Pf extends Config(new WithMIGLatency(true, true) ++ new WithBufferedSbusToObus ++
  new SophiaLakePenguin26FastBusXConfig(125, hub = "direct", prefetch = Some(LinePrefetchParams())))
/** + 2-flop MIG crossing + no serial-TL flit queues (no prefetch: the low-risk path cuts). */
class P26Y125Lean extends Config(new WithSerialTLFlitBuffer(0) ++ new WithMIGLatency(true, true, crossingSync = 2) ++
  new WithBufferedSbusToObus ++ new SophiaLakePenguin26FastBusXConfig(125, hub = "direct"))
/** Everything: prefetch + 2-flop MIG crossing + no flit queues. */
class P26Y125PfLean extends Config(new WithSerialTLFlitBuffer(0) ++ new WithMIGLatency(true, true, crossingSync = 2) ++
  new WithBufferedSbusToObus ++
  new SophiaLakePenguin26FastBusXConfig(125, hub = "direct", prefetch = Some(LinePrefetchParams())))
/** Timing fallback: everything at a 100 MHz bus. */
class P26Y100PfLean extends Config(new WithSerialTLFlitBuffer(0) ++ new WithMIGLatency(true, true, crossingSync = 2) ++
  new WithBufferedSbusToObus ++
  new SophiaLakePenguin26FastBusXConfig(100, hub = "direct", prefetch = Some(LinePrefetchParams())))

/* ---- Pass 3: TLLineCache (LineCache.scala) on the y125pflean2 base (lean trims: verified on silicon) ---- */
class WithLineCacheRegs extends Config((site, here, up) => {
  case testchipip.soc.SubsystemInjectorKey => up(testchipip.soc.SubsystemInjectorKey) + LineCacheRegsInjector
})
class P26Z125LC(lc: LineCacheParams) extends Config(new WithLineCacheRegs ++ new WithSerialTLFlitBuffer(0) ++
  new WithMIGLatency(true, true, crossingSync = 2) ++
  new WithBufferedSbusToObus ++ new SophiaLakePenguin26FastBusXConfig(125, hub = "direct", lineCache = Some(lc)))
// capacity sweep: line buffer only (fully associative, LUT RAM); runtime depth up to maxDepth, fills up to maxFills.
// These three names are the z125lc16/64/256 bitstreams: frozen pass-3a module (LineCacheV1.scala).
class WithLineCacheV1Regs extends Config((site, here, up) => {
  case testchipip.soc.SubsystemInjectorKey => up(testchipip.soc.SubsystemInjectorKey) + LineCacheV1RegsInjector
})
class P26Z125LCv1(lc: LineCacheV1Params) extends Config(new WithLineCacheV1Regs ++ new WithSerialTLFlitBuffer(0) ++
  new WithMIGLatency(true, true, crossingSync = 2) ++
  new WithBufferedSbusToObus ++ new SophiaLakePenguin26FastBusXConfig(125, hub = "direct", lineCacheV1 = Some(lc)))
class P26Z125LC16  extends P26Z125LCv1(LineCacheV1Params(nLines = 16,  maxDepth = 8,  maxFills = 12))
class P26Z125LC64  extends P26Z125LCv1(LineCacheV1Params(nLines = 64,  maxDepth = 15, maxFills = 12))
class P26Z125LC256 extends P26Z125LCv1(LineCacheV1Params(nLines = 256, maxDepth = 15, maxFills = 12))
// + BRAM L2 (direct-mapped, 64 B lines) for the chip CPU's 64 B refills
class P26Z125LC64L2_64K  extends P26Z125LC(LineCacheParams(nLines = 64, maxDepth = 15, maxFills = 12, l2Lines = 1024))
class P26Z125LC64L2_256K extends P26Z125LC(LineCacheParams(nLines = 64, maxDepth = 15, maxFills = 12, l2Lines = 4096))
class P26Z125LC64L2_512K extends P26Z125LC(LineCacheParams(nLines = 64, maxDepth = 15, maxFills = 12, l2Lines = 8192))
// pass 3b (registered counter events, registered fill path, counters 16-26, merge, syncData): LineCache.scala
class P26Z125LC16B   extends P26Z125LC(LineCacheParams(nLines = 16,  maxDepth = 8,  maxFills = 12))
class P26Z125LC64B   extends P26Z125LC(LineCacheParams(nLines = 64,  maxDepth = 15, maxFills = 12))
class P26Z125LC64M   extends P26Z125LC(LineCacheParams(nLines = 64,  maxDepth = 15, maxFills = 12, merge = true))
class P26Z125LC256SM extends P26Z125LC(LineCacheParams(nLines = 256, maxDepth = 15, maxFills = 12, merge = true, syncData = true))
class P26Z125LC64ML2_64K  extends P26Z125LC(LineCacheParams(nLines = 64, maxDepth = 15, maxFills = 12, merge = true, l2Lines = 1024))
class P26Z125LC64ML2_256K extends P26Z125LC(LineCacheParams(nLines = 64, maxDepth = 15, maxFills = 12, merge = true, l2Lines = 4096))
class P26Z125LC64ML2_512K extends P26Z125LC(LineCacheParams(nLines = 64, maxDepth = 15, maxFills = 12, merge = true, l2Lines = 8192))
// pass 3c: fast hit path (LineCacheFast.scala), y125pflean2 base, 16 lines like z125lc16
class WithLineCacheFastRegs extends Config((site, here, up) => {
  case testchipip.soc.SubsystemInjectorKey => up(testchipip.soc.SubsystemInjectorKey) + LineCacheFastRegsInjector
})
class P26Z125LF(lf: LineCacheFastParams) extends Config(new WithLineCacheFastRegs ++ new WithSerialTLFlitBuffer(0) ++
  new WithMIGLatency(true, true, crossingSync = 2) ++
  new WithBufferedSbusToObus ++ new SophiaLakePenguin26FastBusXConfig(125, hub = "direct", lineCacheFast = Some(lf)))
class P26Z125LF16  extends P26Z125LF(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12))
class P26Z125LF16F extends P26Z125LF(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12, fwdFlow = true))
// + a TLBuffer on the cbus -> register-node path (timing margin; register accesses only)
class P26Z125LF16B  extends P26Z125LF(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12, regBuffer = true))
class P26Z125LF16FB extends P26Z125LF(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12, fwdFlow = true, regBuffer = true))
// + serial-TL client TLBuffer removed (hit-path agent's PuffinSerialTL attachment, as in h125hita)
class P26Z125LF16FBS extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++
  new P26Z125LF16FB)
/** Same on the conservative c125pfq0 base (3-flop MIG crossing; flit queues removed). */
class P26Z125LFq(lf: LineCacheFastParams) extends Config(new WithLineCacheFastRegs ++ new WithSerialTLFlitBuffer(0) ++
  new WithMIGLatency(true, true) ++
  new WithBufferedSbusToObus ++ new SophiaLakePenguin26FastBusXConfig(125, hub = "direct", lineCacheFast = Some(lf)))
class P26Z125LF16FBSQ extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.none)) ++
  new P26Z125LFq(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12, fwdFlow = true, regBuffer = true)))
// serial-TL client: request buffer off, response buffer kept (the all-off variants miss on the cbus D ->
// serializer path: z125lf16fbs -0.053, z125lf16fbsq -0.107)
class P26Z125LF16FBSA extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.default)) ++
  new P26Z125LF16FB)
class P26Z125LF16FBSAQ extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.default)) ++
  new P26Z125LFq(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12, fwdFlow = true, regBuffer = true)))
// pass 4: z125lf16fbsa + CPU-miss attribution counters (cpuDiag: 16K-line histories in BRAM, counters 27-58)
class P26Z125LF16FBSAD extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.default)) ++
  new P26Z125LF(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12, fwdFlow = true, regBuffer = true, cpuDiag = true)))
class P26Z125LF16FBSAD2 extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(BufferParams.none, BufferParams.default)) ++
  new P26Z125LF(LineCacheFastParams(nLines = 16, maxDepth = 8, maxFills = 12, fwdFlow = true, regBuffer = true, cpuDiag = true, diagPipe = true)))
