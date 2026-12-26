package chipyard.fpga.sophialake

import scala.collection.mutable

import chisel3._
import chisel3.util._
import chisel3.experimental.dataview._

import org.chipsalliance.cde.config._
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.prci._
import freechips.rocketchip.resources.{MemoryDevice, SimpleDevice}
import freechips.rocketchip.subsystem._
import freechips.rocketchip.tilelink._
import freechips.rocketchip.util._

import testchipip.serdes._
import testchipip.soc.{SubsystemInjector, SubsystemInjectorKey}

import chipyard.iobinders._
import chipyard.iocell._

/* Project-local serial-TL attachment (campaign 2026-12-25, hit path).
 *
 * testchipip's CanHavePeripheryTLSerial (a generator, read-only here) hard-codes two latency
 * stages that every chip request pays, prefetch hits included:
 *   - a TLBuffer() between the serdesser's client node and the client bus (coupleFrom):
 *     one bus cycle (8 ns at 125 MHz) on A and one on D;
 *   - AsyncQueues with the default 3-flop synchronizers in DecoupledSerialPhy, between the link
 *     clock and the bus clock (one AsyncQueue per channel per direction).
 * This file builds the same attachment from the same testchipip building blocks (TLSerdesser,
 * TLProbeBlocker / TLSourceAdjuster / TLSourceCombiner / TLWidthWidget on the manager side,
 * FlitToPhit / PhitArbiter / PhitDemux / PhitToFlit in the PHY), as a SubsystemInjector, with
 * those two stages as knobs. With PuffinSerialTLOptions() (defaults) the hardware is the same as
 * testchipip's (testchipip's DecoupledSerialPhy itself is instantiated when phySync = 3).
 *
 * WithPuffinSerialTL moves the SerialTLKey entry into PuffinSerialTLKey (so testchipip builds
 * nothing) and adds the injector and an IOBinder that makes the same ChipTop ports (serial_tl_0_*
 * IO cells, SerialTLPort for the harness binders, clock group serial_tl_0_clock). Only the
 * DecoupledInternalSync PHY (the one PuffinLink uses) is supported; one link only.
 *
 * Why removing the client buffer is safe: TLBuffer is pure pipelining (no protocol function).
 * Its A side registered the path from the TLAFromBeat output into the sbus crossbar; its D side
 * registered the crossbar's D output into the TLDToBeat input queue (which is itself a 1-entry
 * pipe/flow queue). Without it the crossbar sees the serdesser directly, like any other master;
 * timing is the only risk and Vivado checks it.
 * Why 2-flop synchronizers are acceptable: same argument as the MIG crossing already in
 * y125pflean2 (SophiaLakeMIGLatencyParams.crossingSync = 2): Gray-coded pointers through 2 flops
 * at 125 / 200 MHz (XPM_CDC's minimum DEST_SYNC_FF is 2); the crossing stays an AsyncQueue with
 * the same clock-group constraints. Offered as a separate knob so it can be judged alone. */

case class PuffinSerialTLOptions(
  clientA: BufferParams = BufferParams.default,  // testchipip: TLBuffer() = default on A..E
  clientD: BufferParams = BufferParams.default,
  phySync: Int = 3)                                // AsyncQueue synchronizer depth in the PHY
{
  require(phySync >= 2)
}

case object PuffinSerialTLKey extends Field[Option[(SerialTLParams, PuffinSerialTLOptions)]](None)

/** What the IOBinder needs: the subsystem-level PHY IO, its params and the serdesser. */
case class PuffinSerialTLAttachment(io: ModuleValue[DecoupledInternalSyncPhitIO], params: SerialTLParams,
  serdesser: TLSerdesser)

object PuffinSerialTL {
  val tlChannels = 5
  private val attached = mutable.HashMap[BaseSubsystem, PuffinSerialTLAttachment]()
  def find(s: BaseSubsystem): Option[PuffinSerialTLAttachment] = attached.get(s)
  private[sophialake] def register(s: BaseSubsystem, a: PuffinSerialTLAttachment): Unit = attached(s) = a
}

/** The PHY's IO as a Record with explicit elements (this project compiles without the Chisel plugin). */
class PuffinSerialPhyIO(val channels: Int, val phyParams: SerialPhyParams) extends Record {
  val outer_clock = Input(Clock())
  val outer_reset = Input(Reset())
  val inner_clock = Input(Clock())
  val inner_reset = Input(Reset())
  val outer_ser = new DecoupledPhitIO(phyParams.phitWidth)
  val inner_ser = Flipped(Vec(channels, new DecoupledFlitIO(phyParams.flitWidth)))
  val elements = scala.collection.immutable.SeqMap("outer_clock" -> outer_clock, "outer_reset" -> outer_reset,
    "inner_clock" -> inner_clock, "inner_reset" -> inner_reset, "outer_ser" -> outer_ser, "inner_ser" -> inner_ser)
}

/** testchipip DecoupledSerialPhy with the AsyncQueue synchronizer depth as a parameter (the
  * structure and every other parameter are the same; flitBufferSz = 0 makes the flit queues
  * wires, as with testchipip's Queue(_, 0)). */
class PuffinDecoupledSerialPhy(channels: Int, phyParams: SerialPhyParams, sync: Int) extends RawModule {
  val io = IO(new PuffinSerialPhyIO(channels, phyParams)).suggestName("io")
  val aq = AsyncQueueParams(sync = sync)
  val out_phits = (0 until channels).map { i =>
    val out_async = Module(new AsyncQueue(new Phit(phyParams.phitWidth), aq)).suggestName(s"out_phits_out_async_$i")
    out_async.io.enq_clock := io.inner_clock
    out_async.io.enq_reset := io.inner_reset.asBool
    out_async.io.deq_clock := io.outer_clock
    out_async.io.deq_reset := io.outer_reset.asBool
    out_async.io.enq <> withClockAndReset(io.inner_clock, io.inner_reset) {
      FlitToPhit(Queue(io.inner_ser(i).out, phyParams.flitBufferSz), phyParams.phitWidth)
    }
    out_async.io.deq
  }
  val out_arb = withClockAndReset(io.outer_clock, io.outer_reset) {
    Module(new PhitArbiter(phyParams.phitWidth, phyParams.flitWidth, channels)).suggestName("out_arb")
  }
  out_arb.io.in <> out_phits
  io.outer_ser.out <> out_arb.io.out

  val in_phits = (0 until channels).map { i =>
    val in_async = Module(new AsyncQueue(new Phit(phyParams.phitWidth), aq)).suggestName(s"in_phits_in_async_$i")
    in_async.io.enq_clock := io.outer_clock
    in_async.io.enq_reset := io.outer_reset.asBool
    in_async.io.deq_clock := io.inner_clock
    in_async.io.deq_reset := io.inner_reset.asBool
    io.inner_ser(i).in <> withClockAndReset(io.inner_clock, io.inner_reset) {
      Queue(PhitToFlit(in_async.io.deq, phyParams.flitWidth), phyParams.flitBufferSz)
    }
    in_async.io.enq
  }
  val in_demux = withClockAndReset(io.outer_clock, io.outer_reset) {
    Module(new PhitDemux(phyParams.phitWidth, phyParams.flitWidth, channels)).suggestName("in_demux")
  }
  in_demux.io.in <> io.outer_ser.in
  in_demux.io.out <> in_phits

  when (io.outer_reset.asBool) {
    io.outer_ser.in.ready  := false.B
    io.outer_ser.out.valid := false.B
  }
}

case object PuffinSerialTLInjector extends SubsystemInjector((p, bs) => {
  p(PuffinSerialTLKey).foreach { case (params, opts) =>
    implicit val q: Parameters = p
    import bs.{locateTLBusWrapper, allClockGroupsNode}
    val sid = 0
    val name = s"serial_tl_$sid"
    val phyParams = params.phyParams match {
      case d: DecoupledInternalSyncSerialPhyParams => d
      case o => throw new Exception(s"PuffinSerialTL supports only DecoupledInternalSyncSerialPhyParams, not $o")
    }
    lazy val manager_bus = params.manager.map(m => locateTLBusWrapper(m.slaveWhere))
    lazy val client_bus = params.client.map(c => locateTLBusWrapper(c.masterWhere))
    // ---- port parameters: as testchipip CanHavePeripheryTLSerial ----
    val clientPortParams = params.client.map { c => TLMasterPortParameters.v1(
      clients = Seq.tabulate(1 << c.cacheIdBits){ i => TLMasterParameters.v1(
        name = s"serial_tl_${sid}_${i}",
        sourceId = IdRange(i << (c.totalIdBits - c.cacheIdBits), (i + 1) << (c.totalIdBits - c.cacheIdBits)),
        supportsProbe = if (c.supportsProbe) TransferSizes(client_bus.get.blockBytes, client_bus.get.blockBytes) else TransferSizes.none
      )}
    )}
    val managerPortParams = params.manager.map { m =>
      val memDevice = if (m.isMemoryDevice) new MemoryDevice else new SimpleDevice("lbwif-readwrite", Nil)
      val romDevice = new SimpleDevice("lbwif-readonly", Nil)
      val blockBytes = manager_bus.get.blockBytes
      TLSlavePortParameters.v1(
        managers = m.memParams.map { memParams => TLSlaveParameters.v1(
          address            = AddressSet.misaligned(memParams.address, memParams.size),
          resources          = memDevice.reg,
          regionType         = memParams.regionType,
          executable         = true,
          supportsGet        = TransferSizes(1, blockBytes),
          supportsPutFull    = TransferSizes(1, blockBytes),
          supportsPutPartial = TransferSizes(1, blockBytes)
        )} ++ m.romParams.map { romParams => TLSlaveParameters.v1(
          address            = List(AddressSet(romParams.address, romParams.size-1)),
          resources          = romDevice.reg,
          regionType         = RegionType.UNCACHED,
          executable         = true,
          supportsGet        = TransferSizes(1, blockBytes),
          fifoId             = Some(0)
        )} ++ m.cohParams.map { cohParams => TLSlaveParameters.v1(
          address            = AddressSet.misaligned(cohParams.address, cohParams.size),
          regionType         = RegionType.TRACKED,
          executable         = true,
          supportsAcquireT   = TransferSizes(1, blockBytes),
          supportsAcquireB   = TransferSizes(1, blockBytes),
          supportsGet        = TransferSizes(1, blockBytes),
          supportsPutFull    = TransferSizes(1, blockBytes),
          supportsPutPartial = TransferSizes(1, blockBytes)
        )},
        beatBytes = manager_bus.get.beatBytes,
        endSinkId = if (m.cohParams.isEmpty) 0 else (1 << m.sinkIdBits),
        minLatency = 1
      )
    }

    val serial_tl_domain = LazyModule(new ClockSinkDomain(name = Some(s"SerialTL$sid")))
    serial_tl_domain.clockNode := manager_bus.getOrElse(client_bus.get).fixedClockNode
    if (manager_bus.isDefined && client_bus.isDefined)
      require(manager_bus.get.dtsFrequency == client_bus.get.dtsFrequency, "serial-TL client and manager buses must share a frequency")

    val serdesser = serial_tl_domain { LazyModule(new TLSerdesser(
      flitWidth = phyParams.flitWidth,
      clientPortParams = clientPortParams,
      managerPortParams = managerPortParams,
      bundleParams = params.bundleParams,
      nameSuffix = Some(name)
    )) }
    serdesser.managerNode.foreach { managerNode =>
      val maxClients = 1 << params.manager.get.cacheIdBits
      val maxIdsPerClient = 1 << (params.manager.get.totalIdBits - params.manager.get.cacheIdBits)
      manager_bus.get.coupleTo(s"port_named_${name}_out") {
        (managerNode
          := TLProbeBlocker(p(CacheBlockBytes))
          := TLSourceAdjuster(maxClients, maxIdsPerClient)
          := TLSourceCombiner(maxIdsPerClient)
          := TLWidthWidget(manager_bus.get.beatBytes)
          := _)
      }
    }
    serdesser.clientNode.foreach { clientNode =>
      val noBuf = opts.clientA.isDefined == false && opts.clientD.isDefined == false
      client_bus.get.coupleFrom(s"port_named_${name}_in") { b =>
        if (noBuf) b := clientNode
        else b := TLBuffer(opts.clientA, opts.clientD) := clientNode
      }
    }

    val serial_tl_clock_node = serial_tl_domain {
      ClockSinkNode(Seq(ClockSinkParameters(take = Some(ClockParameters(phyParams.freqMHz)))))
    }
    serial_tl_clock_node := ClockGroup()(p, ValName(s"${name}_clock")) := allClockGroupsNode

    val inner_io = serial_tl_domain { InModuleBody {
      val inner_io = IO(new DecoupledInternalSyncPhitIO(phyParams.phitWidth)).suggestName(name)
      val outer_clock = serial_tl_clock_node.in.head._1.clock
      inner_io.clock_out := outer_clock
      val outer_reset = ResetCatchAndSync(outer_clock, serdesser.module.reset.asBool)
      if (opts.phySync == 3) {
        val phy = Module(new DecoupledSerialPhy(PuffinSerialTL.tlChannels, phyParams)).suggestName("phy")
        phy.io.outer_clock := outer_clock
        phy.io.outer_reset := outer_reset
        phy.io.inner_clock := serdesser.module.clock
        phy.io.inner_reset := serdesser.module.reset
        phy.io.outer_ser <> inner_io.viewAsSupertype(new DecoupledPhitIO(phyParams.phitWidth))
        phy.io.inner_ser <> serdesser.module.io.ser
      } else {
        val phy = Module(new PuffinDecoupledSerialPhy(PuffinSerialTL.tlChannels, phyParams, opts.phySync)).suggestName("phy")
        phy.io.outer_clock := outer_clock
        phy.io.outer_reset := outer_reset
        phy.io.inner_clock := serdesser.module.clock
        phy.io.inner_reset := serdesser.module.reset
        phy.io.outer_ser <> inner_io.viewAsSupertype(new DecoupledPhitIO(phyParams.phitWidth))
        phy.io.inner_ser <> serdesser.module.io.ser
      }
      inner_io
    }}
    val outer_io = InModuleBody {
      val outer_io = IO(new DecoupledInternalSyncPhitIO(phyParams.phitWidth)).suggestName(name)
      outer_io <> inner_io
      outer_io
    }
    PuffinSerialTL.register(bs, PuffinSerialTLAttachment(outer_io, params, serdesser))
  }
})

/** IO cells + SerialTLPort for the injected link (same port names as chipyard's WithSerialTLIOCells). */
class WithPuffinSerialTLIOCells extends ComposeIOBinder({
  (system: BaseSubsystem) => {
    PuffinSerialTL.find(system) match {
      case Some(a) =>
        val (port, cells) = IOCell.generateIOFromSignal(a.io.getWrappedValue, "serial_tl_0",
          system.p(IOCellKey), abstractResetAsAsync = true)
        (Seq(SerialTLPort(() => port, a.params, a.serdesser, 0)), cells)
      case None => (Nil, Nil)
    }
  }
})

/** Build the (single) serial-TL link with PuffinSerialTL instead of testchipip. Put it on top of a
  * config that sets SerialTLKey (it takes the value from below, flit-buffer setting included). */
class WithPuffinSerialTL(opts: PuffinSerialTLOptions = PuffinSerialTLOptions()) extends Config(
  new WithPuffinSerialTLIOCells ++
  new Config((site, here, up) => {
    case PuffinSerialTLKey =>
      val s = up(SerialTLKey)
      require(s.size == 1, "WithPuffinSerialTL: exactly one serial-TL link")
      Some((s.head, opts))
    case SerialTLKey => Nil
    case SubsystemInjectorKey => up(SubsystemInjectorKey) + PuffinSerialTLInjector
  }))
