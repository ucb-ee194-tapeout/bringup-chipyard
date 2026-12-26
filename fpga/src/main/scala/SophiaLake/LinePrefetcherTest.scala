package chipyard.fpga.sophialake

import chisel3._
import chisel3.util._
import chisel3.util.random.LFSR

import org.chipsalliance.cde.config._
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.tilelink._

/* Unit tests for TLLinePrefetcher (Verilator; see fpga-sweep/pftest/run.sh).
 * Every test checks read data with TLRAMModel (a shadow memory that knows which values a read may
 * legally return under concurrency) and TileLink protocol with the TLMonitors on both sides of the
 * prefetcher. The memory behind it is a TLRAM with random delays on A and D (TLDelayer), so fills,
 * writes and hits race in many orders. */

/** Random traffic: TLFuzzer (Gets, PutFull, PutPartial; sizes 1..64 B) over a small address range so
  * lines are reused and prefetched lines are hit, written and refilled all the time. */
class PfFuzz(txns: Int, range: Int, mk: Parameters => TLNode, delay: Double, inFlight: Int, reorder: Boolean = false)(implicit p: Parameters) extends LazyModule {
  def this(txns: Int, range: Int, pf: LinePrefetchParams, delay: Double, inFlight: Int)(implicit p: Parameters) =
    this(txns, range, (q: Parameters) => LazyModule(new TLLinePrefetcher(pf)(q))(ValName("pfm"), implicitly).node, delay, inFlight)
  val fuzz  = LazyModule(new TLFuzzer(txns, inFlight = inFlight, overrideAddress = Some(AddressSet(0x0, range - 1))))
  val model = LazyModule(new TLRAMModel("pf"))
  val ram   = LazyModule(new TLRAM(AddressSet(0x0, 0xffff), beatBytes = 8))
  ram.node := TLDelayer(delay) := TLFragmenter(8, 64) := TLReorderForTest(reorder) := TLDelayer(delay) := mk(p) := model.node := fuzz.node
  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    val finished = IO(Output(Bool())).suggestName("finished")
    finished := fuzz.module.io.finished
  }
}

/** The chip's pattern: two sequential streams of 32 B Gets (one request in flight per stream, the
  * next issued when the previous response arrives), plus a writer doing 32 B / 64 B / 8 B Puts into
  * the same windows (some just ahead of the streams, i.e. into prefetched lines) and occasional
  * 64 B Gets elsewhere (CPU refills). Read data is checked by TLRAMModel. */
class PfStreams(nGets: Int, mk: Parameters => TLNode, delay: Double, writeEvery: Int, reorder: Boolean = false, cpuEvery: Int = 97)(implicit p: Parameters) extends LazyModule {
  def this(nGets: Int, pf: LinePrefetchParams, delay: Double, writeEvery: Int)(implicit p: Parameters) =
    this(nGets, (q: Parameters) => LazyModule(new TLLinePrefetcher(pf)(q))(ValName("pfm"), implicitly).node, delay, writeEvery)
  val node = TLClientNode(Seq(TLMasterPortParameters.v1(Seq(TLMasterParameters.v1("streams", sourceId = IdRange(0, 4))))))
  val model = LazyModule(new TLRAMModel("pfs"))
  val ram   = LazyModule(new TLRAM(AddressSet(0x0, 0xffff), beatBytes = 8))
  ram.node := TLDelayer(delay) := TLFragmenter(8, 64) := TLReorderForTest(reorder) := TLDelayer(delay) := mk(p) := model.node := node
  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    val finished = IO(Output(Bool())).suggestName("finished")
    val (out, edge) = node.out(0)
    val lfsr = LFSR(16)
    val cycle = RegInit(0.U(32.W)); cycle := cycle + 1.U
    // streams 0 and 1: Get 32 B at base + 32 * i; 1 KB commands that start at a random 32 B offset
    val addr = RegInit(VecInit(0x0400.U(16.W), 0x8000.U(16.W)))
    val left = RegInit(VecInit(32.U(6.W), 32.U(6.W)))
    val busy = RegInit(VecInit(Seq.fill(4)(false.B)))
    val gets = RegInit(0.U(32.W))
    val done = gets >= nGets.U
    // source 2: writer; source 3: random 64 B Gets
    val wAddr = Cat(lfsr(0), lfsr(9, 6), 0.U(5.W)) + Mux(lfsr(0), addr(1), addr(0))
    val wSize = Mux(lfsr(12), 5.U, Mux(lfsr(13), 6.U, 3.U))
    val wAligned = (wAddr & ~(((1.U(16.W) << wSize)(15, 0)) - 1.U))(15, 0)
    val wantW = !busy(2) && (cycle % writeEvery.U === 0.U)
    val wantR = !busy(3) && (cycle % cpuEvery.U === 0.U)
    val wantS = VecInit((0 until 2).map(s => !busy(s) && !done))
    // one A message at a time (multi-beat Puts): simple sequencer
    val putBeats = RegInit(0.U(4.W)); val putAddr = Reg(UInt(16.W)); val putSize = Reg(UInt(3.W))
    val sel = Wire(UInt(2.W))
    sel := Mux(wantS(0), 0.U, Mux(wantS(1), 1.U, Mux(wantR, 3.U, 2.U)))
    val anyWant = wantS.asUInt.orR || wantR || wantW
    val (_, getA) = edge.Get(sel, Mux(sel === 3.U, Cat(lfsr(15, 10), 0.U(6.W)), addr(sel(0))), Mux(sel === 3.U, 6.U, 5.U))
    val putData = Cat(lfsr, cycle(15, 0), lfsr, cycle(15, 0))
    val (_, putA) = edge.Put(2.U, putAddr, putSize, putData)
    val (_, firstPutA) = edge.Put(2.U, wAligned, wSize, putData)
    out.a.valid := putBeats =/= 0.U || anyWant
    out.a.bits := Mux(putBeats =/= 0.U, putA, Mux(sel === 2.U, firstPutA, getA))
    when (out.a.fire) {
      when (putBeats =/= 0.U) {
        putBeats := putBeats - 1.U
      }.elsewhen (sel === 2.U) {
        busy(2) := true.B
        val beats = Mux(wSize > 3.U, (1.U << (wSize - 3.U)) - 1.U, 0.U)
        putBeats := beats; putAddr := wAligned; putSize := wSize
      }.otherwise {
        busy(sel) := true.B
        when (sel < 2.U) {
          gets := gets + 1.U
          left(sel(0)) := left(sel(0)) - 1.U
          addr(sel(0)) := Mux(left(sel(0)) === 1.U,
            Mux(lfsr(3), addr(sel(0)) + 32.U, Cat(lfsr(15, 11), sel(0), lfsr(8, 6), 0.U(5.W))),  // continue or jump
            addr(sel(0)) + 32.U)
          when (left(sel(0)) === 1.U) { left(sel(0)) := 32.U }
        }
      }
    }
    out.d.ready := true.B
    when (out.d.fire && edge.last(out.d)) { busy(out.d.bits.source) := false.B }
    // latency of each stream Get: A accepted -> first D beat (printed for the latency comparison)
    val aT = Reg(Vec(4, UInt(32.W)))
    when (out.a.fire && putBeats === 0.U && sel =/= 2.U) { aT(sel) := cycle }
    when (out.d.fire && edge.first(out.d) && out.d.bits.source < 2.U) { printf("LAT %d\n", cycle - aT(out.d.bits.source)) }
    finished := done && !busy.asUInt.orR
  }
}

/** AXI-like downstream for tests: Gets and Puts wait in separate queues and leave in random order, so a
  * Get can overtake an earlier Put (as the MIG's read and write channels may). Responses unchanged. */
class TLReorderForTest(implicit p: Parameters) extends LazyModule {
  val node = TLAdapterNode()
  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    val (in, edgeIn) = node.in(0)
    val (out, _) = node.out(0)
    val isGet = in.a.bits.opcode === TLMessages.Get
    val getQ = Module(new Queue(chiselTypeOf(in.a.bits), 4))
    val putQ = Module(new Queue(chiselTypeOf(in.a.bits), 32))
    getQ.io.enq.valid := in.a.valid && isGet
    putQ.io.enq.valid := in.a.valid && !isGet
    getQ.io.enq.bits := in.a.bits
    putQ.io.enq.bits := in.a.bits
    in.a.ready := Mux(isGet, getQ.io.enq.ready, putQ.io.enq.ready)
    val lfsr = chisel3.util.random.LFSR(16)
    val putMid = RegInit(false.B)
    // hold Puts back most of the time so Gets pass them
    val takePut = putMid || (putQ.io.deq.valid && (!getQ.io.deq.valid || lfsr(3, 0) === 0.U) && lfsr(5, 4) === 0.U)
    out.a.valid := Mux(takePut, putQ.io.deq.valid, getQ.io.deq.valid)
    out.a.bits  := Mux(takePut, putQ.io.deq.bits, getQ.io.deq.bits)
    putQ.io.deq.ready := out.a.ready && takePut
    getQ.io.deq.ready := out.a.ready && !takePut
    val putLast = edgeIn.last(putQ.io.deq)
    when (putQ.io.deq.fire) { putMid := !putLast }
    in.d <> out.d
    in.b.valid := false.B; in.c.ready := true.B; in.e.ready := true.B
    out.b.ready := true.B; out.c.valid := false.B; out.e.valid := false.B
  }
}
object TLReorderForTest {
  def apply(on: Boolean)(implicit p: Parameters): TLNode = if (on) LazyModule(new TLReorderForTest).node else TLTempNode()
}

class PfTestTop(which: String) extends Module {
  val finished = IO(Output(Bool())).suggestName("finished")
  implicit val p: Parameters = Parameters.empty
  val base = LinePrefetchParams(simPrint = true)
  val lcb = LineCacheParams(nLines = 16, regBase = None, simPrint = true)
  val lfb = LineCacheFastParams(nLines = 16, regBase = None, simPrint = true)
  def lcf(c: LineCacheFastParams): Parameters => TLNode = (q: Parameters) => LazyModule(new TLLineCacheFast(c)(q))(ValName("lcf"), implicitly).node
  def lc(c: LineCacheParams): Parameters => TLNode = (q: Parameters) => LazyModule(new TLLineCache(c)(q))(ValName("lcm"), implicitly).node
  finished := (which match {
    case "fuzz1k"   => Module(LazyModule(new PfFuzz(20000, 1024, base, 0.3, 8)).module).finished
    case "fuzz4k"   => Module(LazyModule(new PfFuzz(20000, 4096, base.copy(nLines = 8, depth = 3), 0.1, 16)).module).finished
    case "fuzz1kfast" => Module(LazyModule(new PfFuzz(20000, 1024, base.copy(maxFills = 1), 0.0, 4)).module).finished
    case "streams"  => Module(LazyModule(new PfStreams(6000, base, 0.2, 401)).module).finished
    case "streamsw" => Module(LazyModule(new PfStreams(6000, base, 0.3, 37)).module).finished
    // pass 3: TLLineCache (write table, runtime controls, optional L2), AXI-like reordering downstream
    case "lcstreamsnoro" => Module(LazyModule(new PfStreams(8000, lc(lcb), 0.2, 401)).module).finished
    case "pfstreamsro" => Module(LazyModule(new PfStreams(8000, (q: Parameters) => LazyModule(new TLLinePrefetcher(base)(q))(ValName("pfm"), implicitly).node, 0.2, 401, reorder = true)).module).finished
    case "lcfuzz"    => Module(LazyModule(new PfFuzz(30000, 1024, lc(lcb), 0.3, 8, reorder = true)).module).finished
    case "lcfuzztog" => Module(LazyModule(new PfFuzz(30000, 2048, lc(lcb.copy(testToggle = true)), 0.2, 16, reorder = true)).module).finished
    case "lcstreams" => Module(LazyModule(new PfStreams(8000, lc(lcb), 0.2, 401, reorder = true)).module).finished
    case "lcstreamsw" => Module(LazyModule(new PfStreams(8000, lc(lcb), 0.3, 37, reorder = true)).module).finished
    case "lcl2fuzz"  => Module(LazyModule(new PfFuzz(30000, 8192, lc(lcb.copy(nLines = 8, l2Lines = 32, testToggle = true)), 0.2, 16, reorder = true)).module).finished
    case "lcmerge"   => Module(LazyModule(new PfStreams(8000, lc(lcb.copy(merge = true)), 0.2, 401, reorder = true)).module).finished
    case "lcmergew"  => Module(LazyModule(new PfStreams(8000, lc(lcb.copy(merge = true, mergeSlots = 2)), 0.3, 37, reorder = true, cpuEvery = 11)).module).finished
    case "lcmergefuzz" => Module(LazyModule(new PfFuzz(30000, 1024, lc(lcb.copy(merge = true, testToggle = true)), 0.3, 16, reorder = true)).module).finished
    case "lcmergetiny" => Module(LazyModule(new PfFuzz(30000, 512, lc(lcb.copy(nLines = 2, merge = true, maxDepth = 1, defaultDepth = 1)), 0.0, 16)).module).finished
    case "lcsync"    => Module(LazyModule(new PfStreams(8000, lc(lcb.copy(nLines = 64, syncData = true, merge = true)), 0.2, 53, reorder = true)).module).finished
    case "lcsyncfuzz" => Module(LazyModule(new PfFuzz(30000, 2048, lc(lcb.copy(nLines = 32, syncData = true, merge = true, testToggle = true)), 0.2, 16, reorder = true)).module).finished
    case "lff"       => Module(LazyModule(new PfFuzz(30000, 1024, lcf(lfb), 0.3, 8, reorder = true)).module).finished
    case "lfftog"    => Module(LazyModule(new PfFuzz(30000, 2048, lcf(lfb.copy(testToggle = true, fwdFlow = true)), 0.2, 16, reorder = true)).module).finished
    case "lfs"       => Module(LazyModule(new PfStreams(8000, lcf(lfb), 0.2, 401)).module).finished
    case "lfsw"      => Module(LazyModule(new PfStreams(8000, lcf(lfb.copy(fwdFlow = true)), 0.3, 37, reorder = true, cpuEvery = 11)).module).finished
    case "lffast"    => Module(LazyModule(new PfFuzz(30000, 512, lcf(lfb.copy(nLines = 4, fwdFlow = true)), 0.0, 16)).module).finished
    case "lfdiag"    => Module(LazyModule(new PfStreams(8000, lcf(lfb.copy(cpuDiag = true, diagEntries = 256)), 0.2, 23, cpuEvery = 5)).module).finished
    case "lfdiagro"  => Module(LazyModule(new PfStreams(8000, lcf(lfb.copy(cpuDiag = true, diagEntries = 256, testToggle = true)), 0.3, 31, reorder = true, cpuEvery = 7)).module).finished
    case "lfl2fuzz"  => Module(LazyModule(new PfFuzz(30000, 8192, lcf(lfb.copy(nLines = 8, l2Lines = 32, testToggle = true, fwdFlow = true)), 0.2, 16, reorder = true)).module).finished
    case "lfl2cpu"   => Module(LazyModule(new PfStreams(8000, lcf(lfb.copy(l2Lines = 64, fwdFlow = true)), 0.2, 53, reorder = true, cpuEvery = 7)).module).finished
    case "lfl2cpuw"  => Module(LazyModule(new PfStreams(8000, lcf(lfb.copy(l2Lines = 64, cpuDiag = true, diagEntries = 256)), 0.3, 13, reorder = true, cpuEvery = 5)).module).finished
    case "lfl2fast"  => Module(LazyModule(new PfFuzz(30000, 4096, lcf(lfb.copy(nLines = 4, l2Lines = 16, fwdFlow = true)), 0.0, 16)).module).finished
    case "lfdiagp"   => Module(LazyModule(new PfStreams(8000, lcf(lfb.copy(cpuDiag = true, diagEntries = 256, diagPipe = true)), 0.2, 23, cpuEvery = 5)).module).finished
    case "lfdiagpro" => Module(LazyModule(new PfStreams(8000, lcf(lfb.copy(cpuDiag = true, diagEntries = 256, diagPipe = true, testToggle = true)), 0.3, 31, reorder = true, cpuEvery = 7)).module).finished
    case "lcl2merge" => Module(LazyModule(new PfFuzz(30000, 8192, lc(lcb.copy(nLines = 8, l2Lines = 32, merge = true, testToggle = true)), 0.2, 16, reorder = true)).module).finished
    case "lcl2cpu"   => Module(LazyModule(new PfStreams(8000, lc(lcb.copy(nLines = 16, l2Lines = 64)), 0.2, 53, reorder = true, cpuEvery = 7)).module).finished
  })
}

object PfTestMain extends App {
  val which = args(0)
  _root_.circt.stage.ChiselStage.emitSystemVerilogFile(new PfTestTop(which),
    Array("--target-dir", args(1)), Array("-disable-all-randomization", "-strip-debug-info"))
}
