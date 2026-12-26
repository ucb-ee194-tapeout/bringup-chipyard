package chipyard.fpga.sophialake

import chisel3._
import chisel3.util._

import org.chipsalliance.cde.config._
import freechips.rocketchip.util.UIntToOH1
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.resources.SimpleDevice
import freechips.rocketchip.regmapper._
import freechips.rocketchip.subsystem._
import freechips.rocketchip.tilelink._
import testchipip.soc.{SubsystemInjector, SubsystemInjectorKey}

/* Pass 3c (2026-12-25 night): TLLineCacheFast = TLLineCache (pass 3b) with a short hit path, for the
 * y125pflean2 base. Differences from TLLineCache:
 *  - it is meant to sit directly behind the SBUS crossbar (no TLBuffer A stage in front: its input
 *    register S is the only request register; tags are compared when S captures the request);
 *  - on a hit, the first D beat leaves from S in the cycle after capture (registered decision + LUT RAM
 *    read, no separate engine cycle); the remaining beats of a 64 B hit come from the engine;
 *  - hits have priority over downstream responses in the D arbiter (so no ready depends on the
 *    downstream D channel); fwdFlow = the forward queue passes a miss through in the same cycle;
 *  - no L2, no merging, no syncData (the z125lc16 silicon sweep: 95.7 % hits, misses bound the rest).
 * Registers and counters are those of TLLineCache (L2 / merge counters read 0).
 *
 * Pass 3 (2026-12-25 evening): TLLineCache = the pass-2 read-ahead line buffer (TLLinePrefetcher,
 * left unchanged so the y-builds stay reproducible) plus
 *  1. a register block on the cbus (same clock group as the sbus: no clock crossing), reachable from
 *     the SPI-TSI host: enable / self-fill / L2 enable, read-ahead depth, fill limit, snapshot counters;
 *  2. address-filtered write blocking: a fill waits only for outstanding writes to its own line
 *     (table of in-flight write lines, one entry per write; a write waits for a free entry);
 *  3. optional direct-mapped L2 of 64 B lines in BRAM for the chip CPU's 64 B refills (the chip has
 *     no L2): lines are installed by a background copy engine from complete line-buffer lines that
 *     came from 64 B misses (or served 64 B hits); writes invalidate the L2 index;
 *  4. more lines / fills in flight / runtime depth for ~4 concurrent streams.
 *
 * Register map (base regBase, default 0x2_0000_1000, 4 KiB, 32-bit registers):
 *   0x000 ro  id 0x4C434143 ("LCAC")
 *   0x004 rw  ctrl: bit 0 enable (0 = bypass: no hits, no fills; writes still invalidate, so
 *             re-enabling is safe), bit 1 self-fill (fetch the rest of a line after a miss smaller
 *             than a line, and the whole line after a 64 B miss when the L2 is present), bit 2 L2
 *             enable (hits and installs), bit 3 merge (builds with merge: a Get to a line being
 *             filled waits for that fill instead of going to DRAM)
 *   0x008 rw  read-ahead depth in lines (0 .. maxDepth; larger values act as maxDepth)
 *   0x00C rw  fills in flight limit (1 .. maxFills; 0 acts as 1)
 *   0x010 ro  info: [7:0] lines, [11:8] maxDepth, [19:12] maxFills, [23:20] log2(line bytes),
 *             [31:24] log2(L2 lines) (0: no L2)
 *   0x018 wo  any write: snapshot all counters (free-running 32 bit, cleared by reset only)
 *   0x100 + 4 * i  ro  snapshot of counter i (LineCache.counterNames order)
 *
 * Correctness rules (TileLink: a Get must observe every write acknowledged before it was issued):
 *   - all DRAM traffic passes here; writes are forwarded unchanged and acknowledged by DRAM;
 *   - a write invalidates the line-buffer line it overlaps (a pending fill is poisoned and dropped at
 *     completion) and the L2 index of its line, when it leaves the input stage, before forwarding;
 *   - a fill is not issued while a write to the same line is outstanding (accepted, AccessAck not yet
 *     seen) or in the input stage; a write that arrives after a fill was issued poisons it;
 *   - hits only from complete, unpoisoned lines; lines being read out are not reallocated;
 *   - the L2 copy invalidates the index first, waits until no lookup / L2 read can be in flight, writes
 *     the data, and marks it valid only if the source line was not written meanwhile.
 */
case class LineCacheFastParams(
  fwdFlow: Boolean = false,  // miss: forward queue passes the request through in the same cycle
  regBuffer: Boolean = false, // TLBuffer between the cbus and the register node (placement: the node sits by the SBUS->MBUS path)
  cpuDiag: Boolean = false,   // pass 4: CPU-miss attribution counters (history tables in BRAM; no effect on traffic)
  diagEntries: Int = 16384,   // history table entries (64 B lines, direct-mapped)
  diagPipe: Boolean = false,  // two more register stages on the classification (BRAM cascade timing)
  nLines: Int = 32,
  lineBytes: Int = 64,
  maxDepth: Int = 4,
  defaultDepth: Int = 2,
  maxFills: Int = 8,
  defaultFills: Int = 4,
  wantDepth: Int = 8,
  nWrites: Int = 8,          // outstanding writes tracked by line
  l2Lines: Int = 0,          // 0: no L2; else direct-mapped L2 lines (64 B each) in BRAM
  regBase: Option[BigInt] = Some(BigInt("200001000", 16)),
  regBeatBytes: Int = 8,
  defaultEnable: Boolean = true,
  merge: Boolean = false,    // a Get to a line being filled waits for the fill (ctrl bit 3)
  syncData: Boolean = false, // line data in synchronous RAM (BRAM-able; large nLines): hits +1 cycle; no L2
  mergeSlots: Int = 8,
  testToggle: Boolean = false,  // unit tests without registers: random enable / depth / fills changes
  simPrint: Boolean = false)

object LineCacheFast {
  val counterNames = Seq("cycles", "getHitLine", "getHitL2", "getMiss", "getMissPending", "fillsIssued",
    "fillsUsed", "fillsWasted", "writes", "writeInval", "fillBlockedWriteCycles", "fillBlockedLimitCycles",
    "wantDrops", "l2Installs", "writeStallCycles", "l2InstallAborts",
    // appended (pass 3b): hits on self-filled lines (the other part of a demand-missed line) vs read-ahead
    // lines; demand hits/misses by size (32 B Atlas DMA vs 64 B CPU); bytes of Gets sent to DRAM (demand +
    // fill); first-use latency of filled lines (sum of cycles from fill completion to first hit, 16-bit
    // per line; divide by fillsUsed); cycles a demand request waited downstream behind a fill; merges.
    "hitSelfLine", "hitReadAhead", "hit32", "hit64", "miss32", "miss64", "dramGetBytes",
    "firstUseLatSum", "demandBehindFillCycles", "mergedGets", "mergeReissues")
  /** cpuDiag builds append these after counter 26 (0x100 + 4 * (27 + i)). A "CPU Get" is a 64 B Get. Each 64 B Get
    * looks up (and then updates) a direct-mapped history of the last 64 B access per line (sequence number =
    * count of 64 B Gets); every write records the 64 B-Get count at the time in a second history. A 64 B miss is
    * classified as: cold (in neither history), writtenNoRead (written, never read by a 64 B Get within the
    * window: e.g. data produced by DMA), invalidated (read before, then written), or reuse with distance d
    * (64 B Gets since its last 64 B access, an upper bound of the LRU stack distance: an ideal CPU-only cache of
    * N lines hits if d < N). Then Gets by size and source group (source[7:5]; sources >= 256: other), and writes
    * by size. */
  val diagNames = Seq("get64", "miss64d", "missCold", "missWrittenNoRead", "missInvalidated",
    "missReuseLt16", "missReuseLt64", "missReuseLt256", "missReuseLt1k", "missReuseLt4k", "missReuseLt16k", "missReuseFar") ++
    (0 until 8).map(g => s"get32src$g") ++ (0 until 8).map(g => s"get64src$g") ++
    Seq("getOtherSizeOrSrc", "writes32", "writes64", "writesOther")
}

class TLLineCacheFast(val params: LineCacheFastParams)(implicit p: Parameters) extends LazyModule {
  require(!params.merge && !params.syncData, "TLLineCacheFast: no merge / syncData")
  require(isPow2(params.nLines) && params.nLines >= 2 && isPow2(params.lineBytes))
  require(params.maxDepth >= 1 && params.maxFills >= 1 && params.defaultDepth <= params.maxDepth)
  require(params.l2Lines == 0 || isPow2(params.l2Lines))

  val node = TLAdapterNode(
    clientFn = { cp =>
      cp.v1copy(clients = cp.clients :+ TLMasterParameters.v1(
        name = "line-cache-fill",
        sourceId = IdRange(cp.endSourceId, cp.endSourceId + params.nLines)))
    },
    managerFn = { mp => mp.v1copy(managers = mp.managers.map(_.v1copy(fifoId = None))) })

  val regNode = params.regBase.map { b =>
    TLRegisterNode(address = Seq(AddressSet(b, 0xfff)), device = new SimpleDevice("line-cache", Seq("ucb-bar,line-cache")),
      beatBytes = params.regBeatBytes)
  }

  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    val (in, edgeIn) = node.in(0)
    val (out, edgeOut) = node.out(0)
    require(node.in.size == 1)
    val mp = edgeOut.manager
    require(!mp.anySupportAcquireB && !mp.anySupportArithmetic && !mp.anySupportLogical && !mp.anySupportHint,
      "TLLineCache: the memory must support only Get and Put")
    require(edgeIn.bundle.echoFields.isEmpty, "TLLineCache: echo fields are not supported")
    val beatBytes = mp.beatBytes
    require(params.lineBytes >= beatBytes)
    require(mp.maxTransfer <= params.lineBytes, "every Get must fit in one line")
    val lgBeat = log2Ceil(beatBytes)
    val lgLine = log2Ceil(params.lineBytes)
    val bpl = params.lineBytes / beatBytes
    val n = params.nLines
    val lgN = log2Ceil(n)
    val nUp = edgeIn.client.endSourceId
    val tagBits = edgeOut.bundle.addressBits - lgLine
    def idx(line: UInt, beat: UInt): UInt = if (bpl > 1) Cat(line, beat(log2Ceil(bpl) - 1, 0)) else line
    val beatW = log2Ceil(bpl).max(1)
    val hasL2 = params.l2Lines > 0
    val l2IdxBits = if (hasL2) log2Ceil(params.l2Lines) else 1
    val l2TagBits = tagBits - l2IdxBits
    def l2Idx(line: UInt): UInt = line(l2IdxBits - 1, 0)
    def l2Tag(line: UInt): UInt = line(tagBits - 1, l2IdxBits)

    in.b.valid  := false.B
    in.c.ready  := true.B
    in.e.ready  := true.B
    out.b.ready := true.B
    out.c.valid := false.B
    out.e.valid := false.B

    // ---- control ----
    val ctrlEnable = RegInit(params.defaultEnable.B)
    val ctrlSelf   = RegInit(true.B)
    val ctrlL2     = RegInit(hasL2.B)
    val ctrlMerge  = RegInit(params.merge.B)
    val depthReg   = RegInit(params.defaultDepth.U(4.W))
    val fillsReg   = RegInit(params.defaultFills.U(8.W))
    if (params.testToggle) {
      val lfsr = chisel3.util.random.LFSR(16)
      val t = RegInit(0.U(12.W)); t := t + 1.U
      when (t === 0.U) {
        ctrlEnable := lfsr(0) || lfsr(1)       // mostly on
        ctrlSelf   := lfsr(2) || lfsr(3)
        ctrlL2     := lfsr(4) || lfsr(5)
        ctrlMerge  := lfsr(14) || lfsr(15)
        depthReg   := lfsr(9, 6)
        fillsReg   := lfsr(13, 10)
      }
    }
    val enable  = ctrlEnable
    val depth   = Mux(depthReg > params.maxDepth.U, params.maxDepth.U, depthReg)
    val fillLim = Mux(fillsReg === 0.U, 1.U, Mux(fillsReg > params.maxFills.U, params.maxFills.U, fillsReg))
    val l2On    = enable && ctrlL2
    val mergeOn = enable && ctrlMerge && params.merge.B

    // ---- line state ----
    val tag     = Reg(Vec(n, UInt(tagBits.W)))
    val valid   = RegInit(VecInit(Seq.fill(n)(false.B)))   // complete and coherent
    val pending = RegInit(VecInit(Seq.fill(n)(false.B)))   // fill issued, response not complete
    val poison  = RegInit(VecInit(Seq.fill(n)(false.B)))   // written while pending: drop at completion
    val used    = RegInit(VecInit(Seq.fill(n)(false.B)))   // served a hit (counters)
    val toL2    = RegInit(VecInit(Seq.fill(n)(false.B)))   // install in the L2 when complete
    val selfL   = Reg(Vec(n, Bool()))                      // filled as the rest of a demand-missed line
    val doneAt  = Reg(Vec(n, UInt(16.W)))                  // fill completion time (counters)
    val now16   = RegInit(0.U(16.W)); now16 := now16 + 1.U
    require(!(params.syncData && params.l2Lines > 0), "syncData needs the async line-data read of the L2 copy engine")
    val dataA   = if (params.syncData) None else Some(Mem(n * bpl, UInt((beatBytes * 8).W)))
    val dataS   = if (params.syncData) Some(SyncReadMem(n * bpl, UInt((beatBytes * 8).W))) else None
    def dataWrite(a: UInt, d: UInt): Unit = { dataA.foreach(_.write(a, d)); dataS.foreach(_.write(a, d)) }
    def dataAsync(a: UInt): UInt = dataA.get(a)
    val fillsOut = RegInit(0.U(log2Ceil(params.maxFills + 1).W))

    // ---- outstanding writes, by line ----
    val wValid = RegInit(VecInit(Seq.fill(params.nWrites)(false.B)))
    val wLine  = Reg(Vec(params.nWrites, UInt(tagBits.W)))
    val wSrc   = Reg(Vec(params.nWrites, UInt(edgeIn.bundle.sourceBits.W)))
    val wFree  = ~wValid.asUInt
    val wHaveFree = wFree.orR

    // ---- input stage S ----
    val sValid = RegInit(false.B)
    val sFresh = RegInit(false.B)                 // first cycle in S: the L2 lookup result is on the BRAM output
    val sBits  = Reg(chiselTypeOf(in.a.bits))
    val sEq    = Reg(Vec(n, Bool()))
    val inLine = (in.a.bits.address >> lgLine)(tagBits - 1, 0)
    val sLine  = (sBits.address >> lgLine)(tagBits - 1, 0)
    val sIsGet = sBits.opcode === TLMessages.Get
    val sMatch = VecInit((0 until n).map(i => sEq(i) && (valid(i) || pending(i))))
    val sPend  = VecInit((0 until n).map(i => sEq(i) && pending(i)))
    val sPendOK = VecInit((0 until n).map(i => sEq(i) && pending(i) && !poison(i)))
    val sHit   = VecInit((0 until n).map(i => sEq(i) && valid(i)))
    val sHitAny = sHit.asUInt.orR && enable
    val sToHit = sIsGet && sHitAny

    // L2 lookup: tag/valid read at capture, compared in the first S cycle and registered
    val l2Checked = RegInit(false.B)
    val l2HitR    = RegInit(false.B)
    val tagv = if (hasL2) Some(SyncReadMem(params.l2Lines, UInt((l2TagBits + 1).W))) else None
    val l2Rd = tagv.map(_.read(l2Idx(inLine), in.a.fire)).getOrElse(0.U)
    val l2HitNow = (if (hasL2) l2Rd(0) && (l2Rd >> 1) === l2Tag(sLine) else false.B)

    // engines
    val engBusy   = RegInit(false.B)
    val engLine   = Reg(UInt(lgN.W))
    val engBeat   = Reg(UInt(beatW.W))
    val engLeft   = Reg(UInt(beatW.W))
    val engSource = Reg(UInt(edgeIn.bundle.sourceBits.W))
    val engSize   = Reg(UInt(edgeIn.bundle.sizeBits.W))
    val engStart = WireDefault(false.B)
    val engStartAddr = WireDefault(0.U(log2Ceil(n * bpl).max(1).W))
    val l2Busy    = RegInit(false.B)
    val l2EIdx    = Reg(UInt(l2IdxBits.W))
    val l2Beat    = Reg(UInt(beatW.W))
    val l2Left    = Reg(UInt(beatW.W))
    val l2Source  = Reg(UInt(edgeIn.bundle.sourceBits.W))
    val l2Size    = Reg(UInt(edgeIn.bundle.sizeBits.W))
    val l2Ready   = RegInit(!hasL2.B)             // L2 tags cleared after reset

    val fwd = Module(new Queue(chiselTypeOf(in.a.bits), 2, flow = params.fwdFlow))
    // merge waiters (declared early: re-issues share the forward queue with S)
    val M = params.mergeSlots
    val wtValid   = RegInit(VecInit(Seq.fill(M)(false.B)))
    val wtReady   = RegInit(VecInit(Seq.fill(M)(false.B)))   // fill completed: serve from the line
    val wtReissue = RegInit(VecInit(Seq.fill(M)(false.B)))   // fill poisoned / failed: send to DRAM
    val wtLine    = Reg(Vec(M, UInt(lgN.W)))
    val wtBits    = Reg(Vec(M, chiselTypeOf(in.a.bits)))
    val wtFree    = ~wtValid.asUInt
    val reissueVec = VecInit((0 until M).map(j => wtValid(j) && wtReissue(j)))
    val reissueIdx = PriorityEncoder(reissueVec.asUInt)
    val sMidPut   = RegInit(false.B)
    val reissueSel = params.merge.B && reissueVec.asUInt.orR && !sMidPut
    val fwdSFire  = fwd.io.enq.fire && !reissueSel
    val (sFirst, sLast, _) = edgeIn.firstlast(sBits, fwdSFire)
    when (fwdSFire) { sMidPut := !sLast }
    // L2 decision for a Get that missed the line buffer: wait one cycle for the lookup
    // pass 4 (L2 builds only): the L2 serves 64 B Gets (the chip CPU); 32 B Gets (Atlas DMA) never wait for it
    val l2Wait   = if (hasL2) sIsGet && sBits.size === lgLine.U && !sToHit && l2On && l2Ready && !l2Checked
                   else hasL2.B && sIsGet && !sToHit && l2On && l2Ready && !l2Checked
    val sToL2    = if (hasL2) sIsGet && sBits.size === lgLine.U && !sToHit && l2On && l2Ready && l2Checked && l2HitR
                   else hasL2.B && sIsGet && !sToHit && l2On && l2Ready && l2Checked && l2HitR
    val wNeed    = !sIsGet && sFirst && !wHaveFree     // a write needs a write-table entry
    val sToMerge = params.merge.B && sIsGet && !sToHit && !sToL2 && !l2Wait && mergeOn && sPendOK.asUInt.orR
    val drainMerge = sValid && sToMerge && wtFree.orR
    val sFwdValid = sValid && !sToHit && !sToL2 && !l2Wait && !wNeed && !sToMerge
    fwd.io.enq.valid := Mux(reissueSel, true.B, sFwdValid)
    fwd.io.enq.bits  := Mux(reissueSel, wtBits(reissueIdx), sBits)
    // a waiter whose fill was poisoned leaves for DRAM
    for (j <- 0 until M) when (reissueSel && fwd.io.enq.ready && reissueIdx === j.U) { wtValid(j) := false.B; wtReissue(j) := false.B }
    // ready waiters are served by the line engine before new S hits
    val readyVec  = VecInit((0 until M).map(j => wtValid(j) && wtReady(j)))
    val readyIdx  = PriorityEncoder(readyVec.asUInt)
    val serveWaiter = params.merge.B && readyVec.asUInt.orR && !engBusy
    // fast hit: the first beat leaves from S (sDirect); the rest of a multi-beat hit continues in the engine
    val sDirect     = sValid && sToHit && !engBusy && !serveWaiter
    val sDirectFire = WireDefault(false.B)
    val drainHit    = sDirectFire
    val drainL2  = sValid && sToL2 && !l2Busy
    val drain    = drainHit || drainL2 || fwdSFire || drainMerge
    in.a.ready := !sValid || drain
    when (in.a.fire) {
      sValid := true.B
      sFresh := true.B
      sBits  := in.a.bits
      for (i <- 0 until n) sEq(i) := tag(i) === inLine
    }.elsewhen (drain) { sValid := false.B }
    when (!in.a.fire) { sFresh := false.B }
    when (in.a.fire) { l2Checked := false.B; l2HitR := false.B }
    .elsewhen (sValid && sFresh) { l2Checked := true.B; l2HitR := (if (hasL2) l2HitNow && l2Ready else l2HitNow) }

    val writeAccepted = fwdSFire && !sIsGet && sFirst
    val getForwarded  = fwdSFire && sIsGet

    val sStartBeat = (if (bpl > 1) sBits.address(lgLine - 1, lgBeat) else 0.U)
    val sLeft0     = (UIntToOH1(sBits.size, lgLine) >> lgBeat)(beatW - 1, 0)
    when (drainHit) {
      engBusy   := sLeft0 =/= 0.U
      engLine   := OHToUInt(sHit)
      engBeat   := sStartBeat + 1.U
      engLeft   := sLeft0 - 1.U
      engSource := sBits.source
      engSize   := sBits.size
    }
    when (serveWaiter) {
      val w = wtBits(readyIdx)
      engStart := true.B
      engStartAddr := idx(wtLine(readyIdx), (if (bpl > 1) w.address(lgLine - 1, lgBeat) else 0.U))
      engBusy   := true.B
      engLine   := wtLine(readyIdx)
      engBeat   := (if (bpl > 1) w.address(lgLine - 1, lgBeat) else 0.U)
      engLeft   := (UIntToOH1(w.size, lgLine) >> lgBeat)(beatW - 1, 0)
      engSource := w.source
      engSize   := w.size
      wtValid(readyIdx) := false.B
      wtReady(readyIdx) := false.B
    }
    for (i <- 0 until n) when (drainHit && sHit(i)) {
      used(i) := true.B
      when (sBits.size === lgLine.U && hasL2.B) { toL2(i) := true.B }
    }

    // ---- line-buffer hit responses ----
    val hitD = Wire(Decoupled(chiselTypeOf(in.d.bits)))
    // line data: async LUT RAM read, or a synchronous read whose address leads the output by one cycle
    val engRd = dataA.map(_(idx(engLine, engBeat))).getOrElse(
      dataS.get.read(Mux(engStart, engStartAddr, Mux(hitD.fire, idx(engLine, engBeat + 1.U), idx(engLine, engBeat))), true.B))
    val sRd = dataA.get(idx(OHToUInt(sHit), sStartBeat))
    hitD.valid := engBusy || sDirect
    hitD.bits  := Mux(engBusy, edgeIn.AccessAck(engSource, engSize, engRd), edgeIn.AccessAck(sBits.source, sBits.size, sRd))
    sDirectFire := hitD.fire && !engBusy
    when (hitD.fire && engBusy) {
      when (engLeft === 0.U) { engBusy := false.B }
      engBeat := engBeat + 1.U
      engLeft := engLeft - 1.U
    }

    // ---- L2 hit responses (BRAM: the read address leads the output by one cycle) ----
    val l2D = Wire(Decoupled(chiselTypeOf(in.d.bits)))
    val l2Data = if (hasL2) Some(SyncReadMem(params.l2Lines * bpl, UInt((beatBytes * 8).W))) else None
    val l2StartBeat = (if (bpl > 1) sBits.address(lgLine - 1, lgBeat) else 0.U)
    val l2RdAddr = Mux(drainL2, idx(l2Idx(sLine), l2StartBeat),
                   Mux(l2D.fire, idx(l2EIdx, l2Beat + 1.U), idx(l2EIdx, l2Beat)))
    val l2Out = l2Data.map(_.read(l2RdAddr, true.B)).getOrElse(0.U)
    l2D.valid := l2Busy
    l2D.bits  := edgeIn.AccessAck(l2Source, l2Size, l2Out)
    when (drainL2) {
      l2Busy   := true.B
      l2EIdx   := l2Idx(sLine)
      l2Beat   := l2StartBeat
      l2Left   := (UIntToOH1(sBits.size, lgLine) >> lgBeat)(beatW - 1, 0)
      l2Source := sBits.source
      l2Size   := sBits.size
    }
    when (l2D.fire) {
      when (l2Left === 0.U) { l2Busy := false.B }
      l2Beat := l2Beat + 1.U
      l2Left := l2Left - 1.U
    }

    // ---- responses from downstream ----
    val dIsFill  = out.d.bits.source >= nUp.U
    val dFillIdx = (out.d.bits.source - nUp.U)(lgN - 1, 0)
    val downD = Wire(Decoupled(chiselTypeOf(in.d.bits)))
    downD.valid := out.d.valid && !dIsFill
    downD.bits  := out.d.bits
    downD.bits.source := out.d.bits.source(edgeIn.bundle.sourceBits - 1, 0)
    out.d.ready := dIsFill || downD.ready
    if (hasL2) TLArbiter.lowest(edgeIn, in.d, hitD, l2D, downD) else {
      TLArbiter.lowest(edgeIn, in.d, hitD, downD)   // hits first: no ready depends on the downstream D
      l2D.ready := false.B
    }

    val (dFirst, dLast0, _, dCount0) = edgeOut.count(out.d)
    // fill responses are processed one cycle after they arrive (registered: no D-channel decode in front
    // of the line-data write enables); the line stays pending until then, so writes still poison it
    val fV     = RegNext(out.d.fire && dIsFill, false.B)
    val fIdx   = RegNext(dFillIdx)
    val fLast  = RegNext(dLast0)
    val fCount = RegNext(dCount0)
    val fData  = RegNext(out.d.bits.data)
    val fBadB  = RegNext(out.d.bits.denied || out.d.bits.corrupt)
    val fillBad = RegInit(false.B)
    val fillDone = fV && fLast && pending(fIdx)
    val fillDoneWasted = fillDone && (poison(fIdx) || fillBad || fBadB)
    when (fV) {
      val bad = fillBad || fBadB
      fillBad := Mux(fLast, false.B, bad)
      when (pending(fIdx)) { dataWrite(idx(fIdx, fCount), fData) }
      when (fLast && pending(fIdx)) {
        pending(fIdx) := false.B
        valid(fIdx)   := !poison(fIdx) && !bad
      }
    }
    val fillOK = fillDone && !fillDoneWasted
    for (i <- 0 until n) when (fillDone && fIdx === i.U) { doneAt(i) := now16 }
    if (params.merge) {
      // completion of a fill releases its waiters (to the line engine, or to DRAM if it was poisoned)
      for (j <- 0 until M) when (fillDone && wtValid(j) && !wtReady(j) && !wtReissue(j) && wtLine(j) === fIdx) {
        wtReady(j) := fillOK; wtReissue(j) := !fillOK
      }
      val mLine = OHToUInt(sPendOK)
      val mSlot = PriorityEncoder(wtFree)
      when (drainMerge) {
        wtValid(mSlot)   := true.B
        wtLine(mSlot)    := mLine
        wtBits(mSlot)    := sBits
        // the fill may complete in this very cycle
        wtReady(mSlot)   := fillDone && fIdx === mLine && fillOK
        wtReissue(mSlot) := fillDone && fIdx === mLine && !fillOK
      }
    }
    // a write's AccessAck frees its write-table entry
    val writeAcked = out.d.fire && !dIsFill && out.d.bits.opcode === TLMessages.AccessAck
    for (j <- 0 until params.nWrites) when (writeAcked && wValid(j) && wSrc(j) === out.d.bits.source(edgeIn.bundle.sourceBits - 1, 0)) {
      wValid(j) := false.B
    }
    val wAlloc = PriorityEncoder(wFree)
    when (writeAccepted) {
      wValid(wAlloc) := true.B
      wLine(wAlloc)  := sLine
      wSrc(wAlloc)   := sBits.source
    }

    // ---- prefetch triggers: Cat(line, self, cpu) ----
    val wantQ = Module(new Queue(UInt((tagBits + 2).W), params.wantDepth))
    val sSelf = ctrlSelf && !sHitAny && (sBits.size < lgLine.U || (hasL2.B && l2On && !sToL2))
    val sCpu  = sBits.size === lgLine.U
    wantQ.io.enq.valid := drain && sIsGet && enable && !drainL2
    wantQ.io.enq.bits  := Cat(sLine, sSelf, sCpu)
    val wantLine = wantQ.io.deq.bits >> 2
    val wantSelf = wantQ.io.deq.bits(1)
    val wantCpu  = wantQ.io.deq.bits(0)

    // ---- fill issuer: load, evaluate, decide (see TLLinePrefetcher) ----
    val started  = RegInit(false.B)
    val k        = Reg(UInt(4.W))
    val off      = Mux(started, k, Mux(wantSelf, 0.U, 1.U))
    val lastOff  = depth
    val candV    = RegInit(false.B)
    val decide   = RegInit(false.B)
    val cand     = Reg(UInt(tagBits.W))
    val candWrap = Reg(Bool())
    val candCpu  = Reg(Bool())                    // self-fill of a 64 B miss: install in the L2
    val off0R    = Reg(Bool())                    // candidate is the demand line itself (self-fill)
    val candAddr = Cat(cand, 0.U(lgLine.W))
    val presentR = Reg(Bool())
    val legalR   = Reg(Bool())
    val wBlockR  = Reg(Bool())
    val victim   = Reg(UInt(lgN.W))
    val haveVictimR = Reg(Bool())
    val haveFreeR   = Reg(Bool())
    val rr = RegInit(0.U(lgN.W))

    val fillValid = RegInit(false.B)
    val fillBits  = Reg(chiselTypeOf(out.a.bits))

    // copy engine state (declared here: its line is locked against reallocation)
    val cpBusy = RegInit(false.B)
    val cpLine = Reg(UInt(lgN.W))

    val waitLock = (0 until M).map(j => Mux(params.merge.B && wtValid(j), UIntToOH(wtLine(j), n), 0.U(n.W))).reduce(_ | _)
    val lockEval = Mux(engBusy, UIntToOH(engLine, n), 0.U(n.W)) | Mux(sValid, sHit.asUInt, 0.U(n.W)) |
                   Mux(cpBusy, UIntToOH(cpLine, n), 0.U(n.W)) | waitLock
    val free = ~valid.asUInt & ~pending.asUInt & ~lockEval
    val evictable = valid.asUInt & ~pending.asUInt & ~lockEval
    val haveFree = free.orR
    val writeToCand = writeAccepted && sLine === cand
    when (candV && !decide) {
      decide   := true.B
      presentR := (0 until n).map(i => tag(i) === cand && (valid(i) || pending(i))).reduce(_ || _)
      legalR   := mp.supportsGetSafe(candAddr, lgLine.U) && !candWrap
      wBlockR  := (0 until params.nWrites).map(j => wValid(j) && wLine(j) === cand).reduce(_ || _) || writeToCand
      victim   := Mux(haveFree, PriorityEncoder(free), rr)
      haveFreeR   := haveFree
      haveVictimR := haveFree || evictable(rr)
      when (!haveFree && !evictable(rr)) { rr := rr + 1.U }
    }
    when (candV && decide && writeToCand) { wBlockR := true.B }

    val lockNow = (engBusy && engLine === victim) || (sValid && sHit(victim)) || (cpBusy && cpLine === victim) ||
                  (0 until M).map(j => params.merge.B && wtValid(j) && wtLine(j) === victim).reduce(_ || _) ||
                  (drainMerge && sPendOK(victim))
    val victimOK = haveVictimR && !lockNow
    val sWriteToCand = sValid && !sIsGet && sLine === cand
    val wBlock = wBlockR || sWriteToCand
    val limitOK = fillsOut < fillLim
    val resources = !fillValid && limitOK && !wBlock && enable
    val issue = candV && decide && legalR && !presentR && victimOK && resources
    val consume = candV && decide && (!legalR || presentR || issue || !enable)
    // re-evaluate: another victim, or a blocking write may have been acknowledged
    when (candV && decide && legalR && !presentR && enable && (!victimOK || wBlockR)) { decide := false.B }

    val load = wantQ.io.deq.valid && (!candV || consume)
    val loadLast = off >= lastOff
    wantQ.io.deq.ready := load && loadLast
    when (consume) { candV := false.B }
    when (load) {
      candV    := off <= lastOff
      decide   := false.B
      cand     := wantLine + off
      candWrap := (wantLine +& off) >> tagBits =/= 0.U
      candCpu  := wantCpu && off === 0.U
      off0R    := off === 0.U
      started  := !loadLast
      k        := off + 1.U
    }

    val evictWasted = issue && valid(victim) && !used(victim)
    when (issue) {
      tag(victim)     := cand
      pending(victim) := true.B
      valid(victim)   := false.B
      poison(victim)  := false.B
      used(victim)    := false.B
      toL2(victim)    := candCpu && hasL2.B
      selfL(victim)   := off0R
      when (!haveFreeR) { rr := rr + 1.U }
      fillValid := true.B
      fillBits  := edgeOut.Get(nUp.U(edgeOut.bundle.sourceBits.W) + victim, candAddr, lgLine.U)._2
      sEq(victim) := Mux(in.a.fire, cand === inLine, cand === sLine)
    }
    fillsOut := fillsOut + issue.asUInt - fillDone.asUInt

    // A write invalidates (or poisons) the line it overlaps when it leaves S (last connect wins over
    // a fill completing in the same cycle).
    val writeInval = writeAccepted && sMatch.asUInt.orR
    val writeWasted = writeAccepted && (0 until n).map(i => sHit(i) && !used(i)).reduce(_ || _)
    when (writeAccepted) {
      for (i <- 0 until n) when (sMatch(i)) { valid(i) := false.B; poison(i) := true.B }
    }

    // ---- L2: tag clear after reset, write invalidation, copy engine ----
    val cpStep   = RegInit(0.U(log2Ceil(bpl + 2).W))   // 0: invalidate index, 1..bpl: data, bpl+1: tag
    val cpDirty  = Reg(Bool())
    val cpInstall = WireDefault(false.B)
    val cpAbort   = WireDefault(false.B)
    tagv.foreach { tv =>
      val clr = RegInit(0.U((l2IdxBits + 1).W))
      val clearing = !l2Ready
      val wInvL2 = writeAccepted
      val cpLineTag = tag(cpLine)
      val cpWriteNow = writeAccepted && sMatch(cpLine)
      // start: a complete line marked for the L2
      val cand2 = valid.asUInt & toL2.asUInt & ~pending.asUInt
      val cpStart = !cpBusy && l2On && l2Ready && cand2.orR
      when (cpStart) {
        cpBusy := true.B; cpLine := PriorityEncoder(cand2); cpStep := 0.U
        cpDirty := writeAccepted && sMatch(PriorityEncoder(cand2))
        toL2(PriorityEncoder(cand2)) := false.B
      }
      when (cpBusy && cpWriteNow) { cpDirty := true.B }
      val cpIdx = l2Idx(cpLineTag)
      // step 0 (invalidate the index): only when no lookup or L2 read can be using it
      val step0 = cpBusy && cpStep === 0.U && !wInvL2 && !clearing && !in.a.valid && !sValid && !l2Busy
      val stepD = cpBusy && cpStep =/= 0.U && cpStep <= bpl.U
      val stepT = cpBusy && cpStep === (bpl + 1).U && !wInvL2
      val srcGone = cpDirty || cpWriteNow || !valid(cpLine)
      when (step0 || stepD) { cpStep := cpStep + 1.U }
      when (stepD) { l2Data.get.write(idx(cpIdx, cpStep - 1.U), dataAsync(idx(cpLine, cpStep - 1.U))) }
      when (stepT) { cpBusy := false.B; cpInstall := !srcGone; cpAbort := srcGone }
      // single tag write port: clear sweep > write invalidation > copy steps
      when (clearing) {
        tv.write(clr(l2IdxBits - 1, 0), 0.U)
        clr := clr + 1.U
        when (clr === (params.l2Lines - 1).U) { l2Ready := true.B }
      }.elsewhen (wInvL2) {
        tv.write(l2Idx(sLine), 0.U)
      }.elsewhen (step0) {
        tv.write(cpIdx, 0.U)
      }.elsewhen (stepT && !srcGone) {
        tv.write(cpIdx, Cat(l2Tag(cpLineTag), true.B))
      }
      // disabling the L2 abandons a copy before it writes anything visible
      when (cpBusy && !l2On && cpStep === 0.U) { cpBusy := false.B }
    }

    // ---- requests to downstream ----
    val fwdMid = RegInit(false.B)
    val selFwd = fwdMid || (fwd.io.deq.valid && !fillValid)
    val fwdWide = Wire(chiselTypeOf(out.a.bits))
    fwdWide := fwd.io.deq.bits
    fwdWide.source := fwd.io.deq.bits.source
    out.a.valid := Mux(selFwd, fwd.io.deq.valid, fillValid)
    out.a.bits  := Mux(selFwd, fwdWide, fillBits)
    fwd.io.deq.ready := out.a.ready && selFwd
    val fwdLast = edgeIn.last(fwd.io.deq)
    when (fwd.io.deq.fire) { fwdMid := !fwdLast }
    when (out.a.fire && !selFwd) { fillValid := false.B }
    val outIsGet = out.a.bits.opcode === TLMessages.Get
    val dramBytes = Mux(out.a.fire && outIsGet, (1.U(8.W) << out.a.bits.size)(7, 0), 0.U)
    val hitLineOH = sHit.asUInt
    val firstHit = drainHit && (hitLineOH & ~used.asUInt).orR
    val firstLat = Mux(firstHit, now16 - Mux1H(hitLineOH, doneAt), 0.U)

    // ---- counters + registers ----
    val events: Seq[UInt] = Seq(
      true.B, drainHit, drainL2, getForwarded, getForwarded && sPend.asUInt.orR, issue,
      drainHit && (0 until n).map(i => sHit(i) && !used(i)).reduce(_ || _),
      fillDoneWasted.asUInt +& evictWasted.asUInt +& writeWasted.asUInt,
      writeAccepted, writeInval,
      candV && decide && legalR && !presentR && wBlock,
      candV && decide && legalR && !presentR && !limitOK,
      wantQ.io.enq.valid && !wantQ.io.enq.ready, cpInstall,
      sValid && wNeed, cpAbort,
      drainHit && (hitLineOH & selfL.asUInt).orR, drainHit && (hitLineOH & ~selfL.asUInt).orR,
      (drainHit || drainL2) && sBits.size === 5.U, (drainHit || drainL2) && sBits.size === 6.U,
      (getForwarded || drainMerge) && sBits.size === 5.U, (getForwarded || drainMerge) && sBits.size === 6.U,
      dramBytes, firstLat, fwd.io.deq.valid && !selFwd, drainMerge,
      reissueSel && fwd.io.enq.ready).map(_.asUInt)
    require(events.size == LineCacheFast.counterNames.size)
    val diagEvents: Seq[UInt] = if (!params.cpuDiag) Nil else {
      val hIdxBits = log2Ceil(params.diagEntries)
      val hTagBits = tagBits - hIdxBits
      val seqBits  = 24
      val cpuSeq   = Reg(UInt(seqBits.W))                 // no reset: FPGA init 0, survives a soft reset
      val cHist = SyncReadMem(params.diagEntries, UInt((1 + hTagBits + seqBits).W))
      val wHist = SyncReadMem(params.diagEntries, UInt((1 + hTagBits + seqBits).W))
      val lIdx = sLine(hIdxBits - 1, 0)
      val lTag = sLine(tagBits - 1, hIdxBits)
      val is64Get = drain && sIsGet && sBits.size === lgLine.U
      val cRd = cHist.read(lIdx, is64Get)
      val wRd = wHist.read(lIdx, is64Get)
      val pV    = RegNext(is64Get, false.B)
      val pMiss = RegNext(getForwarded && sBits.size === lgLine.U, false.B)
      val pTag  = RegNext(lTag)
      val pIdx  = RegNext(lIdx)
      val pSeq  = RegNext(cpuSeq)
      when (is64Get) { cpuSeq := cpuSeq + 1.U }
      when (pV) { cHist.write(pIdx, Cat(true.B, pTag, pSeq)) }
      when (writeAccepted) { wHist.write(lIdx, Cat(true.B, lTag, cpuSeq)) }
      def fields(x: UInt) = (x(hTagBits + seqBits), x(hTagBits + seqBits - 1, seqBits), x(seqBits - 1, 0))
      val (mCold, mWNR, mInval, mReuse, dR) = if (!params.diagPipe) {
        val (cV, cTag, cSeq) = fields(cRd)
        val (wV, wTag, wSeq) = fields(wRd)
        val cHitH = cV && cTag === pTag
        val wHitH = wV && wTag === pTag
        val dist = pSeq - cSeq
        val written = wHitH && (wSeq - cSeq - 1.U) < dist
        // classification is registered once more before the counters' own event register
        (RegNext(pMiss && !cHitH && !wHitH, false.B), RegNext(pMiss && !cHitH && wHitH, false.B),
         RegNext(pMiss && cHitH && written, false.B), RegNext(pMiss && cHitH && !written, false.B), RegNext(dist))
      } else {
        // stage 2: BRAM outputs registered; stage 3: compares and distances registered; stage 4: classes
        val cR = RegNext(cRd); val wR = RegNext(wRd)
        val qMiss = RegNext(pMiss, false.B); val qTag = RegNext(pTag); val qSeq = RegNext(pSeq)
        val (cV, cTag, cSeq) = fields(cR)
        val (wV, wTag, wSeq) = fields(wR)
        val cHitH = RegNext(cV && cTag === qTag)
        val wHitH = RegNext(wV && wTag === qTag)
        val dist  = RegNext(qSeq - cSeq)
        val wDist = RegNext(wSeq - cSeq - 1.U)
        val rMiss = RegNext(qMiss, false.B)
        val written = wHitH && wDist < dist
        (RegNext(rMiss && !cHitH && !wHitH, false.B), RegNext(rMiss && !cHitH && wHitH, false.B),
         RegNext(rMiss && cHitH && written, false.B), RegNext(rMiss && cHitH && !written, false.B), RegNext(dist))
      }
      val bounds = Seq(16, 64, 256, 1024, 4096, 16384)
      val reuseBuckets = bounds.indices.map { i =>
        val lo = if (i == 0) 0 else bounds(i - 1)
        mReuse && dR >= lo.U && dR < bounds(i).U
      } :+ (mReuse && dR >= bounds.last.U)
      val srcP   = sBits.source.pad(9)
      val sGroup = srcP(7, 5)
      val srcLow = srcP < 256.U
      if (params.simPrint) {
        when (mCold) { printf("pf DIAG cold\n") }
        when (mWNR) { printf("pf DIAG wnr\n") }
        when (mInval) { printf("pf DIAG inval\n") }
        when (mReuse) { printf("pf DIAG reuse %d\n", dR) }
      }
      val getEv = drain && sIsGet
      Seq(is64Get, pMiss, mCold, mWNR, mInval) ++ reuseBuckets ++
        (0 until 8).map(g => getEv && srcLow && sBits.size === 5.U && sGroup === g.U) ++
        (0 until 8).map(g => getEv && srcLow && sBits.size === 6.U && sGroup === g.U) ++
        Seq(getEv && (!srcLow || (sBits.size =/= 5.U && sBits.size =/= 6.U)),
            writeAccepted && sBits.size === 5.U, writeAccepted && sBits.size === 6.U,
            writeAccepted && sBits.size =/= 5.U && sBits.size =/= 6.U)
    }
    require(params.cpuDiag == false || diagEvents.size == LineCacheFast.diagNames.size)
    // events are registered before the adders: counts lag by one cycle, no adder sits behind the TL logic
    val counters = (events ++ diagEvents.map(_.asUInt)).map { e => val r = RegNext(e, 0.U); val c = RegInit(0.U(32.W)); c := c + r; c }
    val snap = Reg(Vec(counters.size, UInt(32.W)))
    regNode.foreach { rn =>
      def rw(r: UInt) = RegField(r.getWidth, r)
      def ro(x: UInt) = RegField.r(x.getWidth, x)
      val info = (log2Ceil(params.l2Lines.max(1)) << 24) | (lgLine << 20) | (params.maxFills << 12) |
                 (params.maxDepth << 8) | n
      rn.regmap((Seq(
        0x000 -> Seq(ro(0x4C434143L.U(32.W))),
        0x004 -> Seq(rw(ctrlEnable), rw(ctrlSelf), rw(ctrlL2), rw(ctrlMerge)),
        0x008 -> Seq(rw(depthReg)),
        0x00C -> Seq(rw(fillsReg)),
        0x010 -> Seq(ro(info.U(32.W))),
        0x018 -> Seq(RegField.w(32, RegWriteFn((v: Bool, d: UInt) => {
          when (v) { snap := VecInit(counters) }
          true.B })))) ++
        counters.indices.map(i => (0x100 + 4 * i) -> Seq(ro(snap(i))))): _*)
    }

    if (params.simPrint) {
      when (drain && sIsGet) { printf("pf GET hit %d l2 %d line %x src %d size %d\n", drainHit, drainL2, sLine, sBits.source, sBits.size) }
      when (writeAccepted) { printf("pf WRITE line %x src %d\n", sLine, sBits.source) }
      when (issue) { printf("pf FILL line %x -> %d\n", cand, victim) }
      when (cpInstall) { printf("pf L2INSTALL line %x\n", tag(cpLine)) }
      when (drainMerge) { printf("pf MERGE line %x src %d\n", sLine, sBits.source) }
      when (serveWaiter) { printf("pf SERVE src %d\n", wtBits(readyIdx).source) }
      when (reissueSel && fwd.io.enq.ready) { printf("pf REISSUE src %d\n", wtBits(reissueIdx).source) }
    }
  }
}

object TLLineCacheFast {
  def find(lm: LazyModule): Seq[TLLineCacheFast] = lm.getChildren.flatMap {
    case r: TLLineCacheFast => Seq(r)
    case c => find(c)
  }
}

/** Connects every TLLineCache's register node to the cbus (the cbus is in the sbus clock group in the
  * FastBusX configs, so the registers need no clock crossing; the SPI-TSI host reaches them through
  * fbus -> sbus -> cbus). */
case object LineCacheFastRegsInjector extends SubsystemInjector((p, baseSubsystem) => {
  implicit val q: Parameters = p
  TLLineCacheFast.find(baseSubsystem).foreach { lc =>
    lc.regNode.foreach { rn =>
      val cbus = baseSubsystem.locateTLBusWrapper(CBUS)
      require(cbus.beatBytes == lc.params.regBeatBytes, s"cbus beatBytes ${cbus.beatBytes} != ${lc.params.regBeatBytes}")
      if (lc.params.regBuffer) cbus.coupleTo("line-cache-regs") { rn := TLBuffer() := TLFragmenter(cbus.beatBytes, cbus.blockBytes) := _ }
      else cbus.coupleTo("line-cache-regs") { rn := TLFragmenter(cbus.beatBytes, cbus.blockBytes) := _ }
    }
  }
})
