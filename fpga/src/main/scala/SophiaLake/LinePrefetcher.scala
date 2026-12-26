package chipyard.fpga.sophialake

import chisel3._
import chisel3.util._

import org.chipsalliance.cde.config._
import freechips.rocketchip.util.UIntToOH1
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.tilelink._

/* A read-ahead line buffer in front of the FPGA DRAM (2026-12-25, pass 2).
 *
 * The chip keeps ~2 memory requests in flight, and its Atlas DMA reads are sequential 32 B Gets
 * (each 1 KB command = 32 Gets to consecutive addresses, one in flight per stream because the chip's
 * hub serializes same-line requests). Every Get pays the whole MIG round trip. This adapter keeps
 * `nLines` 64 B lines in LUT RAM: after any Get to line L it fetches lines L+1 .. L+depth (and the
 * rest of L itself after a smaller-than-a-line miss) with its own 64 B Gets, so the stream's next
 * Gets are answered here in two bus cycles instead of going to DRAM.
 *
 * Correctness (TileLink memory semantics: a Get must observe every write that was acknowledged
 * before the Get was issued; concurrent operations may be ordered either way):
 *  - Every request goes through this adapter (it sits on the only path to the DRAM), so every write,
 *    from the chip or from the FPGA's own TSI host, is seen here when it is accepted.
 *  - A write (any non-Get; the memory supports only Get/Put) invalidates every line it overlaps when
 *    it is accepted, before it is forwarded, so it cannot be acknowledged while a stale copy is
 *    valid. A line still being filled is poisoned and is dropped when its fill completes (the fill
 *    read may have been ordered before or after the write in the DRAM controller).
 *  - No fill is issued while any write is outstanding downstream (accepted here, AccessAck not yet
 *    seen) or presented on the input in the same cycle: a fill issued after a write's acknowledgement
 *    sees the write; one issued before the write is poisoned by it.
 *  - A hit is answered only from a complete, unpoisoned line; a Get to a line still being filled is
 *    forwarded to the DRAM like a miss. The line being read out by a hit cannot be refilled until the
 *    last beat is sent (later writes to it are concurrent with that Get, so old data is correct).
 *  - One D per A, with the A's source and size; multi-beat D messages are not interleaved (TLArbiter);
 *    fills use their own source IDs above the upstream ones and their responses never go upstream.
 *  - FIFO guarantees (fifoId) are removed from the managers, since hits overtake misses; the FPGA
 *    memory port declares none anyway.
 */
case class LinePrefetchParams(
  nLines: Int = 16,     // lines held (LUT RAM: nLines * lineBytes)
  lineBytes: Int = 64,  // fill size: must be a Get size the memory supports (64 B = mbus block)
  depth: Int = 2,       // lines fetched ahead of the last Get
  maxFills: Int = 4,    // fills in flight downstream
  wantDepth: Int = 4,   // queued prefetch triggers (dropped when full)
  simPrint: Boolean = false)

class TLLinePrefetcher(val params: LinePrefetchParams)(implicit p: Parameters) extends LazyModule {
  require(isPow2(params.nLines) && params.nLines >= 2 && isPow2(params.lineBytes))
  require(params.depth >= 1 && params.maxFills >= 1)

  val node = TLAdapterNode(
    clientFn = { cp =>
      cp.v1copy(clients = cp.clients :+ TLMasterParameters.v1(
        name = "line-prefetch",
        sourceId = IdRange(cp.endSourceId, cp.endSourceId + params.nLines)))
    },
    managerFn = { mp => mp.v1copy(managers = mp.managers.map(_.v1copy(fifoId = None))) })

  lazy val module = new Impl
  class Impl extends LazyModuleImp(this) {
    (node.in zip node.out).foreach { case ((in, edgeIn), (out, edgeOut)) =>
      val mp = edgeOut.manager
      require(!mp.anySupportAcquireB && !mp.anySupportArithmetic && !mp.anySupportLogical && !mp.anySupportHint,
        "TLLinePrefetcher: the memory must support only Get and Put")
      require(edgeIn.bundle.echoFields.isEmpty, "TLLinePrefetcher: echo fields are not supported")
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

      in.b.valid  := false.B
      in.c.ready  := true.B
      in.e.ready  := true.B
      out.b.ready := true.B
      out.c.valid := false.B
      out.e.valid := false.B

      // ---- line state ----
      val tag     = Reg(Vec(n, UInt(tagBits.W)))
      val valid   = RegInit(VecInit(Seq.fill(n)(false.B)))   // complete and coherent
      val pending = RegInit(VecInit(Seq.fill(n)(false.B)))   // fill issued, response not complete
      val poison  = RegInit(VecInit(Seq.fill(n)(false.B)))   // written while pending: drop at completion
      val data    = Mem(n * bpl, UInt((beatBytes * 8).W))
      val writesOut = RegInit(0.U(log2Ceil(nUp + 1).W))                     // writes accepted, AccessAck not yet seen
      val fillsOut  = RegInit(0.U(log2Ceil(params.maxFills + 1).W))

      // ---- requests from upstream: one registered stage S ----
      // The tag equality bits of the request in S are computed when it is captured (from the input
      // register, so no 16-way compare sits in front of a ready); validity is checked live. Tags change
      // only when a fill is issued, which also refreshes the stage's bit for the reallocated line.
      val sValid = RegInit(false.B)
      val sBits  = Reg(chiselTypeOf(in.a.bits))
      val sEq    = Reg(Vec(n, Bool()))
      val inLine = (in.a.bits.address >> lgLine)(tagBits - 1, 0)
      val sLine  = (sBits.address >> lgLine)(tagBits - 1, 0)
      val sIsGet = sBits.opcode === TLMessages.Get
      val sMatch = VecInit((0 until n).map(i => sEq(i) && (valid(i) || pending(i))))
      val sHit   = VecInit((0 until n).map(i => sEq(i) && valid(i)))
      val sHitAny = sHit.asUInt.orR
      val sToHit = sIsGet && sHitAny

      val engBusy   = RegInit(false.B)
      val engLine   = Reg(UInt(lgN.W))
      val engBeat   = Reg(UInt(beatW.W))
      val engLeft   = Reg(UInt(beatW.W))
      val engSource = Reg(UInt(edgeIn.bundle.sourceBits.W))
      val engSize   = Reg(UInt(edgeIn.bundle.sizeBits.W))

      val fwd = Module(new Queue(chiselTypeOf(in.a.bits), 2))
      fwd.io.enq.valid := sValid && !sToHit
      fwd.io.enq.bits  := sBits
      val drainHit = sValid && sToHit && !engBusy
      val drain = drainHit || fwd.io.enq.fire
      in.a.ready := !sValid || drain
      when (in.a.fire) {
        sValid := true.B
        sBits  := in.a.bits
        for (i <- 0 until n) sEq(i) := tag(i) === inLine
      }.elsewhen (drain) { sValid := false.B }

      val sFirst = edgeIn.first(sBits, fwd.io.enq.fire)
      val writeAccepted = fwd.io.enq.fire && !sIsGet && sFirst

      when (drainHit) {
        engBusy   := true.B
        engLine   := OHToUInt(sHit)
        engBeat   := (if (bpl > 1) sBits.address(lgLine - 1, lgBeat) else 0.U)
        engLeft   := (UIntToOH1(sBits.size, lgLine) >> lgBeat)(beatW - 1, 0)
        engSource := sBits.source
        engSize   := sBits.size
      }

      // ---- hit responses ----
      val hitD = Wire(Decoupled(chiselTypeOf(in.d.bits)))
      hitD.valid := engBusy
      hitD.bits  := edgeIn.AccessAck(engSource, engSize, data(idx(engLine, engBeat)))
      when (hitD.fire) {
        when (engLeft === 0.U) { engBusy := false.B }
        engBeat := engBeat + 1.U
        engLeft := engLeft - 1.U
      }

      // ---- responses from downstream ----
      val dIsFill  = out.d.bits.source >= nUp.U
      val dFillIdx = (out.d.bits.source - nUp.U)(lgN - 1, 0)
      val downD = Wire(Decoupled(chiselTypeOf(in.d.bits)))
      downD.valid := out.d.valid && !dIsFill
      downD.bits  := out.d.bits
      downD.bits.source := out.d.bits.source(edgeIn.bundle.sourceBits - 1, 0)
      out.d.ready := dIsFill || downD.ready
      TLArbiter.lowest(edgeIn, in.d, downD, hitD)

      val (dFirst, dLast, _, dCount) = edgeOut.count(out.d)
      val fillBad = RegInit(false.B)
      val fillDone = out.d.fire && dIsFill && dLast && pending(dFillIdx)
      when (out.d.fire && dIsFill) {
        val bad = fillBad || out.d.bits.denied || out.d.bits.corrupt
        fillBad := Mux(dLast, false.B, bad)
        when (pending(dFillIdx)) { data(idx(dFillIdx, dCount)) := out.d.bits.data }
        when (dLast && pending(dFillIdx)) {
          pending(dFillIdx) := false.B
          valid(dFillIdx)   := !poison(dFillIdx) && !bad
        }
      }
      val writeAcked = out.d.fire && !dIsFill && out.d.bits.opcode === TLMessages.AccessAck
      writesOut := writesOut + writeAccepted.asUInt - writeAcked.asUInt

      // ---- prefetch triggers ----
      // trigger = Cat(line, self): self = also fetch the rest of this line (a smaller-than-a-line miss)
      val wantQ = Module(new Queue(UInt((tagBits + 1).W), params.wantDepth))
      wantQ.io.enq.valid := drain && sIsGet
      wantQ.io.enq.bits  := Cat(sLine, !sHitAny && sBits.size < lgLine.U)
      val wantLine = wantQ.io.deq.bits >> 1
      val wantSelf = wantQ.io.deq.bits(0)

      // ---- fill issuer, three steps per candidate line: load, evaluate, decide ----
      // load:     cand = trigger line + offset (0 or 1 .. depth)
      // evaluate: present? legal address? victim line? (registered)
      // decide:   issue if absent, legal, the victim is still unlocked and resources allow.
      // Only the issuer adds tags, so a line absent at evaluate is still absent at decide; a line
      // that disappears meanwhile is merely not prefetched.
      val started  = RegInit(false.B)
      val k        = Reg(UInt(log2Ceil(params.depth + 1).W))
      val off      = Mux(started, k, Mux(wantSelf, 0.U, 1.U))
      val candV    = RegInit(false.B)
      val decide   = RegInit(false.B)
      val cand     = Reg(UInt(tagBits.W))
      val candWrap = Reg(Bool())
      val candAddr = Cat(cand, 0.U(lgLine.W))
      val presentR = Reg(Bool())
      val legalR   = Reg(Bool())
      val victim   = Reg(UInt(lgN.W))
      val haveVictimR = Reg(Bool())
      val haveFreeR   = Reg(Bool())
      val rr = RegInit(0.U(lgN.W))

      val fillValid = RegInit(false.B)
      val fillBits  = Reg(chiselTypeOf(out.a.bits))

      // evaluate
      val lockEval = Mux(engBusy, UIntToOH(engLine, n), 0.U(n.W)) | Mux(sValid, sHit.asUInt, 0.U(n.W))
      val free = ~valid.asUInt & ~pending.asUInt & ~lockEval
      val evictable = valid.asUInt & ~pending.asUInt & ~lockEval
      val haveFree = free.orR
      when (candV && !decide) {
        decide   := true.B
        presentR := (0 until n).map(i => tag(i) === cand && (valid(i) || pending(i))).reduce(_ || _)
        legalR   := mp.supportsGetSafe(candAddr, lgLine.U) && !candWrap
        victim   := Mux(haveFree, PriorityEncoder(free), rr)
        haveFreeR   := haveFree
        haveVictimR := haveFree || evictable(rr)
        when (!haveFree && !evictable(rr)) { rr := rr + 1.U }
      }

      // decide
      val lockNow = (engBusy && engLine === victim) || (sValid && sHit(victim))
      val victimOK = haveVictimR && !lockNow
      val resources = !fillValid && fillsOut < params.maxFills.U && writesOut === 0.U && !(sValid && !sIsGet)
      val issue = candV && decide && legalR && !presentR && victimOK && resources
      val consume = candV && decide && (!legalR || presentR || issue)
      when (candV && decide && legalR && !presentR && !victimOK) { decide := false.B }  // pick another victim

      // load
      val load = wantQ.io.deq.valid && (!candV || consume)
      wantQ.io.deq.ready := load && off === params.depth.U
      when (consume) { candV := false.B }
      when (load) {
        candV    := true.B
        decide   := false.B
        cand     := wantLine + off
        candWrap := (wantLine +& off) >> tagBits =/= 0.U
        started  := off =/= params.depth.U
        k        := off + 1.U
      }

      when (issue) {
        tag(victim)     := cand
        pending(victim) := true.B
        valid(victim)   := false.B
        poison(victim)  := false.B
        when (!haveFreeR) { rr := rr + 1.U }
        fillValid := true.B
        fillBits  := edgeOut.Get(nUp.U(edgeOut.bundle.sourceBits.W) + victim, candAddr, lgLine.U)._2
        // keep the stage's equality bit exact for the reallocated line
        sEq(victim) := Mux(in.a.fire, cand === inLine, cand === sLine)
      }
      fillsOut := fillsOut + issue.asUInt - fillDone.asUInt

      // A write invalidates (or poisons) every line it overlaps when it leaves S. Last connect: wins
      // over a fill completing in the same cycle.
      when (writeAccepted) {
        for (i <- 0 until n) when (sMatch(i)) { valid(i) := false.B; poison(i) := true.B }
      }

      // ---- requests to downstream: a waiting fill goes first at a message boundary (fills are capped
      // by maxFills, and under sustained demand traffic they would otherwise never be sent); never split
      // a multi-beat Put ----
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

      if (params.simPrint) {
        when (drain && sIsGet) { printf("pf GET hit %d line %x src %d size %d\n", drainHit, sLine, sBits.source, sBits.size) }
        when (writeAccepted) { printf("pf WRITE line %x src %d\n", sLine, sBits.source) }
        when (issue) { printf("pf FILL line %x -> %d\n", cand, victim) }
        when (out.a.fire) { printf("pf OA op %d src %d size %d addr %x\n", out.a.bits.opcode, out.a.bits.source, out.a.bits.size, out.a.bits.address) }
        when (out.d.fire) { printf("pf OD op %d src %d size %d\n", out.d.bits.opcode, out.d.bits.source, out.d.bits.size) }
        when (fillDone) { printf("pf FILLDONE %d valid %d\n", dFillIdx, !poison(dFillIdx)) }
      }
    }
  }
}

object TLLinePrefetcher {
  def apply(params: LinePrefetchParams = LinePrefetchParams())(implicit p: Parameters): TLNode =
    LazyModule(new TLLinePrefetcher(params)).node
}
