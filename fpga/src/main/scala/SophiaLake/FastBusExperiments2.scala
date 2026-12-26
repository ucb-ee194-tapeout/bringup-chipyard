package chipyard.fpga.sophialake

import org.chipsalliance.cde.config._

/* Campaign 2026-12-25 (coordinator): one-change-at-a-time controls around y125pf2 / y125pflean2.
 * Uses only knobs defined in FastBusExperiments.scala; existing configs untouched. */

/** y125pf2's exact parent without the read-ahead buffer (no hub, streamed reads, no TLBuffer before
  * TLToAXI4, SBUS->OBUS buffer) = P26Y125Base, built under a campaign name. */
class P26C125Base extends Config(new P26Y125Base)
/** y125pf2 + serial-TL flit queues removed only (MIG crossing keeps 3 sync flops). */
class P26C125PfQ0 extends Config(new WithSerialTLFlitBuffer(0) ++ new P26Y125Pf)
/** y125pf2 + 2-flop MIG crossing only (flit queues kept). */
class P26C125PfX2 extends Config(new WithMIGLatency(true, true, crossingSync = 2) ++ new P26Y125Pf)
/** No-prefetch control for the queue-only change. */
class P26C125Q0 extends Config(new WithSerialTLFlitBuffer(0) ++ new P26Y125Base)

/** h125hitaq (3-flop MIG crossing) + 2-flop serial-PHY link<->bus synchronizers (isolates the link CDC change on the demo line). */
class P26C125HitAQ2 extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(
  freechips.rocketchip.diplomacy.BufferParams.none, freechips.rocketchip.diplomacy.BufferParams.none, phySync = 2)) ++
  new P26H125MbufS(freechips.rocketchip.diplomacy.BufferParams.none, freechips.rocketchip.diplomacy.BufferParams.default, 3))
/** c125hitaq2 + MIG init_calib_complete synchronized into the bus clock (CDC-AUDIT.md M1). */
class P26C125HitAQ2Cal extends Config(new WithDDRCalibSync ++ new P26C125HitAQ2)
/** z125lf16fbsa (fast line cache + client A buffer off) + 2-flop serial-PHY synchronizers. */
class P26C125LfA2 extends Config(new WithPuffinSerialTL(PuffinSerialTLOptions(
  freechips.rocketchip.diplomacy.BufferParams.none, freechips.rocketchip.diplomacy.BufferParams.default, phySync = 2)) ++ new P26Z125LF16FB)
