# SophiaLake FA26 bring-up

Configs and harness binders for the FA26 chip on the SophiaLake FPGA board
(xc7a100t). The chip link is a 32-bit decoupled serial-TL at 1.8 V (LVCMOS18).
Pin maps are in `HarnessBinders.scala` (`SophiaLakePins.fa26ChipLink`) and
follow the "TL pinout" tab of the FA26 SophiaLake pin spreadsheet.

## Configs

| Config | What it builds |
|---|---|
| `SophiaLakeFA26Config` | FA26 chip link at 50 MHz |
| `SophiaLakeFA26Link10MHzConfig` | FA26 chip link at 10 MHz (divided from the 50 MHz reference) |
| `SophiaLakeFA26PulldownConfig` | 50 MHz link + internal pull-downs on B22/J17 |
| `SophiaLakeFA26Link10MHzPulldownConfig` | 10 MHz link + internal pull-downs on B22/J17 |
| `SophiaLakeRadianceLink175Config` | Radiance chip link at 175 MHz with its own PHY (`PuffinLink.scala`) |
| `SophiaLakePenguin26Link175Config` | Penguin26 (Atlas) chip link at 175 MHz, same PHY, FA26 pin map (not yet run on a board) |
| `SophiaLakePenguin26Link175SPIConfig` | `SophiaLakePenguin26Link175Config` with TSI over FTDI channel B in SPI mode instead of UART, for the [pyuartsi](https://github.com/reed-nicolas/pyuartsi/tree/penguin26-spi-tsi) client with `--spi --spi_url ftdi://ftdi:2232:<serial>/2 --spi_freq 30000000`; to use UART-TSI again afterward, replug the FTDI USB |
| `SophiaLakeClockProgConfig` | Clock-chip I2C programmer, 50 MHz controller clock |
| `SophiaLakeClockProg10MHzConfig` | Clock-chip I2C programmer, 10 MHz controller clock |

The link frequency must divide 50 MHz evenly (50, 25, 10, 5, ...), except in
`SophiaLakeRadianceLink175Config` and the `SophiaLakePenguin26Link175` configs, which make their link clock with an MMCM.

## Radiance at 175 MHz

`SophiaLakeRadianceLink175Config` replaces the generic link pins with a PHY in
`PuffinLink.scala`: IOB flops on every FPGA output, a forwarded clock with
fine phase shift (17.01 ps steps), and a per-lane input delay and sample edge
on every chip output. Its settings registers are at `0x2_0000_0000` (offsets
in the `PuffinLink.scala` header) and can be read and written over UART-TSI.
The power-on settings (phase 46, rising edge, no input delay) are the center
of the window measured with a Radiance die on Puffin (phases -7 to 100 pass),
so the link needs no host setup. A different die or card needs its own phase
sweep, and its power-on phase set in `PuffinLinkRegsParams(phaseSteps)`.

`SophiaLakePenguin26Link175Config` is the same PHY for a penguin26 (Atlas) die,
which uses the FA26 pin map (`SophiaLakePins.fa26ChipLink`). Its power-on phase
is Radiance's 46 until a sweep on penguin26 gives its own window.

### Phase sweep

`fpga/scripts/sophialake/link_sweep.py` (needs `pyserial`) finds the phase
window and a receive sample point. Each trial resets the chip and the FPGA
system, then the chip reads FPGA DDR over JTAG (system bus access). Start an
openocd server for the chip's JTAG first, then:

```bash
python3 fpga/scripts/sophialake/link_sweep.py --port /dev/ttyUSB1 --ocd localhost:6666 \
    --reset-tcl srst-haltreq
```

The script leaves the chosen settings in the PHY and writes them to
`link_sweep.json`. Reprogramming the FPGA clears them: write them again with
`--apply link_sweep.json`, or set the reported phase in
`PuffinLinkRegsParams(phaseSteps)` and rebuild. A failing phase can take a
few seconds per trial, so a full sweep at 175 MHz takes about 10 minutes.

## Building

From `fpga/`:

```bash
make bitstream SUB_PROJECT=sophialake CONFIG=<Config> generated_src_name=<build-folder>
```

The bitstream ends up at
`<build-folder>/chipyard.fpga.sophialake.SophiaLakeHarness.<Config>/obj/SophiaLakeHarness.bit`.

To check a build:

```bash
B=<build-folder>/*/obj
grep -m1 -A6 "Design Timing Summary" $B/report/timing.txt | tail -1   # all slack values positive
grep ser_tl_clock $B/report/clocks.txt                                # 20 ns = 50 MHz, 100 ns = 10 MHz
grep -E "PULLDOWN|PULLUP" $B/report/io.txt                            # pull settings per pin
```

## Penguin26 fast builds (200 MHz link, 125 MHz FPGA bus, read-ahead buffer)

The chip's memory traffic to FPGA DDR is bound by latency x requests in flight (the chip keeps ~2 in
flight), not by link bandwidth. These builds cut the latency the chip sees, mainly by serving its
sequential reads from a small read-ahead buffer on the FPGA. Every build below was run on silicon
(chip 1.0 V / 500 MHz, link 200 MHz) with all programs loaded over SPI-TSI and passed: memlat 7/7, a
2-layer TinyLlama (all output hashes) including one run under forced link backpressure, the Atlas DMA
suite 8/8, and for the recommended builds a 5-run alternating repeatability test plus a soak.

### Prerequisite: fpga-shells patch

The MIG latency knobs and the `FPGA_TIMING_EFFORT=high` Vivado flow live in the fpga-shells submodule.
Apply the patch once (defaults are unchanged; existing configs produce identical RTL):

```bash
git -C fpga/fpga-shells apply ../patches/fpga-shells-penguin26-latency-and-effort.patch
```

### Recommended configs

| Config | Use | Notes |
|---|---|---|
| `P26H125HitAQCal` + `cdc-harden.xdc` | **demo** | all clock crossings 3-flop; DDR calib-complete synchronized; ~1.78x faster than `SophiaLakePenguin26Link200FastBus100SPIConfig` on TinyLlama |
| `P26C125HitAQ2Cal` + `cdc-harden.xdc` | performance | as above + 2-flop serial-PHY link<->bus synchronizers (~2 % faster); no numeric MTBF available for the 7a100t |
| `P26Z125LF16FBSA` | tuning / measurement | same speed class; line cache with runtime registers and counters at 0x2_0000_1000 (enable, read-ahead depth, fill limit) |

Build (from `fpga/`, `FPGA_TIMING_EFFORT=high`; the hardening XDC is appended to the generated
`extra.shell.xdc`, which the shell's Vivado scripts already read):

```bash
export FPGA_TIMING_EFFORT=high
C=P26H125HitAQCal; N=h125hitaqcdc2
make verilog SUB_PROJECT=sophialake CONFIG=$C generated_src_name=$N
cat scripts/sophialake/xdc/cdc-harden.xdc >> $N/chipyard.fpga.sophialake.SophiaLakeHarness.$C/chipyard.fpga.sophialake.SophiaLakeHarness.$C.extra.shell.xdc
make bitstream SUB_PROJECT=sophialake CONFIG=$C generated_src_name=$N
```

After programming: `phy_apply_spi.py 149 1 0 3` (phase 149, rx fall, tap 0, **rx_lat 3**), then reset
the chip and load programs over SPI-TSI.

### What each change does (measured on TinyLlama, one change at a time)

| change | where | effect |
|---|---|---|
| read-ahead line buffer (16 x 64 B; fetches the rest of the line + 2 lines ahead; writes from chip and SPI invalidate) | `LinePrefetcher.scala` / `LineCacheFast.scala` | −35 % (serves ~96 % of reads) |
| stream MIG reads (no AXI4Deinterleaver; MIG is Ordering=Strict) | fpga-shells `SophiaLakeMIGLatencyKey` | −131 ns per DDR access |
| no FPGA coherence hub (the FPGA has no caches) | `WithSbusToMbusDirect` | −26 ns |
| FPGA bus 100 → 125 MHz | `SophiaLakePenguin26FastBusXConfig(125, ...)` | −58 ns |
| no serial-TL flit queues | `WithSerialTLFlitBuffer(0)` | −2.3 % |
| no serial-TL client TLBuffer + no SBUS→MBUS request buffer | `PuffinSerialTL.scala`, `HitPathExperiments.scala` | −3.8 % |
| 2-flop serial-PHY synchronizers | `PuffinSerialTLOptions(phySync = 2)` | −2.1 % |
| 2-flop MIG crossing | `WithMIGLatency(crossingSync = 2)` | −0.5 % (not worth the CDC risk) |

Did not help: more or fewer hub trackers, bufferless trackers, larger read-ahead buffers (64/256 lines),
deeper read-ahead (depth 8 is slower), a CPU victim cache (CPU misses are mostly cold or invalidated by
writes), reordering responses on the return link (the link is already back-to-back when responses
compete), bus clocks of 111 or 142.9 MHz, and faster link clocks (see the 225 MHz note in
`PuffinLink.scala`).

### Diagnostics

`PuffinLink.scala` registers at 0x2_0000_0000 (SPI-TSI readable): linkStat 0x0CC (bit 19 overflow,
20 bad header, 21 backpressured; sticky), rxLat 0x0D4, soft reset 0x0D8 (write 0x5EED), throttle 0x0E8
(bits 3:0 block RX drain N/16 cycles, 7:4 block TX), counter snapshot 0x0F8 → counters at 0x100+4i
(TileLink decoder: Gets/Puts by size, in-flight histogram). With `WithPuffinLinkLatHist` (opt-in), Get
latency histograms (link cycles; version register 0x0F0) follow at 0x164. **Always test with the throttle
forcing backpressure**: an rx_lat that is wrong only corrupts framing when the receive queue pushes back.

### CDC notes

`scripts/sophialake/xdc/cdc-harden.xdc` sets ASYNC_REG on every rocket-chip synchronizer bit (without it,
synthesis packs some synchronizers into SRL shift registers) and bounds the skew of every AsyncQueue's
Gray pointers. `set_max_delay -datapath_only` would be overridden by the shell's whole-domain
`set_clock_groups -asynchronous`, so it is not used. `WithDDRCalibSync` (in the `*Cal` configs)
synchronizes the MIG's init_calib_complete into the bus clock domain; without it that signal crosses
unsynchronized. PuffinLink's rxCfg/rxLat writes cross unsynchronized: write them only while the link is
idle (as `phy_apply_spi.py` does right after programming).

## Bring-up flow

1. Load a clock-programmer bitstream and program the clock chip from the
   `SophiaLakeRegProg` notebook (UART-TSI on the FTDI port, 921600 baud).
2. Load an FA26 bitstream and run the serial-TL tests.

The clock chip keeps its settings when the FPGA is reprogrammed, but may
reset on a board power cycle. If so, repeat step 1.

## Clock-chip I2C

- SDA = D22, SCL = D19, LVCMOS18 (bank 16), internal pull-ups on.
- Controller base address `0x40000000`.
- Notebook `CONTROLLER_CLOCK_HZ`: `50_000_000` for `SophiaLakeClockProgConfig`,
  `10_000_000` for `SophiaLakeClockProg10MHzConfig`.
- Device writes are disabled in the notebook by default (`ALLOW_DEVICE_WRITES = False`).
- Before first use, check that SDA/SCL idle at about 1.8 V, not 3.3 V.

## R1/R6 pull-downs

Chip-board resistors R1 and R6 sit too close to the gold fingers and bend the
SODIMM socket pins, shorting them to GND. This likely explains why different
boards show different bad serial-TL pins. They are being removed.

R1/R6 were pull-downs on chip nets TL_IN_VLD and TL_OUT_RDY, which are FPGA pins
B22 (`out.valid`) and J17 (`in.ready`). The `*Pulldown*` configs add internal
pull-downs (~10 kΩ) on those two pins.

Caveat: B22 and J17 are FPGA outputs. The internal pull-down only applies after
configuration, when the FPGA is already driving them, so it does not cover the
pre-configuration window R1/R6 handled. Keep the chip in reset until the FPGA
is programmed.

## Bitstreams

Bitstreams are not stored in git. They are in the team Google Drive:
https://drive.google.com/drive/folders/1LGwTiMY8dXCNY129IZ1y5f6GlEnjyf1V?usp=drive_link

Built from the code in this folder on branch `fa26-bringup`:

| File | Config |
|---|---|
| `puffin-i2c-50mhz-pullup.bit` | `SophiaLakeClockProgConfig` |
| `puffin-i2c-10mhz-pullup.bit` | `SophiaLakeClockProg10MHzConfig` |
| `puffin-fa26-50mhz.bit` | `SophiaLakeFA26Config` |
| `puffin-fa26-10mhz.bit` | `SophiaLakeFA26Link10MHzConfig` |
| `puffin-fa26-50mhz-pd.bit` | `SophiaLakeFA26PulldownConfig` |
| `puffin-fa26-10mhz-pd.bit` | `SophiaLakeFA26Link10MHzPulldownConfig` |
