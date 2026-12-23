#!/usr/bin/env python3
"""Phase sweep of the SophiaLake registered serial-TL link PHY (PuffinLink.scala).

Finds the forwarded-clock phase window and a receive sample point for a chip on a SODIMM card,
then sets them in the PHY. Needs a bitstream with PuffinLink (for example
SophiaLakeRadianceLink175Config), the chip clock running, and an openocd server for the chip's
JTAG with its Tcl port open.

Each trial:
  1. Hold the chip in reset (SRST), write the PHY settings, soft-reset the FPGA system.
  2. Reset and halt the chip (--reset-tcl).
  3. The chip reads FPGA DDR over its system bus (SBA): the request goes chip->FPGA, the data
     FPGA->chip. The host compares the words with what it wrote into FPGA DDR over UART-TSI.
A read with no answer or with wrong data fails the trial. The next trial resets both sides.
The sweep writes FPGA DDR at 0x80000000 (one word) and from 0x80100000 (64 KiB). It sets the
openocd riscv command timeout to 2 s and leaves it so. If it stops on an error (openocd or
UART-TSI with no answer), it puts back the PHY settings it started with.

Steps:
  phase   every --phase-step steps over one link period, with the receive edges at tap 0
  rx      receive edge and delay tap at the chosen phase (same setting on every lane)
  verify  the chosen settings, --verify trials; then the settings stay in the PHY

The PHY keeps its settings over a soft reset and loses them when the FPGA is reprogrammed. To
make a setting the power-on value, set PuffinLinkRegsParams(phaseSteps) and rebuild.

Limits:
  - Chip->FPGA data lanes are not checked: a chip write lands in the chip's L2 first. Errors on
    the chip->FPGA header and address lanes show as wrong data or a hang.
  - rx_lat is not swept: it matters only when the FPGA refuses a chip word, which SBA reads do
    not cause. 125 MHz needs rx_lat 3 (power-on value 2); set it with --rx-lat.

Needs pyserial. Example:
  link_sweep.py --port /dev/ttyUSB1 --ocd localhost:6666 --reset-tcl srst-haltreq
"""

import argparse
import fcntl
import json
import random
import socket
import struct
import sys
import termios
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import serial

# PHY registers (PuffinLink.scala header).
PHY_BASE = 0x2_0000_0000
PHY_MAGIC = 0x5750_5242
REG = {"id": 0x000, "clk_inv": 0x0C8, "link_stat": 0x0CC, "ps_target": 0x0D0, "rx_lat": 0x0D4,
       "soft_reset": 0x0D8, "link_info": 0x0E4}
RX_CFG = 0x500                   # + 4 * lane: bits 4:0 delay tap, bits 6:5 sample edge
N_RX = 33                        # in.bits[31:0], in.valid (out.ready, lane 33, is left alone)
SOFT_RESET_MAGIC = 0x5EED
SOFT_RESET_WAIT_S = 0.05         # the harness waits about 1.3 ms, then holds reset for 82 us
STAT_LOCKED, STAT_BUSY, STAT_IDELAY_RDY, STAT_PRESENT = 1 << 16, 1 << 17, 1 << 18, 1 << 31

EDGE_RISE, EDGE_FALL, EDGE_FALL_PREV = 0, 1, 2
EDGES = (EDGE_RISE, EDGE_FALL, EDGE_FALL_PREV)
EDGE_NAME = {EDGE_RISE: "rise n", EDGE_FALL: "fall n", EDGE_FALL_PREV: "fall n-1"}
N_TAPS = 32
TAP_PS = 78.125                  # IDELAYE2 tap with a 200 MHz reference (about 210 MHz: 74 ps)
PHASE_STEPS_PER_VCO = 56         # MMCM fine phase shift: 1/56 of the VCO period per step

# Serial-TL packs a data beat 3 bits into the 32-bit flit: data bit d of a 64-bit beat travels
# on lane (d + 3) mod 32 (measured on Puffin with a stuck lane 11: data bits 8 and 40 failed).
LANE_OFFSET = 3

# FPGA DDR, as the host (UART-TSI) and the chip see it.
DDR_BASE = 0x8000_0000
J_SELF = 0x0000_006F             # `j .`: a hart that fetches from DDR parks here
TEST_BASE = 0x8010_0000
SLICE_WORDS = 256                # words per trial; each trial reads a new slice, so the chip
N_SLICES = 64                    # cache cannot answer from an earlier trial

OCD_COMMAND_TIMEOUT_S = 2

RESET_PRESETS = {
    "reset-halt": "reset halt",
    # Holds dmcontrol.haltreq across SRST: needed where `reset halt` fails (Radiance on Puffin).
    "srst-haltreq": "riscv dmi_write 0x10 0x80000001; adapter assert srst; sleep 1000; "
                    "riscv dmi_write 0x10 0x80000001; adapter deassert srst; sleep 100; "
                    "riscv dmi_write 0x10 0x80000001; sleep 50; riscv dmi_write 0x10 0x10000001; "
                    "riscv dmi_write 0x10 0x00000001; halt",
}


class SweepError(Exception):
    """A setup step failed: the sweep cannot go on."""


class TrialFailed(Exception):
    """The chip read did not complete or did not reach the halted state."""


# Linux termios2: any baud rate with BOTHER.
TCGETS2, TCSETS2, BOTHER, CBAUD = 0x802C542A, 0x402C542B, 0o010000, 0o010017
TERMIOS2 = "4IB19B2I"


def open_serial(port: str, baud: int, timeout: float) -> serial.Serial:
    """serial.Serial, with a fallback for a non-standard baud (for example 12 Mbaud) on Linux,
    where pyserial 3.5 fails with EINVAL: open at 38400, then set the rate with TCSETS2."""
    try:
        return serial.Serial(port, baud, timeout=timeout)
    except termios.error:
        if not sys.platform.startswith("linux"):
            raise
    ser = serial.Serial(port, 38400, timeout=timeout)
    buf = bytearray(struct.calcsize(TERMIOS2))
    fcntl.ioctl(ser.fileno(), TCGETS2, buf)
    fields = list(struct.unpack(TERMIOS2, buf))
    fields[2] = (fields[2] & ~CBAUD) | BOTHER
    fields[-2:] = [baud, baud]
    fcntl.ioctl(ser.fileno(), TCSETS2, struct.pack(TERMIOS2, *fields))
    fcntl.ioctl(ser.fileno(), TCGETS2, buf)
    if tuple(struct.unpack(TERMIOS2, buf)[-2:]) != (baud, baud):
        ser.close()
        raise SweepError(f"{port}: cannot set {baud} baud")
    return ser


class Tsi:
    """UART-TSI host: FPGA-local reads and writes (PHY registers, FPGA DDR)."""

    CMD_READ, CMD_WRITE = 0, 1
    CHUNK = 4096

    def __init__(self, port: str, baud: int) -> None:
        # Do not change port settings later: on the fallback path pyserial would set 38400 again.
        self.ser = open_serial(port, baud, timeout=3.0)
        self.ser.reset_input_buffer()

    def _header(self, cmd: int, addr: int, n_bytes: int) -> None:
        self.ser.write(struct.pack("<IQQ", cmd, addr, n_bytes // 4 - 1))

    def read_bytes(self, addr: int, n_bytes: int) -> bytes:
        out = b""
        for off in range(0, n_bytes, self.CHUNK):
            size = min(self.CHUNK, n_bytes - off)
            self._header(self.CMD_READ, addr + off, size)
            data = self.ser.read(size)
            if len(data) != size:
                raise SweepError(f"UART-TSI read {addr + off:#x}: {len(data)} of {size} bytes "
                                 "(wrong port or baud rate, or UART-TSI is wedged: reprogram the FPGA)")
            out += data
        return out

    def write_bytes(self, addr: int, data: bytes) -> None:
        for off in range(0, len(data), self.CHUNK):
            chunk = data[off:off + self.CHUNK]
            self._header(self.CMD_WRITE, addr + off, len(chunk))
            self.ser.write(chunk)
        self.ser.flush()

    def read_word(self, addr: int) -> int:
        return struct.unpack("<I", self.read_bytes(addr, 4))[0]

    def write_word(self, addr: int, value: int) -> None:
        self.write_bytes(addr, struct.pack("<I", value & 0xFFFF_FFFF))


class Ocd:
    """Client for the Tcl port of the chip's openocd server."""

    def __init__(self, host: str, port: int, timeout: float = 30.0) -> None:
        self.addr, self.timeout = (host, port), timeout
        self.sock: socket.socket | None = None

    def cmd(self, text: str) -> str:
        if self.sock is None:
            try:
                self.sock = socket.create_connection(self.addr, timeout=self.timeout)
            except OSError as error:
                raise SweepError(f"no openocd Tcl server at {self.addr[0]}:{self.addr[1]}: {error}") from error
        try:
            self.sock.sendall(text.encode() + b"\x1a")
            buf = b""
            while not buf.endswith(b"\x1a"):
                chunk = self.sock.recv(1 << 16)
                if not chunk:
                    raise SweepError("openocd closed the Tcl connection")
                buf += chunk
        except TimeoutError as error:
            self.sock.close()
            self.sock = None
            raise SweepError(f"openocd: no answer to '{text[:40]}' in {self.timeout:.0f} s") from error
        return buf[:-1].decode().strip()

    def read_words(self, addr: int, n_words: int) -> list[int]:
        out = self.cmd(f"read_memory {addr:#x} 32 {n_words}")
        try:
            words = [int(x, 16) for x in out.split()]
        except ValueError as error:
            raise TrialFailed(f"read_memory {addr:#x}: {out[:80]}") from error
        if len(words) != n_words:
            raise TrialFailed(f"read_memory {addr:#x}: {len(words)} of {n_words} words")
        return words


@dataclass(frozen=True)
class Timing:
    """Link clock and MMCM VCO, from the link_info register."""
    link_mhz: float
    vco_mhz: float

    @property
    def period_ps(self) -> float:
        return 1e6 / self.link_mhz

    @property
    def steps(self) -> int:
        """Phase steps per link period."""
        return round(PHASE_STEPS_PER_VCO * self.vco_mhz / self.link_mhz)

    @property
    def step_ps(self) -> float:
        return self.period_ps / self.steps

    def sample_ps(self, edge: int, tap: int) -> float:
        """Receive sample time against rising edge n (taps sample earlier)."""
        offset = {EDGE_RISE: 0.0, EDGE_FALL: 0.5, EDGE_FALL_PREV: -0.5}[edge]
        return offset * self.period_ps - tap * TAP_PS


@dataclass(frozen=True)
class Settings:
    phase: int                       # forwarded-clock phase, signed fine-shift steps
    rx_edge: int = EDGE_RISE
    rx_tap: int = 0
    clk_inv: int = 0
    rx_lat: int = 2

    def label(self, tm: Timing) -> str:
        return (f"phase {self.phase:4d} ({self.phase * tm.step_ps:6.0f} ps) "
                f"rx {EDGE_NAME[self.rx_edge]} tap {self.rx_tap}")


class Phy:
    """The PHY settings registers, over UART-TSI."""

    def __init__(self, tsi: Tsi) -> None:
        self.tsi = tsi
        self.timing = self._check_present()

    def read(self, name: str) -> int:
        return self.tsi.read_word(PHY_BASE + REG[name])

    def write(self, name: str, value: int) -> None:
        self.tsi.write_word(PHY_BASE + REG[name], value)

    def _check_present(self) -> Timing:
        ident = self.read("id")
        if ident != PHY_MAGIC:
            raise SweepError(f"PHY id {ident:#x} != {PHY_MAGIC:#x}: wrong bitstream or baud rate")
        stat = self.read("link_stat")
        for bit, what in ((STAT_PRESENT, "PHY present"), (STAT_LOCKED, "link MMCM locked"),
                          (STAT_IDELAY_RDY, "IDELAYCTRL ready")):
            if not stat & bit:
                raise SweepError(f"link_stat {stat:#x}: not {what}")
        info = self.read("link_info")
        return Timing(link_mhz=(info & 0xFFFF) / 10, vco_mhz=float(info >> 16))

    def current(self) -> Settings:
        phase = self.read("ps_target") & 0xFFFF
        rx = self.tsi.read_word(PHY_BASE + RX_CFG)
        return Settings(phase=phase - 0x1_0000 if phase & 0x8000 else phase, rx_edge=rx >> 5 & 3,
                        rx_tap=rx & 0x1F, clk_inv=self.read("clk_inv") & 1, rx_lat=self.read("rx_lat") & 7)

    def apply(self, s: Settings, timeout: float = 2.0) -> None:
        """Write every setting, then wait until the MMCM reaches the phase."""
        self.write("clk_inv", s.clk_inv)
        self.write("rx_lat", s.rx_lat)
        word = s.rx_tap & 0x1F | (s.rx_edge & 3) << 5
        self.tsi.write_bytes(PHY_BASE + RX_CFG, struct.pack(f"<{N_RX}I", *[word] * N_RX))
        self.write("ps_target", s.phase & 0xFFFF)
        deadline = time.monotonic() + timeout
        while True:
            stat = self.read("link_stat")
            now = (stat & 0xFFFF) - (0x1_0000 if stat & 0x8000 else 0)
            if now == s.phase and not stat & STAT_BUSY:
                return
            if time.monotonic() > deadline:
                raise SweepError(f"MMCM phase stuck at {now} (target {s.phase})")
            time.sleep(0.005)

    def soft_reset(self) -> None:
        """Reset the FPGA system (link datapath, serdes, buses); the settings stay."""
        self.write("soft_reset", SOFT_RESET_MAGIC)
        time.sleep(SOFT_RESET_WAIT_S)
        self.tsi.ser.reset_input_buffer()
        if self.read("id") != PHY_MAGIC:
            raise SweepError("UART-TSI does not answer after the soft reset")


@dataclass
class Trial:
    settings: Settings
    bad_lanes: list[int] | None = None   # FPGA->chip lanes with data errors; None: no data
    error: str = ""                      # a read that did not complete

    @property
    def passed(self) -> bool:
        return self.bad_lanes == []

    def mark(self) -> str:
        if self.passed:
            return "pass"
        return f"fail: {self.error}" if self.error else f"bad lanes {self.bad_lanes}"


class Bench:
    def __init__(self, tsi: Tsi, phy: Phy, ocd: Ocd, reset_tcl: str, seed: int) -> None:
        self.tsi, self.phy, self.ocd, self.reset_tcl = tsi, phy, ocd, reset_tcl
        self.tm = phy.timing
        self.trials: list[Trial] = []
        self.slices = make_slices(seed)
        # A read with no answer then fails in openocd after 2 s instead of blocking.
        self.ocd.cmd(f"riscv set_command_timeout_sec {OCD_COMMAND_TIMEOUT_S}")
        self.tsi.write_word(DDR_BASE, J_SELF)
        data = b"".join(struct.pack(f"<{SLICE_WORDS}I", *s) for s in self.slices)
        self.tsi.write_bytes(TEST_BASE, data)
        if self.tsi.read_bytes(TEST_BASE, len(data)) != data:
            raise SweepError("FPGA DDR read-back over UART-TSI fails")

    def run(self, s: Settings) -> Trial:
        trial = Trial(s)
        k = len(self.trials) % N_SLICES
        addr = TEST_BASE + 4 * SLICE_WORDS * k
        try:
            self.ocd.cmd("adapter assert srst")
            self.phy.apply(s)
            self.phy.soft_reset()
            self.ocd.cmd(self.reset_tcl)
            state = self.ocd.cmd("[target current] curstate")
            if state != "halted":
                raise TrialFailed(f"chip {state} after the reset")
            self.ocd.cmd("riscv set_mem_access sysbus")
            got = self.ocd.read_words(addr, SLICE_WORDS)
            trial.bad_lanes = bad_lanes(addr, self.slices[k], got)
        except TrialFailed as error:
            trial.error = str(error)
        self.trials.append(trial)
        print(f"  {s.label(self.tm)}  {trial.mark()}", flush=True)
        return trial


def make_slices(seed: int) -> list[list[int]]:
    """Per slice: walking 1 and walking 0 over 32 bits, then random words."""
    rng = random.Random(seed)
    walk = [1 << b for b in range(32)] + [~(1 << b) & 0xFFFF_FFFF for b in range(32)]
    return [walk + [rng.getrandbits(32) for _ in range(SLICE_WORDS - len(walk))] for _ in range(N_SLICES)]


def bad_lanes(addr: int, expect: list[int], got: list[int]) -> list[int]:
    lanes = set()
    for i, (e, g) in enumerate(zip(expect, got)):
        beat_shift = 32 if (addr + 4 * i) & 4 else 0
        diff = e ^ g
        lanes |= {(b + beat_shift + LANE_OFFSET) % 32 for b in range(32) if diff >> b & 1}
    return sorted(lanes)


def widest_run_center(passing: list[bool]) -> int | None:
    """Index at the center of the longest circular run of True."""
    n = len(passing)
    if all(passing):
        return 0
    if not any(passing):
        return None
    start = passing.index(False)
    best, best_len, run_start, run_len = 0, 0, 0, 0
    for i in range(1, n + 1):
        j = (start + i) % n
        if passing[j]:
            if run_len == 0:
                run_start = j
            run_len += 1
            if run_len > best_len:
                best, best_len = run_start, run_len
        else:
            run_len = 0
    return (best + best_len // 2) % n


def phase_sweep(bench: Bench, base: Settings, step: int) -> list[Trial]:
    """One trial per phase; a phase passes if any receive edge at tap 0 passes. The receive eye
    moves with the phase (the chip launches on the forwarded clock), so the edge that passes
    changes along the sweep. The last passing edge is tried first."""
    tm = bench.tm
    print(f"phase sweep: {tm.steps // step} points, step {step} ({step * tm.step_ps:.0f} ps)")
    out, edge = [], base.rx_edge
    for p in range(-(tm.steps // 2) + 1, tm.steps // 2 + 1, step):
        for e in (edge,) + tuple(x for x in EDGES if x != edge):
            trial = bench.run(replace(base, phase=p, rx_edge=e, rx_tap=0))
            if trial.passed:
                edge = e
                break
        out.append(trial)
    return out


def rx_sweep(bench: Bench, base: Settings, tap_step: int) -> Settings:
    """Every edge and tap at the chosen phase; picks the passing sample point farthest (in time,
    circularly) from every failing one."""
    tm = bench.tm
    print(f"receive sweep at phase {base.phase}: 3 edges x taps 0..{N_TAPS - 1} step {tap_step}")
    points = [(tm.sample_ps(e, tap) % tm.period_ps, bench.run(replace(base, rx_edge=e, rx_tap=tap)))
              for e in EDGES for tap in range(0, N_TAPS, tap_step)]
    fails = [t for t, trial in points if not trial.passed]
    good = [(t, trial) for t, trial in points if trial.passed]
    if not good:
        raise SweepError("no receive setting passes at the chosen phase")

    def margin(t: float) -> float:
        return min((min((t - f) % tm.period_ps, (f - t) % tm.period_ps) for f in fails), default=tm.period_ps)

    t_best, best = max(good, key=lambda p: margin(p[0]))
    print(f"  receive window margin {margin(t_best):.0f} ps at {EDGE_NAME[best.settings.rx_edge]} "
          f"tap {best.settings.rx_tap}")
    return best.settings


def window_map(trials: list[Trial]) -> str:
    return "".join("." if t.passed else "X" for t in trials)


def sweep(bench: Bench, args: argparse.Namespace) -> dict:
    tm = bench.tm
    start = bench.phy.current()
    base = replace(start, rx_lat=args.rx_lat if args.rx_lat is not None else start.rx_lat,
                   clk_inv=args.clk_inv if args.clk_inv is not None else start.clk_inv)
    print(f"link {tm.link_mhz} MHz, VCO {tm.vco_mhz} MHz: {tm.steps} phase steps of {tm.step_ps:.2f} ps")
    print(f"current settings: {start.label(tm)}, clk_inv {start.clk_inv}, rx_lat {start.rx_lat}")
    result: dict = {"link_mhz": tm.link_mhz, "vco_mhz": tm.vco_mhz, "step_ps": tm.step_ps,
                    "start": asdict(start), "start_trial": bench.run(base).mark()}

    trials = phase_sweep(bench, base, args.phase_step)
    passing = [t.passed for t in trials]
    print(f"  phase {trials[0].settings.phase} .. {trials[-1].settings.phase}: {window_map(trials)}")
    result["phase"] = [{"phase": t.settings.phase, "rx_edge": t.settings.rx_edge, "result": t.mark()}
                       for t in trials]
    center = widest_run_center(passing)
    if center is None:
        print("no phase passes: check the chip clock, reset and pin map. Settings restored.")
        bench.phy.apply(start)
        result["passed"] = False
        return result
    run_len = max_run(passing)
    chosen = trials[center].settings
    print(f"window: {run_len} points ({run_len * args.phase_step * tm.step_ps:.0f} ps of "
          f"{tm.period_ps:.0f} ps); center {chosen.label(tm)}")
    result["window_ps"] = run_len * args.phase_step * tm.step_ps

    if args.tap_step:
        chosen = rx_sweep(bench, chosen, args.tap_step)

    print(f"verify {chosen.label(tm)}: {args.verify} trials")
    checks = [bench.run(chosen) for _ in range(args.verify)]
    result["settings"] = asdict(chosen)
    result["passed"] = all(t.passed for t in checks)
    print(f"{'PASS' if result['passed'] else 'FAIL'}: settings stay in the PHY until the FPGA is "
          f"reprogrammed. Power-on value: PuffinLinkRegsParams(phaseSteps = {chosen.phase})")
    return result


def max_run(passing: list[bool]) -> int:
    if all(passing):
        return len(passing)
    best = run = 0
    for p in passing + passing:
        run = run + 1 if p else 0
        best = max(best, run)
    return best


def restore(phy: Phy, start: Settings) -> None:
    """After a stop on an error: put back the settings the sweep started with, if UART-TSI
    still answers."""
    try:
        phy.apply(start)
        print(f"settings restored: {start.label(phy.timing)}", file=sys.stderr)
    except (SweepError, serial.SerialException) as error:
        print(f"settings not restored ({error}): reprogram the FPGA", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="UART-TSI serial port of the carrier FPGA")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--ocd", default="localhost:6666", help="chip openocd Tcl server, host:port")
    ap.add_argument("--reset-tcl", default="reset-halt",
                    help=f"chip reset Tcl, or a preset: {', '.join(RESET_PRESETS)}")
    ap.add_argument("--phase-step", type=int, default=4, help="phase sweep step, fine-shift steps")
    ap.add_argument("--tap-step", type=int, default=4, help="receive sweep tap step; 0 skips the sweep")
    ap.add_argument("--verify", type=int, default=3, help="trials at the chosen settings")
    ap.add_argument("--rx-lat", type=int, choices=range(8), help="rx_lat to use (default: keep)")
    ap.add_argument("--clk-inv", type=int, choices=(0, 1), help="clk_inv to use (default: keep)")
    ap.add_argument("--apply", type=Path, metavar="JSON",
                    help="write the settings of an earlier result file to the PHY, then exit")
    ap.add_argument("--tap-ps", type=float, default=None,
                    help="IDELAY tap in ps (default 78.125 for a 200 MHz IDELAYCTRL reference; 52.083 at 300 MHz)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("link_sweep.json"), help="result file")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.tap_ps:
        global TAP_PS
        TAP_PS = args.tap_ps
    host, _, port = args.ocd.rpartition(":")
    try:
        tsi = Tsi(args.port, args.baud)
        phy = Phy(tsi)
        if args.apply:
            settings = Settings(**json.loads(args.apply.read_text())["settings"])
            phy.apply(settings)
            print(f"applied {settings.label(phy.timing)}, clk_inv {settings.clk_inv}, rx_lat {settings.rx_lat}")
            return 0
        ocd = Ocd(host or "localhost", int(port))
        bench = Bench(tsi, phy, ocd, RESET_PRESETS.get(args.reset_tcl, args.reset_tcl), args.seed)
        start = phy.current()
        try:
            result = sweep(bench, args)
        except SweepError:
            restore(phy, start)
            raise
    except (SweepError, serial.SerialException) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    args.out.write_text(json.dumps(result, indent=1))
    print(f"result: {args.out}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
