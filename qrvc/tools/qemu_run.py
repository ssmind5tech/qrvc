#!/usr/bin/env python3
"""Run qrvc-compiled programs on a RISC-V core, emulated in QEMU or on a real board (trap-and-emulate).

The compiled program executes natively in QEMU (qemu-system-riscv32, 'virt' board).  Each custom
quantum instruction traps; the firmware in tools/qemu/ forwards it over the UART to this script,
which applies it to a statevector simulator and returns measurement results.  So every
classical instruction (control flow, loads/stores, branches on measurement results) is executed
by QEMU, an implementation of RISC-V that is independent of qrvc's own emulator.

Checks per circuit:
  * exact (terminal-measurement circuits): the gate sequence QEMU drives must produce the
    source circuit's statevector (fidelity 1), and measurement->bit mapping must match
  * sampling (all circuits): outcome distribution over --shots shots vs the reference

Real hardware: --board aries --port /dev/ttyUSB0 runs the same checks on a C-DAC ARIES board
(THEJAS32 / VEGA ET1031).  A small resident loader (tools/board/) is uploaded once through the
board's boot ROM; after that every circuit is loaded over the serial port, with no resets.
--board qemu-sim runs that exact loader flow in QEMU with the board's 250 KB memory limit.

Usage:
  python tools/qemu_run.py FILE_OR_DIR [...] [--shots 200] [--cross riscv64-unknown-elf-]
  python tools/qemu_run.py FILE_OR_DIR [...] --board aries --port /dev/ttyUSB0 [--shots 100]
"""
from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from qrvc.compiler import (compile_qasm, exact_distribution, normalise,  # noqa: E402
                           null_tvd_threshold, reference_measure_map, tvd)
from qrvc.emulator import Emulator  # noqa: E402
from qrvc.errors import CompileError  # noqa: E402
from qrvc.sim import StateVector, final_state, has_midcircuit_behaviour, sample  # noqa: E402

FW = HERE / "qemu"
sys.path.insert(0, str(HERE / "board"))
CROSS_CANDIDATES = ["riscv64-unknown-elf-", "riscv32-unknown-elf-", "riscv-none-elf-", "riscv64-linux-gnu-"]


def find_cross(user: str | None) -> str:
    for p in ([user] if user else CROSS_CANDIDATES):
        if shutil.which(p + "gcc"):
            return p
    sys.exit("No RISC-V cross compiler found. Install one (e.g. 'sudo apt install gcc-riscv64-unknown-elf') "
             "or pass --cross PREFIX")


QUANTUM_WORD = re.compile(r"^(\s*)\.4byte (0x[0-9a-fA-F]{8})(\s*#\s*q\..*)$", re.M)


def ecall_mode(mon) -> bool:
    """On a core that ignores custom opcodes but traps on ecall, each quantum instruction is preceded by ecall."""
    if mon is None:
        return False
    if os.environ.get("QRVC_FORCE_ECALL"):        # testing the ecall path on QEMU
        return True
    return not mon.caps.custom0_traps and mon.caps.ecall_traps


def build_firmware(out, workdir: Path, cross: str, board=None, ecall: bool = False) -> Path:
    """Build the trap-and-emulate firmware with the program linked in.  For a board, returns a raw .bin.
    ecall=True prefixes every quantum instruction with 'ecall' (the firmware reads the word after it)."""
    gas = out.gas("prog.qasm")
    if ecall:
        gas, n = QUANTUM_WORD.subn(r"\1ecall\n\1.4byte \2\3", gas)
        if n == 0 and out.stats().get("quantum_instructions"):
            raise RuntimeError("could not find the quantum instructions in the assembly")
    # the program's entry becomes qprog_start; its final halt loop returns to the firmware instead
    gas = gas.replace(".globl _start", ".globl qprog_start").replace("\n_start:", "\nqprog_start:")
    gas, n = re.subn(r"\bj __qrvc_halt\b", "j __qemu_done", gas)
    if n != 1:
        raise RuntimeError("could not find the program's halt loop")
    if out.source.n_clbits:
        gas = gas.replace("\n__qrvc_cbits:", "\n    .globl __qrvc_cbits\n__qrvc_cbits:")
    (workdir / "prog.S").write_text(gas)
    elf = workdir / "fw.elf"
    ld, extra_defs = FW / "link.ld", []
    if board is not None:
        from vega_board import app_linker_script, board_defines
        ld = workdir / "app.ld"
        ld.write_text(app_linker_script(board))
        extra_defs = board_defines(board)
    common = ["-mabi=ilp32", "-nostdlib", "-ffreestanding", "-O2", f"-DNCBITS={out.source.n_clbits}", *extra_defs,
              "-T", str(ld), str(FW / "crt.S"), str(FW / "fw.c"), str(workdir / "prog.S"),
              "-o", str(elf)]
    # newer toolchains need '_zicsr' for CSR instructions; older ones (GCC < 12, binutils < 2.38)
    # reject that name, and binutils < 2.39 lacks --no-warn-rwx-segments: try in order
    variants = [["-march=rv32im_zicsr", "-Wl,--no-warn-rwx-segments"], ["-march=rv32im_zicsr"], ["-march=rv32im"]]
    errors = []
    for extra in variants:
        res = subprocess.run([cross + "gcc", *extra, *common], capture_output=True, text=True)
        if res.returncode == 0:
            if board is not None:
                from vega_board import objcopy_bin
                return objcopy_bin(cross, elf)
            return elf
        errors.append(f"$ {cross}gcc {' '.join(extra)} ...\n{res.stderr.strip()}")
    raise RuntimeError("firmware build failed with every flag set:\n\n" + "\n\n".join(errors))


class QemuBoard:
    """A running QEMU instance with the firmware loaded; talks the line protocol over stdio."""

    def __init__(self, elf: Path, qemu: str, verbose: bool = False):
        self.verbose = verbose
        self.p = subprocess.Popen(
            [qemu, "-M", "virt", "-bios", "none", "-display", "none", "-monitor", "none",
             "-chardev", "stdio,id=c0,signal=off", "-serial", "chardev:c0", "-kernel", str(elf)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        line = self.readline()
        if line != "READY":
            raise RuntimeError(f"firmware did not start (got {line!r}); stderr: {self.p.stderr.read()[:300]}")

    def readline(self) -> str:
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("QEMU exited unexpectedly: " + self.p.stderr.read()[:300])
        line = line.strip()
        if self.verbose:
            print("  <", line, file=sys.stderr)
        return line

    def send(self, s: str) -> None:
        if self.verbose:
            print("  >", s, file=sys.stderr)
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def close(self) -> None:
        try:
            self.send("X")
            self.p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.p.kill()


class MonitorBoard:
    """The same line protocol, on a board (or the QEMU stand-in) running the vegamon loader."""

    def __init__(self, mon, fw_bin: Path):
        self.mon = mon
        mon.run(fw_bin)
        mon.expect("READY", timeout=10)

    def readline(self) -> str:
        return self.mon.readline(timeout=60)

    def send(self, s: str) -> None:
        self.mon.send(s)

    def close(self) -> None:
        try:
            self.send("X")
            self.mon.expect("RET", timeout=10)
        except Exception:  # noqa: BLE001  - a fault already returned to the loader; resync
            self.mon.hello()


class QuantumDevice:
    """Plays the qubits: decodes trapped words with the target description and applies them."""

    def __init__(self, out):
        self.out = out
        self.emu = Emulator(out.asm, out.target, out.source.n_qubits)  # reused for decode + semantics
        self.specs = list(out.target.instrs.values())
        for spec in self.specs:  # the firmware forwards x[rs1]/x[rs2] from the standard field positions
            for f in spec.fields:
                if f.source == "rs1" and (f.hi, f.lo) != (19, 15) or f.source == "rs2" and (f.hi, f.lo) != (24, 20):
                    raise RuntimeError(f"{spec.mnemonic}: register operands must use the standard rs1/rs2 fields")

    def new_shot(self, rng, defer=False, probe=None):
        self.emu.sv = StateVector(self.out.source.n_qubits, rng)
        self.emu.meas = []
        self.emu.defer = defer or probe is not None
        self.emu.probe = probe

    def execute(self, word: int, rs1_val: int, rs2_val: int) -> tuple[int, int]:
        for spec in self.specs:
            if spec.matches(word):
                ops = spec.decode(word)
                if "rs1" in ops:
                    self.emu.regs[ops["rs1"]] = rs1_val
                if "rs2" in ops:
                    self.emu.regs[ops["rs2"]] = rs2_val
                self.emu.exec_custom(spec, ops)
                if spec.kind == "measure" and ops.get("rd"):
                    return ops["rd"], self.emu.regs[ops["rd"]]
                return 0, 0
        raise RuntimeError(f"unknown custom instruction {word:08x}")


def run_shot(board: QemuBoard, dev: QuantumDevice) -> tuple[list[int], int]:
    board.send("S")
    traps = 0
    while True:
        line = board.readline()
        if line.startswith("Q "):
            w, a, b = (int(x, 16) for x in line[2:].split())
            rd, val = dev.execute(w, a, b)
            board.send(f"{rd:02x}{val & 0xFFFFFFFF:08x}")
            traps += 1
        elif line.startswith("D"):
            return [int(c) for c in line[2:].strip()], traps
        elif line.startswith("E "):
            raise RuntimeError(f"unexpected exception on the RISC-V core: {line}")


def key(bits: list[int]) -> str:
    return "".join(str(b) for b in reversed(bits))


def check_file(path: Path, args, cross: str, mon=None) -> tuple[str, str]:
    src = path.read_text(encoding="utf-8", errors="replace")
    try:
        out = compile_qasm(src, args.target, str(path))
    except CompileError as e:
        return "UNSUPPORTED", str(e).split("error: ", 1)[-1]
    if out.target.codegen != "scalar":
        return "UNSUPPORTED", "this harness runs scalar targets (HiSEP-Q opcodes overlap real RVV instructions)"
    if out.source.n_qubits > args.max_qubits:
        return "SKIP", f"{out.source.n_qubits} qubits > --max-qubits"
    rng = np.random.default_rng(args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        if mon is None:
            board = QemuBoard(build_firmware(out, Path(tmp), cross), args.qemu, args.verbose)
        else:
            board = MonitorBoard(mon, build_firmware(out, Path(tmp), cross, mon.board, ecall_mode(mon)))
        dev = QuantumDevice(out)
        try:
            t0 = time.perf_counter()
            notes = []
            exact_ok = True
            src_c = out.source
            if not has_midcircuit_behaviour(src_c):
                # exact 1: run once with measurements deferred; compare the resulting statevector
                dev.new_shot(rng, defer=True)
                run_shot(board, dev)
                fid = float(abs(np.vdot(final_state(src_c), dev.emu.sv.vector())) ** 2)
                # exact 2: measurement->bit mapping via binary-coded probe results
                runs, nbits, b = [], 1, 0
                while b < nbits:
                    dev.new_shot(rng, probe=lambda i, b=b: ((i + 1) >> b) & 1)
                    bits, _ = run_shot(board, dev)
                    events = list(dev.emu.meas)
                    runs.append(bits)
                    nbits = max(1, (len(events) + 1).bit_length())
                    b += 1
                emap = {}
                for c in range(src_c.n_clbits):
                    v = sum(r[c] << k for k, r in enumerate(runs))
                    if v:
                        emap[c] = events[v - 1][0]
                map_ok = emap == reference_measure_map(src_c)
                exact_ok = abs(fid - 1) < 1e-9 and map_ok
                notes.append(f"fidelity={fid:.12f} mapping={'ok' if map_ok else 'DIFFERS'}")
            counts: dict[str, int] = {}
            traps = 0
            for _ in range(args.shots):
                dev.new_shot(rng)
                bits, traps = run_shot(board, dev)
                counts[key(bits)] = counts.get(key(bits), 0) + 1
            ref = exact_distribution(src_c)
            if ref is None:
                ref_shots = max(args.shots, 2000)  # the reference simulator is cheap: sample it more
                ref = normalise(sample(src_c, ref_shots, args.seed + 1))
                thr = null_tvd_threshold(ref, args.shots, n_ref=ref_shots)
            else:
                thr = null_tvd_threshold(ref, args.shots)
            d = tvd(ref, normalise(counts))
            conclusive = thr < 0.5
            ok = exact_ok and (d <= thr or (not conclusive and notes))
            notes.append(f"TVD={d:.3f}/{thr:.3f}{'' if conclusive else ' (informational)'}")
            notes.append(f"{traps} traps/shot, {time.perf_counter() - t0:.1f}s")
            status = ("PASS" if notes and not has_midcircuit_behaviour(src_c) else "PASS~") if ok else "MISMATCH"
            return status, "  ".join(notes)
        finally:
            board.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("-t", "--target", default="rvq-ref")
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--cross", help="cross-compiler prefix, e.g. riscv64-unknown-elf-")
    ap.add_argument("--qemu", default="qemu-system-riscv32")
    ap.add_argument("--max-qubits", type=int, default=16)
    ap.add_argument("--skip-transpiled", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the UART traffic")
    ap.add_argument("--board", default="qemu", choices=["qemu", "qemu-sim", "aries"],
                    help="qemu: QEMU directly (default); aries: a real ARIES board over --port; "
                         "qemu-sim: the board flow in QEMU")
    ap.add_argument("--port", help="serial port of the board, e.g. /dev/ttyUSB0 or COM5")
    ap.add_argument("--reupload", action="store_true", help="upload the loader again even if one is running")
    args = ap.parse_args()
    if args.board != "aries" and not shutil.which(args.qemu):
        sys.exit(f"'{args.qemu}' not found. Install QEMU (e.g. 'sudo apt install qemu-system-misc') or pass --qemu PATH")
    cross = find_cross(args.cross)
    mon = None
    if args.board != "qemu":
        from vega_board import connect
        mon = connect(args.board, cross, Path(tempfile.mkdtemp(prefix="qrvc-board-")), args.port, args.qemu,
                      args.verbose, args.reupload)
        if not mon.caps.custom0_traps and not mon.caps.ecall_traps:
            mon.close()
            sys.exit("This core traps neither on custom-0 instructions nor on ecall, so qrvc programs cannot be "
                     "emulated on it.")
        if ecall_mode(mon):
            print("note: this core ignores custom-0 instructions, so each quantum instruction is sent to the host "
                  "as 'ecall' + the instruction word; all classical code still runs natively on the core")

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(p.rglob("*.qasm")) if p.is_dir() else [p]
    if args.skip_transpiled:
        files = [f for f in files if not f.stem.endswith("_transpiled")]
    tally: dict[str, int] = {}
    for f in files:
        try:
            status, detail = check_file(f, args, cross, mon)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            status, detail = "ERROR", msg.splitlines()[0][:150]
            if "firmware build failed" in msg:
                print(msg, file=sys.stderr)
        tally[status] = tally.get(status, 0) + 1
        print(f"{f.stem[:30]:<30} {status:<11} {detail}", flush=True)
    if mon is not None:
        mon.close()
    print("\n" + "   ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    return 1 if tally.get("MISMATCH") or tally.get("ERROR") else 0


if __name__ == "__main__":
    raise SystemExit(main())
