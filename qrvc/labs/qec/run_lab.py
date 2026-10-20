#!/usr/bin/env python3
"""Quantum error correction lab: sweep the physical error rate and measure logical errors.

Runs the three lab programs (unprotected qubit, encoded without correction, repetition code
with feedback correction) on the emulated RISC-V control processor, with bit-flip noise of
probability p per qubit during storage, and compares the measured logical error rate with
theory.

Usage:
  python labs/qec/run_lab.py                      # qrvc's emulator (fast, no extra tools)
  python labs/qec/run_lab.py --qemu               # classical code runs on QEMU instead
  python labs/qec/run_lab.py --board aries --port /dev/ttyUSB0 --shots 200   # on a real ARIES board
  python labs/qec/run_lab.py --gate-flip 0.01     # exercise: noisy gates as well
  python labs/qec/run_lab.py --shots 5000 --p 0.05 0.1 0.2
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from qrvc.compiler import compile_qasm, emulate_counts  # noqa: E402
from qrvc.errors import CompileError  # noqa: E402

PROGRAMS = [
    ("unprotected", "1_unprotected.qasm", "Unprotected qubit", lambda p: p),
    ("encoded", "2_encoded_no_correction.qasm", "Encoded, no correction", lambda p: p),
    ("corrected", "3_repetition_code.qasm", "Repetition code + feedback", lambda p: 3 * p**2 - 2 * p**3),
]
DEFAULT_P = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]


def logical_error_rate(counts: dict[str, int], r_bit: int) -> float:
    """Fraction of shots where the final result bit r is 0 (the program stores logical 1)."""
    total = sum(counts.values())
    wrong = sum(n for key, n in counts.items() if key[len(key) - 1 - r_bit] == "0")
    return wrong / total


def qemu_counts_factory(out, cross: str | None, qemu: str):
    """Build the firmware once and return a function (p, g, shots, seed) -> counts on QEMU."""
    import tempfile

    import qemu_run as qr
    tmp = tempfile.mkdtemp(prefix="qec-lab-")
    elf = qr.build_firmware(out, Path(tmp), qr.find_cross(cross))
    board = qr.QemuBoard(elf, qemu)
    dev = qr.QuantumDevice(out)

    def run(p, g, shots, seed):
        rng = np.random.default_rng(seed)
        counts: dict[str, int] = {}
        for _ in range(shots):
            dev.new_shot(rng)
            dev.emu.idle_flip, dev.emu.gate_flip = p, g
            bits, _ = qr.run_shot(board, dev)
            key = "".join(str(b) for b in reversed(bits))
            counts[key] = counts.get(key, 0) + 1
        return counts

    return run, board


def monitor_counts_factory(out, mon, cross: str):
    """Like qemu_counts_factory, on a board running the vegamon loader (one program at a time)."""
    import tempfile

    import qemu_run as qr
    fw_bin = qr.build_firmware(out, Path(tempfile.mkdtemp(prefix="qec-lab-")), cross, mon.board, qr.ecall_mode(mon))
    dev = qr.QuantumDevice(out)

    def run(p, g, shots, seed):
        board = qr.MonitorBoard(mon, fw_bin)
        rng = np.random.default_rng(seed)
        counts: dict[str, int] = {}
        try:
            for _ in range(shots):
                dev.new_shot(rng)
                dev.emu.idle_flip, dev.emu.gate_flip = p, g
                bits, _ = qr.run_shot(board, dev)
                key = "".join(str(b) for b in reversed(bits))
                counts[key] = counts.get(key, 0) + 1
        finally:
            board.close()
        return counts

    return run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p", type=float, nargs="+", default=DEFAULT_P, help="physical error rates to sweep")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--gate-flip", type=float, default=0.0, help="extra noise after every gate (exercise)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--qemu", action="store_true", help="run the classical code on QEMU (slower)")
    ap.add_argument("--cross", help="RISC-V cross-compiler prefix for --qemu")
    ap.add_argument("--qemu-bin", default="qemu-system-riscv32")
    ap.add_argument("--board", choices=["aries", "qemu-sim"],
                    help="run the classical code on a real board (aries, with --port) or the board flow in QEMU")
    ap.add_argument("--port", help="serial port of the board, e.g. /dev/ttyUSB0 or COM5")
    ap.add_argument("--csv", default=str(HERE / "results.csv"))
    args = ap.parse_args()
    mon = None
    if args.board:
        import tempfile

        import qemu_run as qr
        from vega_board import connect
        cross = qr.find_cross(args.cross)
        mon = connect(args.board, cross, Path(tempfile.mkdtemp(prefix="qec-board-")), args.port, args.qemu_bin)

    compiled = {}
    print("Compiling the lab programs for the rvq-ref target:")
    for key, fname, label, _ in PROGRAMS:
        out = compile_qasm((HERE / fname).read_text(), "rvq-ref", fname)
        compiled[key] = out
        s = out.stats()
        print(f"  {label:<28} {s['qubits']} qubits, {s['instructions']:>3} RISC-V instructions "
              f"({s['quantum_instructions']} quantum)")
    try:
        compile_qasm((HERE / "3_repetition_code.qasm").read_text(), "hisepq2")
    except CompileError as e:
        print(f"  (HiSEP-Q 2.0 cannot run the repetition code: {e.message.split(';')[0]})")

    runners, boards = {}, []
    for key, *_ in PROGRAMS:
        if mon is not None:
            runners[key] = monitor_counts_factory(compiled[key], mon, cross)
        elif args.qemu:
            run, board = qemu_counts_factory(compiled[key], args.cross, args.qemu_bin)
            runners[key] = run
            boards.append(board)
        else:
            runners[key] = (lambda out: lambda p, g, shots, seed:
                            emulate_counts(out, shots, seed, idle_flip=p, gate_flip=g))(compiled[key])

    engine = ({"aries": "the ARIES board's VEGA ET1031 core", "qemu-sim": "QEMU (board flow)"}[args.board]
              if args.board else "QEMU (independent RISC-V core)" if args.qemu else "qrvc emulator")
    noise = f"idle bit-flip p per qubit" + (f", plus gate bit-flip {args.gate_flip}" if args.gate_flip else "")
    print(f"\nLogical error rate, {args.shots} shots per point, on {engine}; noise: {noise}\n")
    hdr = f"{'p':>6} | " + " | ".join(f"{label:>26}" for _, _, label, _ in PROGRAMS) + " | theory (code)"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    disagreements = 0
    try:
        for p in args.p:
            cells, row = [], {"p": p}
            for i, (key, _, label, theory) in enumerate(PROGRAMS):
                out = compiled[key]
                r_bit = out.source.cregs["r"][0]
                counts = runners[key](p, args.gate_flip, args.shots, args.seed + i + int(p * 1000))
                pl = logical_error_rate(counts, r_bit)
                row[key] = pl
                if not args.gate_flip:  # theory assumes idle noise only
                    sigma = math.sqrt(max(theory(p) * (1 - theory(p)), 1e-12) / args.shots)
                    if abs(pl - theory(p)) > 4 * sigma + 1e-9:
                        disagreements += 1
                cells.append(f"{pl:>26.4f}")
            th = PROGRAMS[2][3](p)
            row["theory_code"] = th
            rows.append(row)
            print(f"{p:>6.3f} | " + " | ".join(cells) + (f" | {th:.4f}" if not args.gate_flip else " |      -"))
    finally:
        for b in boards:
            b.close()
        if mon is not None:
            mon.close()

    print()
    if args.gate_flip:
        print("Gate noise is on, so the simple theory column does not apply: compare the code with the")
        print("unprotected qubit instead, and find the error rate where the code stops helping.")
    elif disagreements:
        print(f"WARNING: {disagreements} measurement(s) differ from theory by more than 4 standard deviations.")
    else:
        print("All measurements agree with theory (within 4 standard deviations of sampling noise).")
    print("Theory: unprotected and encoded-only fail with probability p; the repetition code fails only")
    print("when two or more of its three qubits flip: 3p^2 - 2p^3. It helps whenever p < 0.5.")

    with open(args.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["p", "unprotected", "encoded", "corrected", "theory_code"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.csv}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ps = [r["p"] for r in rows]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for key, _, label, _ in PROGRAMS:
            ax.plot(ps, [r[key] for r in rows], "o-", label=label)
        if not args.gate_flip:
            fine = np.linspace(min(ps), max(ps), 200)
            ax.plot(fine, 3 * fine**2 - 2 * fine**3, "k--", lw=1, label="Theory: 3p² − 2p³")
        ax.set_xlabel("Physical error rate p (bit flip per qubit during storage)")
        ax.set_ylabel("Logical error rate")
        ax.set_title("Repetition code with feedback vs. unprotected qubit")
        ax.grid(alpha=0.3)
        ax.legend()
        png = Path(args.csv).with_suffix(".png")
        fig.tight_layout()
        fig.savefig(png, dpi=150)
        print(f"wrote {png}")
    except ImportError:
        print("(install matplotlib to also get a plot: pip install matplotlib)")
    return 1 if disagreements else 0


if __name__ == "__main__":
    raise SystemExit(main())
