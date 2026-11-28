"""Command-line interface.

  qrvc compile  FILE.qasm [-t TARGET] [-o OUT] [--emit gas|lst|hex|bin] [-O0|-O1] [--stats]
  qrvc verify   FILE.qasm [-t TARGET] [--shots N] [--seed S]
  qrvc run      FILE.qasm [-t TARGET] [--shots N] [--trace]
  qrvc targets
All commands accept --json for machine-readable output (used by the VS Code extension).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .compiler import compile_qasm, emulate_counts, verify
from .emulator import EmulationError, Emulator
from .errors import CompileError
from .rvasm import hex_words, listing, text_bytes
from .target import list_targets, load_target


def _diag(e, severity="error"):
    pos = getattr(e, "pos", None)
    return {"severity": severity, "message": getattr(e, "message", str(e)),
            "file": pos.file if pos else None, "line": pos.line if pos else None, "col": pos.col if pos else None}


def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise CompileError(f"cannot read '{path}': {e.strerror}") from None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="qrvc", description="OpenQASM -> RISC-V quantum extension compiler")
    ap.add_argument("--version", action="version", version=f"qrvc {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("file", help="OpenQASM 2/3 source file ('-' for stdin)")
        p.add_argument("-t", "--target", default="rvq-ref", help="built-in target name or path to a .toml target")
        p.add_argument("-O", dest="opt", type=int, default=1, choices=[0, 1], help="optimisation level (default 1)")
        p.add_argument("--json", action="store_true", help="machine-readable output")
        p.add_argument("--filename", help="display name for diagnostics when reading from stdin")

    pc = sub.add_parser("compile", help="compile to RISC-V")
    common(pc)
    pc.add_argument("-o", "--output", help="output file (default: stdout for text formats)")
    pc.add_argument("--emit", default="gas", choices=["gas", "lst", "hex", "bin"],
                    help="gas: GNU-as source; lst: address/word/asm listing; hex: one word per line; bin: raw .text")
    pc.add_argument("--stats", action="store_true", help="print compilation statistics to stderr")

    pv = sub.add_parser("verify", help="compile, emulate and check against the reference simulator")
    common(pv)
    pv.add_argument("--shots", type=int, default=2000)
    pv.add_argument("--seed", type=int, default=1234)

    pr = sub.add_parser("run", help="compile and execute on the emulator")
    common(pr)
    pr.add_argument("--shots", type=int, default=1024)
    pr.add_argument("--seed", type=int, default=None)
    pr.add_argument("--trace", action="store_true", help="print the quantum operations of one shot")
    pr.add_argument("--idle-flip", type=float, default=0.0,
                    help="noise: probability each qubit bit-flips during each wait instruction (delay)")
    pr.add_argument("--gate-flip", type=float, default=0.0,
                    help="noise: probability each qubit a gate acts on bit-flips after the gate")

    pt = sub.add_parser("targets", help="list built-in targets")
    pt.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    as_json = getattr(args, "json", False)

    if args.cmd == "targets":
        items = []
        for n in list_targets():
            t = load_target(n)
            items.append({"name": t.name, "codegen": t.codegen, "description": t.description,
                          "native_gates": sorted(t.native),
                          "placeholder_ids": sorted(g.name for g in t.gates.values() if g.placeholder)})
        if as_json:
            print(json.dumps(items, indent=2))
        else:
            for it in items:
                print(f"{it['name']:<10} [{it['codegen']}] {it['description']}")
                print(f"{'':<10} native: {' '.join(it['native_gates'])}")
                if it["placeholder_ids"]:
                    print(f"{'':<10} placeholder IDs: {' '.join(it['placeholder_ids'])}")
        return 0

    try:
        display = args.filename or args.file
        out = compile_qasm(_read(args.file), args.target, display, args.opt)
    except CompileError as e:
        if as_json:
            print(json.dumps({"ok": False, "diagnostics": [_diag(e)]}))
        else:
            print(f"qrvc: {e}", file=sys.stderr)
        return 1

    warnings = [_diag(w, "warning") for w in out.warnings]
    if not as_json:
        for w in out.warnings:
            print(f"qrvc: {w}", file=sys.stderr)

    if args.cmd == "compile":
        if args.emit == "gas":
            data: str | bytes = out.gas(display)
        elif args.emit == "lst":
            data = listing(out.asm)
        elif args.emit == "hex":
            data = hex_words(out.asm)
        else:
            data = text_bytes(out.asm)
        if as_json:
            print(json.dumps({"ok": True, "diagnostics": warnings, "stats": out.stats(),
                              "output": data if isinstance(data, str) else data.hex()}))
            if args.output:
                _write(args.output, data)
            return 0
        if args.output:
            _write(args.output, data)
        elif isinstance(data, bytes):
            sys.stdout.buffer.write(data)
        else:
            sys.stdout.write(data)
        if args.stats:
            s = out.stats()
            print(f"qrvc: {s['qubits']} qubits, {s['source_ops']} source ops -> {s['native_ops']} native ops -> "
                  f"{s['instructions']} instructions ({s['quantum_instructions']} quantum), "
                  f"{s['text_bytes']} B text + {s['data_bytes']} B data", file=sys.stderr)
        return 0

    try:
        if args.cmd == "verify":
            rep = verify(out, args.shots, args.seed)
            if as_json:
                print(json.dumps({"ok": rep.passed, "diagnostics": warnings, "method": rep.method,
                                  "fidelity": rep.fidelity, "mapping_ok": rep.mapping_ok,
                                  "sampling_conclusive": rep.sampling_conclusive,
                                  "tvd": rep.tvd, "threshold": rep.threshold,
                                  "reference": rep.ref, "emulated": rep.emu}))
            else:
                print(f"method: {rep.method}")
                print(rep.summary())
                keys = sorted(set(rep.ref) | set(rep.emu))
                if len(keys) <= 32:
                    tot = sum(rep.emu.values()) or 1
                    print(f"{'outcome':>12}  {'reference':>9}  {'emulated':>9}")
                    for k in keys:
                        print(f"{k or '-':>12}  {rep.ref.get(k, 0):9.4f}  {rep.emu.get(k, 0) / tot:9.4f}")
            return 0 if rep.passed else 2

        # run
        counts = emulate_counts(out, args.shots, args.seed, args.idle_flip, args.gate_flip)
        if args.trace:
            res = Emulator(out.asm, out.target, out.source.n_qubits, trace=True,
                           idle_flip=args.idle_flip, gate_flip=args.gate_flip).run()
            print("\n".join(res.trace), file=sys.stderr)
            print(f"({res.steps} instructions executed, {res.quantum_ops} quantum operations)", file=sys.stderr)
        if as_json:
            print(json.dumps({"ok": True, "diagnostics": warnings, "counts": counts}))
        else:
            for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
                print(f"{k or '-':>12}  {v}")
        return 0
    except EmulationError as e:
        if as_json:
            print(json.dumps({"ok": False, "diagnostics": [{"severity": "error", "message": f"emulation: {e}"}]}))
        else:
            print(f"qrvc: emulation error: {e}", file=sys.stderr)
        return 3


def _write(path: str, data) -> None:
    mode = "wb" if isinstance(data, bytes) else "w"
    with open(path, mode) as fh:
        fh.write(data)
