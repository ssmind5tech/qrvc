#!/usr/bin/env python3
"""Cross-check qrvc against Qiskit, an independent quantum simulator.

For every .qasm file:
  1. Qiskit parses it and computes the final statevector (the independent reference).
  2. qrvc compiles it for each target, and qrvc's emulator executes the machine code.
  3. The two statevectors must agree (fidelity 1, i.e. equal up to global phase), and each
     classical bit must receive the measurement of the same qubit in both.
Circuits with mid-circuit measurement, reset or classical feedback are instead checked by
sampling: Qiskit (per-shot, using its own gates/measure/reset) vs the emulated machine code,
compared by total variation distance.  These results are statistical and marked "PASS~".

Usage:
  python tools/crosscheck.py PATH [PATH ...] [-t rvq-ref hisepq2] [--max-qubits 16] [--csv out.csv]
PATH can be a .qasm file or a directory (searched recursively).
Exit code: 0 if no mismatches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

try:
    from qiskit import QuantumCircuit, qasm2, transpile
    from qiskit.quantum_info import Statevector
except ImportError:
    sys.exit("This script needs Qiskit:  pip install qiskit")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qrvc.compiler import (compile_qasm, emulate_counts, emulated_measure_map, normalise,  # noqa: E402
                           null_tvd_threshold, tvd)
from qrvc.emulator import Emulator  # noqa: E402
from qrvc.errors import CompileError  # noqa: E402


def qiskit_reference(path: Path, max_qubits: int, max_ops: int):
    """Returns (statevector, clbit->qubit map) or raises ValueError('skip: reason')."""
    try:
        qc = qasm2.load(str(path), custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"qiskit cannot parse: {str(e).splitlines()[0][:80]}")
    if qc.num_qubits > max_qubits:
        raise ValueError(f"{qc.num_qubits} qubits > --max-qubits")
    if qc.size() > max_ops:
        raise ValueError(f"{qc.size()} operations > --max-ops")
    # measurement mapping of the final measurements (last write per clbit wins)
    mapping: dict[int, int] = {}
    for inst in qc.data:
        if inst.operation.name == "measure":
            mapping[qc.find_bit(inst.clbits[0]).index] = qc.find_bit(inst.qubits[0]).index
    bare = qc.remove_final_measurements(inplace=False)
    names = {inst.operation.name for inst in bare.data}
    if names & {"measure", "reset", "if_else"}:
        return None, qc  # needs the sampling check
    # rewriting into u/cx first (Qiskit's own, exact, optimization_level=0) makes Statevector
    # orders of magnitude faster on circuits full of legacy u3/rx gates
    bare = transpile(bare, basis_gates=["u", "cx"], optimization_level=0)
    return Statevector(bare).data, mapping


def _cond_true(qc_outer, cond, cbits) -> bool:
    target, value = cond
    if hasattr(target, "__len__"):  # ClassicalRegister
        v = sum(cbits[qc_outer.find_bit(b).index] << i for i, b in enumerate(target))
    else:  # single Clbit
        v = cbits[qc_outer.find_bit(target).index]
    return v == value


def qiskit_sample(qc: QuantumCircuit, shots: int, seed: int) -> dict[str, int]:
    """Independent per-shot simulation with Qiskit's Statevector (gates, measure, reset, if_else)."""
    rng = np.random.default_rng(seed)
    qc = transpile(qc, basis_gates=["u", "cx"], optimization_level=0)
    ops = [inst for inst in qc.data if inst.operation.name != "barrier"]
    # the unitary prefix is identical in every shot: simulate it once
    k = 0
    sv0 = Statevector.from_label("0" * qc.num_qubits)
    while k < len(ops) and ops[k].operation.name not in ("measure", "reset", "if_else"):
        sv0 = sv0.evolve(ops[k].operation, [qc.find_bit(q).index for q in ops[k].qubits])
        k += 1
    counts: dict[str, int] = {}

    def run(block_ops, qmap, cmap, sv, cbits):
        for inst in block_ops:
            op = inst.operation
            qs = [qmap(q) for q in inst.qubits]
            if op.name == "barrier":
                continue
            if op.name == "measure":
                sv.seed(int(rng.integers(2**31)))
                out, sv = sv.measure(qs)
                cbits[cmap(inst.clbits[0])] = int(out)
            elif op.name == "reset":
                sv.seed(int(rng.integers(2**31)))
                sv = sv.reset(qs)
            elif op.name == "if_else":
                body = op.blocks[0] if _cond_true(qc, op.condition, cbits) else (op.blocks[1] if len(op.blocks) > 1 and op.blocks[1] is not None else None)
                if body is not None:
                    inner_q = {bq: qs[i] for i, bq in enumerate(body.qubits)}
                    inner_c = {bc: cmap(inst.clbits[i]) for i, bc in enumerate(body.clbits)}
                    sv = run(body.data, lambda q, m=inner_q: m[q], lambda c, m=inner_c: m[c], sv, cbits)
            else:
                sv = sv.evolve(op, qs)
        return sv

    for _ in range(shots):
        cbits = [0] * qc.num_clbits
        run(ops[k:], lambda q: qc.find_bit(q).index, lambda c: qc.find_bit(c).index, sv0.copy(), cbits)
        key = "".join(str(b) for b in reversed(cbits))
        counts[key] = counts.get(key, 0) + 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("-t", "--targets", nargs="+", default=["rvq-ref", "hisepq2"])
    ap.add_argument("--max-qubits", type=int, default=16)
    ap.add_argument("--max-ops", type=int, default=20000, help="skip circuits larger than this (emulation is slow)")
    ap.add_argument("--shots", type=int, default=1000, help="shots for the sampling check (default 1000)")
    ap.add_argument("--csv", help="write per-file results to this CSV file")
    ap.add_argument("--skip-transpiled", action="store_true", help="ignore *_transpiled.qasm duplicates")
    args = ap.parse_args()

    files: list[Path] = []
    for p in map(Path, args.paths):
        files += sorted(p.rglob("*.qasm")) if p.is_dir() else [p]
    if args.skip_transpiled:
        files = [f for f in files if not f.stem.endswith("_transpiled")]

    rows = []
    tally = {"PASS": 0, "MISMATCH": 0, "UNSUPPORTED": 0, "SKIP": 0}
    print(f"{'file':<34} {'qb':>3} " + " ".join(f"{t:>22}" for t in args.targets))
    for f in files:
        name = f.stem[:34]
        if f.stat().st_size > 60 * args.max_ops:
            tally["SKIP"] += 1
            rows.append({"file": str(f), "status": "SKIP", "detail": "file too large for --max-ops"})
            print(f"{name:<34} {'':>3} SKIP (file too large for --max-ops)")
            continue
        try:
            ref, ref_map = qiskit_reference(f, args.max_qubits, args.max_ops)
        except ValueError as e:
            tally["SKIP"] += 1
            rows.append({"file": str(f), "status": "SKIP", "detail": str(e)})
            print(f"{name:<34} {'':>3} SKIP ({e})")
            continue
        sampling = ref is None
        qc_s = ref_map if sampling else None
        n = qc_s.num_qubits if sampling else int(np.log2(len(ref)))
        ref_counts = None
        cells = []
        src = f.read_text(encoding="utf-8", errors="replace")
        for t in args.targets:
            row = {"file": str(f), "qubits": n, "target": t}
            t0 = time.perf_counter()
            try:
                out = compile_qasm(src, t, str(f))
            except CompileError as e:
                row.update(status="UNSUPPORTED", detail=str(e))
                tally["UNSUPPORTED"] += 1
                cells.append("unsupported")
                rows.append(row)
                continue
            compile_ms = (time.perf_counter() - t0) * 1000
            s_ = out.stats()
            if sampling:
                if ref_counts is None:
                    ref_counts = qiskit_sample(qc_s, args.shots, seed=11)
                emu_counts = emulate_counts(out, args.shots, seed=12)
                d = tvd(normalise(ref_counts), normalise(emu_counts))
                thr = null_tvd_threshold(normalise(ref_counts), args.shots, n_ref=args.shots)
                ok = d <= thr
                status = "PASS~" if ok else "MISMATCH"
                tally["PASS" if ok else "MISMATCH"] += 1
                row.update(status=status, tvd=round(d, 4), tvd_threshold=round(thr, 4),
                           instructions=s_["instructions"], quantum_instructions=s_["quantum_instructions"],
                           text_bytes=s_["text_bytes"], data_bytes=s_["data_bytes"], compile_ms=round(compile_ms, 1))
                rows.append(row)
                cells.append(f"PASS~ {s_['instructions']:>5} ins" if ok else f"MISMATCH tvd={d:.3f}")
                continue
            emu = Emulator(out.asm, out.target, out.source.n_qubits, defer_measure=True).run().state.vector()
            fid = float(abs(np.vdot(ref, emu)) ** 2) if len(emu) == len(ref) else 0.0
            map_ok = emulated_measure_map(out) == ref_map
            ok = abs(fid - 1) < 1e-8 and map_ok
            status = "PASS" if ok else "MISMATCH"
            tally[status] += 1
            s = out.stats()
            row.update(status=status, fidelity=fid, mapping_ok=map_ok, instructions=s["instructions"],
                       quantum_instructions=s["quantum_instructions"], text_bytes=s["text_bytes"],
                       data_bytes=s["data_bytes"], compile_ms=round(compile_ms, 1))
            rows.append(row)
            cells.append(f"{status} {s['instructions']:>5} ins" if ok else
                         f"MISMATCH f={fid:.4f}{'' if map_ok else ' map'}")
        print(f"{name:<34} {n:>3} " + " ".join(f"{c:>22}" for c in cells))

    print("\n(PASS = exact equivalence proven; PASS~ = statistical agreement by sampling)")
    print(f"PASS {tally['PASS']}   MISMATCH {tally['MISMATCH']}   "
          f"UNSUPPORTED {tally['UNSUPPORTED']}   SKIP {tally['SKIP']}  (counts are per file x target)")
    unsupported = [r for r in rows if r.get("status") == "UNSUPPORTED"]
    if unsupported:
        print("\nWhy files were rejected by qrvc:")
        reasons: dict[str, int] = {}
        for r in unsupported:
            msg = r["detail"].split("error: ", 1)[-1]
            reasons[msg] = reasons.get(msg, 0) + 1
        for msg, k in sorted(reasons.items(), key=lambda kv: -kv[1])[:15]:
            print(f"  {k:>3}x  {msg[:110]}")
    if args.csv:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 1 if tally["MISMATCH"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
