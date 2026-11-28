"""qrvc test-suite.  Run with:  python -m pytest -q"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from qrvc import gates as G
from qrvc.cli import main as cli_main
from qrvc.compiler import compile_qasm, verify
from qrvc.errors import CompileError
from qrvc.ir import GateOp, compile_source
from qrvc.passes import peephole
from qrvc.rvasm import enc_vle, enc_vsetvli
from qrvc.target import load_target

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.qasm"))
TARGETS = ["rvq-ref", "hisepq2"]


# --------------------------------------------------------------------------- gate library

def _embed(m, pos, n):
    dim = 2 ** n
    U = np.zeros((dim, dim), complex)
    k = len(pos)
    for col in range(dim):
        bits = [(col >> (n - 1 - i)) & 1 for i in range(n)]
        sub = 0
        for p in pos:
            sub = sub * 2 + bits[p]
        for r in range(2 ** k):
            if m[r, sub] == 0:
                continue
            nb = bits[:]
            for j, p in enumerate(pos):
                nb[p] = (r >> (k - 1 - j)) & 1
            row = 0
            for b in nb:
                row = row * 2 + b
            U[row, col] += m[r, sub]
    return U


def _phase_equal(a, b):
    i = np.unravel_index(np.argmax(abs(b)), b.shape)
    ph = a[i] / b[i]
    return abs(abs(ph) - 1) < 1e-9 and np.allclose(a, ph * b, atol=1e-9)


@pytest.mark.parametrize("gate", sorted(G.RULES))
def test_every_decomposition_rule_is_exact(gate):
    npar, nq = G.SIGNATURES[gate]
    rng = random.Random(gate)
    for rule in G.RULES[gate]:
        for _ in range(4):
            p = tuple(rng.uniform(-4, 4) for _ in range(npar))
            U = np.eye(2 ** nq, dtype=complex)
            for name, qs, pp in rule(p):
                U = _embed(G.matrix(name, pp), qs, nq) @ U
            assert _phase_equal(U, G.matrix(gate, p)), (gate, p)


# --------------------------------------------------------------------------- encodings

def test_encodings_match_hisepq2_paper_listing():
    # Words from Listing 2 of arXiv:2607.07372
    t = load_target("hisepq2")
    assert t.instrs["vsingle"].encode(gate=0x64, rs2=7, vs1=1, blk=12) == 0xC8708657  # qv.h
    assert enc_vsetvli(0, 5, 8, "mf2") == 0x0C72F057
    assert enc_vle(1, 10, 8) == 0x02050087
    assert enc_vle(2, 11, 8) == 0x02058107


def test_field_encoder_rejects_out_of_range_operands():
    t = load_target("rvq-ref")
    with pytest.raises(CompileError, match="does not fit"):
        t.instrs["gate1"].encode(gate=4, q0=256, rs1=0)


def test_decode_inverts_encode():
    for name in TARGETS:
        t = load_target(name)
        for spec in t.instrs.values():
            ops = {o: (i * 7 + 3) % 16 for i, o in enumerate(spec.operands())}
            w = spec.encode(**ops)
            assert spec.matches(w)
            assert spec.decode(w) == ops
            others = [s for s in t.instrs.values() if s is not spec and s.matches(w)]
            assert not others, f"{spec.kind} word also matches {[o.kind for o in others]}"


# --------------------------------------------------------------------------- front end

def test_qasm2_and_qasm3_equivalent():
    a = compile_source('OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[2]; h q[0]; CX q[0],q[1]; measure q -> c;')
    b = compile_source('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; bit[2] c; h q[0]; cx q[0], q[1]; c = measure q;')
    ga = [(o.name, o.qubits) for o in a.ops if isinstance(o, GateOp)]
    gb = [(o.name, o.qubits) for o in b.ops if isinstance(o, GateOp)]
    assert ga == gb and a.n_clbits == b.n_clbits == 2


def test_loops_custom_gates_and_broadcast():
    c = compile_source("""
        OPENQASM 3.0; include "stdgates.inc";
        qubit[4] q;
        gate bell a, b { h a; cx a, b; }
        for int i in [0:2:2] { bell q[i], q[i+1]; }
        x q;
    """)
    names = [(o.name, o.qubits) for o in c.ops]
    assert names == [("h", (0,)), ("cx", (0, 1)), ("h", (2,)), ("cx", (2, 3)),
                     ("x", (0,)), ("x", (1,)), ("x", (2,)), ("x", (3,))]


@pytest.mark.parametrize("src,msg", [
    ("qubit[2] q; foo q[0];", "unknown gate 'foo'"),
    ("qubit[2] q; h q[5];", "out of range"),
    ("qubit[2] q; cx q[0], q[0];", "duplicate qubits"),
    ("qubit[2] q; rx q[0];", "takes 1 parameter"),
    ("qubit[2] q; h r[0];", "undeclared qubit register"),
    ("qubit[2] q; bit[1] c; c[0] = measure q;", "size mismatch"),
    ("qubit[2] q; h q[0]", "expected ';'"),
    ("qubit q; while (true) { h q; }", "not supported"),
    ('include "mylib.inc"; qubit q;', "only stdgates.inc"),
])
def test_errors_have_positions(src, msg):
    with pytest.raises(CompileError) as ei:
        compile_source(src, "t.qasm")
    assert msg in ei.value.message
    assert ei.value.pos is not None and ei.value.pos.line >= 1


def test_vector_target_rejects_feedback_with_clear_error():
    src = (ROOT / "examples" / "teleport.qasm").read_text()
    with pytest.raises(CompileError, match="classical feedback"):
        compile_qasm(src, "hisepq2")


# --------------------------------------------------------------------------- passes

def test_peephole_cancels_and_merges():
    ops = [GateOp("h", (0,)), GateOp("h", (0,)), GateOp("rz", (1,), (0.25,)), GateOp("rz", (1,), (0.5,)),
           GateOp("s", (2,)), GateOp("sdg", (2,)), GateOp("cx", (0, 1)), GateOp("cx", (0, 1))]
    out = peephole(ops)
    assert [(o.name, o.qubits) for o in out] == [("rz", (1,))]
    assert abs(out[0].params[0] - 0.75) < 1e-12


def test_peephole_respects_intervening_ops():
    ops = [GateOp("h", (0,)), GateOp("cx", (0, 1)), GateOp("h", (0,))]
    assert len(peephole(ops)) == 3


# --------------------------------------------------------------------------- end to end

@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
@pytest.mark.parametrize("target", TARGETS)
def test_examples_verify(path, target):
    src = path.read_text()
    try:
        out = compile_qasm(src, target, str(path))
    except CompileError as e:
        assert target == "hisepq2" and "feedback" in e.message
        return
    rep = verify(out, shots=600, seed=7)
    assert rep.passed, rep.summary()


def test_teleportation_output_is_deterministic():
    out = compile_qasm((ROOT / "examples" / "teleport.qasm").read_text(), "rvq-ref")
    rep = verify(out, shots=400, seed=3)
    assert rep.passed
    assert all(k[0] == "0" for k in rep.emu), rep.emu  # c[2] (MSB) must always be 0


def test_vector_packing_density():
    out = compile_qasm((ROOT / "examples" / "bell8.qasm").read_text(), "hisepq2")
    assert out.codegen.meta["quantum_instructions"] == 4  # h, cx, meas, resume
    assert len(out.asm.words) <= 14                        # paper's hand-written version: 14


GATE_POOL = [("h", 0, 1), ("x", 0, 1), ("y", 0, 1), ("z", 0, 1), ("s", 0, 1), ("sdg", 0, 1), ("t", 0, 1),
             ("tdg", 0, 1), ("sx", 0, 1), ("rx", 1, 1), ("ry", 1, 1), ("rz", 1, 1), ("p", 1, 1), ("u", 3, 1),
             ("u2", 2, 1), ("cx", 0, 2), ("cz", 0, 2), ("cy", 0, 2), ("ch", 0, 2), ("swap", 0, 2),
             ("crx", 1, 2), ("cry", 1, 2), ("crz", 1, 2), ("cp", 1, 2), ("cu", 4, 2), ("rzz", 1, 2),
             ("rxx", 1, 2), ("ryy", 1, 2), ("ccx", 0, 3), ("cswap", 0, 3)]


def _random_circuit(rng: random.Random, n: int, depth: int, feedback: bool) -> str:
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{n}] c;"]
    for _ in range(depth):
        name, npar, nq = rng.choice([g for g in GATE_POOL if g[2] <= n])
        qs = rng.sample(range(n), nq)
        ps = ", ".join(f"{rng.uniform(-3.2, 3.2):.6f}" for _ in range(npar))
        stmt = f"{name}{'(' + ps + ')' if npar else ''} " + ", ".join(f"q[{k}]" for k in qs) + ";"
        if feedback and rng.random() < 0.15:
            m = rng.randrange(n)
            lines.append(f"c[{m}] = measure q[{m}];")
            stmt = f"if (c[{m}] == {rng.randint(0, 1)}) {{ {stmt} }}"
        if rng.random() < 0.08:
            lines.append("barrier q;")
        lines.append(stmt)
    lines.append("c = measure q;")
    return "\n".join(lines)


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("target", TARGETS)
def test_random_circuits_exact(seed, target):
    """Differential test: random circuits using every gate must compile to programs whose
    final statevector equals the source circuit's (up to global phase)."""
    rng = random.Random(seed * 31 + len(target))
    src = _random_circuit(rng, rng.randint(1, 5), rng.randint(5, 40), feedback=False)
    for opt in (0, 1):
        out = compile_qasm(src, target, opt_level=opt)
        rep = verify(out, shots=200, seed=seed)
        assert rep.fidelity is not None and abs(rep.fidelity - 1) < 1e-9, (src, rep.summary())


@pytest.mark.parametrize("seed", range(8))
def test_random_feedback_circuits(seed):
    rng = random.Random(1000 + seed)
    src = _random_circuit(rng, 3, 12, feedback=True)
    out = compile_qasm(src, "rvq-ref")
    rep = verify(out, shots=800, seed=seed)
    assert rep.passed, (src, rep.summary())


def test_wide_register_uses_lmul_grouping():
    src = "OPENQASM 3.0; qubit[200] q; bit[200] c; h q; c = measure q;"
    out = compile_qasm(src, "hisepq2")
    text = "\n".join(t for _, _, t, _ in out.asm.words)
    assert "m8" in text  # 128-qubit group
    assert out.codegen.meta["quantum_instructions"] == 6  # 2x h, 2x meas, 2x resume


# --------------------------------------------------------------------------- CLI

def test_cli_json_diagnostics(tmp_path, capsys):
    f = tmp_path / "bad.qasm"
    f.write_text("OPENQASM 3.0;\nqubit[2] q;\nfoo q[0];\n")
    assert cli_main(["compile", str(f), "--json"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["ok"] is False and d["diagnostics"][0]["line"] == 3


def test_cli_compile_formats(tmp_path):
    for emit in ("gas", "lst", "hex", "bin"):
        out = tmp_path / f"o.{emit}"
        assert cli_main(["compile", str(EXAMPLES[0]), "--emit", emit, "-o", str(out)]) == 0
        assert out.stat().st_size > 0


# --------------------------------------------------------------------------- GNU toolchain

GNU = shutil.which("riscv64-linux-gnu-as") or shutil.which("riscv64-unknown-elf-as")


@pytest.mark.skipif(GNU is None, reason="RISC-V GNU binutils not installed")
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
@pytest.mark.parametrize("target", TARGETS)
def test_gnu_toolchain_produces_identical_machine_code(path, target, tmp_path):
    try:
        out = compile_qasm(path.read_text(), target, str(path))
    except CompileError:
        pytest.skip("not supported on this target")
    prefix = GNU[:-2]
    if "v" in out.target.march[4:]:
        probe = tmp_path / "v.s"
        probe.write_text("vsetvli zero, t1, e8, m1, ta, ma\n")
        r = subprocess.run([GNU, f"-march={out.target.march}", "-mabi=ilp32", "-o", str(tmp_path / "v.o"),
                            str(probe)], capture_output=True, text=True)
        if r.returncode:
            pytest.skip("this assembler is too old for RISC-V vector instructions (needs binutils >= 2.38)")
    s = tmp_path / "p.s"
    s.write_text(out.gas(str(path)))
    run = lambda *a: subprocess.run(a, check=True, capture_output=True)
    run(GNU, f"-march={out.target.march}", "-mabi=ilp32", "-o", str(tmp_path / "p.o"), str(s))
    run(prefix + "ld", "-m", "elf32lriscv", "--no-relax", "-Ttext=0", f"-Tdata={out.asm.data_base:#x}",
        "-e", "_start", "-o", str(tmp_path / "p.elf"), str(tmp_path / "p.o"))
    run(prefix + "objcopy", "-O", "binary", "-j", ".text", str(tmp_path / "p.elf"), str(tmp_path / "t.bin"))
    ours = b"".join(w.to_bytes(4, "little") for _, w, _, _ in out.asm.words)
    assert (tmp_path / "t.bin").read_bytes() == ours
    if out.asm.data:
        run(prefix + "objcopy", "-O", "binary", "-j", ".data", str(tmp_path / "p.elf"), str(tmp_path / "d.bin"))
        assert (tmp_path / "d.bin").read_bytes() == out.asm.data


# --------------------------------------------------------------------------- verifier has teeth

def test_verifier_detects_broken_target_encoding(tmp_path):
    """A target whose decoder disagrees with its encoder (cx control/target swapped) must FAIL."""
    good = (ROOT / "qrvc" / "targets" / "rvq-ref.toml").read_text()
    enc_bad = good.replace('[[31, 24, "q1"], [23, 16, "q0"]', '[[31, 24, "q0"], [23, 16, "q1"]')
    assert enc_bad != good
    bad_path = tmp_path / "bad.toml"
    bad_path.write_text(enc_bad)
    from qrvc.target import load_target as lt
    src = "OPENQASM 3.0; qubit[2] q; bit[2] c; x q[0]; cx q[0], q[1]; c = measure q;"
    out = compile_qasm(src, "rvq-ref")
    out.target = lt(str(bad_path))  # emulate the program with the mismatching decoder
    rep = verify(out, shots=200, seed=1)
    assert not rep.passed and rep.fidelity < 0.5


def test_verifier_detects_wrong_measurement_mapping():
    src = "OPENQASM 3.0; qubit[2] q; bit[2] c; h q[0]; cx q[0], q[1]; c[0] = measure q[0]; c[1] = measure q[1];"
    out = compile_qasm(src, "hisepq2")
    assert verify(out, shots=200).passed
    out.codegen.meta["measure_clbits"] = list(reversed(out.codegen.meta["measure_clbits"]))
    rep = verify(out, shots=200)
    assert rep.fidelity is not None and abs(rep.fidelity - 1) < 1e-9   # state is still right...
    assert rep.mapping_ok is False and not rep.passed                  # ...but the mapping is caught


def test_large_program_moves_data_section():
    src = "OPENQASM 3.0; qubit[2] q; bit[2] c;" + "h q[0]; cx q[0], q[1];" * 1500 + "c = measure q;"
    out = compile_qasm(src, "rvq-ref", opt_level=0)
    assert out.asm.text_size > 0x1000 and out.asm.data_base >= out.asm.text_size
    assert verify(out, shots=100).passed


# --------------------------------------------------------------------------- independent cross-check

def test_crosscheck_against_qiskit_on_examples():
    """Runs tools/crosscheck.py (exact + sampling modes) on the examples; needs Qiskit."""
    pytest.importorskip("qiskit")
    res = subprocess.run([sys.executable, str(ROOT / "tools" / "crosscheck.py"), str(ROOT / "examples"),
                          "--shots", "400"], capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "MISMATCH 0" in res.stdout and "PASS~" in res.stdout   # teleport exercises sampling mode


def test_sampling_check_catches_inverted_feedback_branch():
    """Regression: the old sqrt(outcomes/shots) threshold grew with the outcomes a *buggy*
    program produced, and let an inverted teleportation branch pass."""
    out = compile_qasm((ROOT / "examples" / "teleport.qasm").read_text(), "rvq-ref")
    assert verify(out, shots=400, seed=2).passed
    for i, (addr, w, text, cm) in enumerate(out.asm.words):
        if text.startswith("beq t2, t3"):
            out.asm.words[i] = (addr, w ^ (1 << 12), "bne (sabotaged)", cm)  # beq -> bne
            break
    else:
        raise AssertionError("no feedback branch found")
    rep = verify(out, shots=400, seed=2)
    assert not rep.passed, rep.summary()


def test_null_threshold_is_independent_of_buggy_outcomes():
    from qrvc.compiler import null_tvd_threshold
    t = null_tvd_threshold({"00": 0.5, "11": 0.5}, 400)
    assert 0.02 < t < 0.2
    assert null_tvd_threshold({"0": 1.0}, 400) < 1e-6   # deterministic reference: any deviation fails


# --------------------------------------------------------------------------- noise model + QEC lab

LAB = ROOT / "labs" / "qec"


def _logical_error(out, counts):
    r = out.source.cregs["r"][0]
    return sum(n for k, n in counts.items() if k[len(k) - 1 - r] == "0") / sum(counts.values())


def test_noise_off_by_default_and_certain_flips():
    from qrvc.compiler import emulate_counts
    out = compile_qasm((LAB / "1_unprotected.qasm").read_text(), "rvq-ref")
    assert _logical_error(out, emulate_counts(out, 200, seed=1)) == 0.0
    assert _logical_error(out, emulate_counts(out, 200, seed=1, idle_flip=1.0)) == 1.0


@pytest.mark.parametrize("name", ["1_unprotected", "2_encoded_no_correction", "3_repetition_code"])
def test_lab_programs_verify_without_noise(name):
    out = compile_qasm((LAB / f"{name}.qasm").read_text(), "rvq-ref")
    assert verify(out, shots=300, seed=3).passed


def test_repetition_code_matches_theory():
    from qrvc.compiler import emulate_counts
    p, shots = 0.1, 4000
    out = compile_qasm((LAB / "3_repetition_code.qasm").read_text(), "rvq-ref")
    pl = _logical_error(out, emulate_counts(out, shots, seed=11, idle_flip=p))
    theory = 3 * p**2 - 2 * p**3
    assert abs(pl - theory) < 4 * (theory * (1 - theory) / shots) ** 0.5
    raw = compile_qasm((LAB / "1_unprotected.qasm").read_text(), "rvq-ref")
    assert _logical_error(raw, emulate_counts(raw, shots, seed=12, idle_flip=p)) > 2 * pl
