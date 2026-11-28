"""Instruction-set emulator for compiled programs.

Executes the *machine words* produced by the assembler (not the IR), so it independently
checks encoding, label resolution, vector setup, register allocation and control flow.
Standard instructions: the RV32I subset qrvc emits + vsetvli/vle8.v/vle32.v.
Custom instructions are decoded with the same TOML description the compiler used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rvasm import Assembled
from .sim import StateVector
from .target import Target


class EmulationError(Exception):
    pass


def _sx(v: int, bits: int) -> int:
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


LMUL_DECODE = {0: 1, 1: 2, 2: 4, 3: 8, 5: 0.125, 6: 0.25, 7: 0.5}


@dataclass
class EmuResult:
    memory: bytearray
    regs: list[int]
    measurements: list[tuple[int, int]]  # (qubit, result) in execution order
    steps: int
    quantum_ops: int
    state: StateVector
    trace: list[str] = field(default_factory=list)


class Emulator:
    def __init__(self, asm: Assembled, tgt: Target, n_qubits: int, rng: np.random.Generator | None = None,
                 defer_measure: bool = False, max_steps: int = 5_000_000, trace: bool = False,
                 probe=None, idle_flip: float = 0.0, gate_flip: float = 0.0):
        self.tgt = tgt
        self.text = {addr: w for addr, w, _, _ in asm.words}
        self.asm = asm
        self.mem = bytearray(asm.data_base + len(asm.data) + 64)
        self.mem[asm.data_base:asm.data_base + len(asm.data)] = asm.data
        self.regs = [0] * 32
        self.vlen = int(tgt.options.get("vlen", 128))
        self.vbytes = self.vlen // 8
        self.vrf = bytearray(32 * self.vbytes)
        self.vl, self.sew, self.lmul = 0, 8, 1
        self.sv = StateVector(n_qubits, rng)
        self.n = n_qubits
        self.defer = defer_measure or probe is not None
        self.probe = probe  # event index -> forced result (no collapse); used for mapping checks
        # Noise model (off by default): independent bit flips (X errors)
        #   idle_flip: probability that each qubit flips during each wait instruction (q.wait)
        #   gate_flip: probability that each qubit a gate acts on flips right after that gate
        self.idle_flip = idle_flip
        self.gate_flip = gate_flip
        self.injected_errors = 0
        self.max_steps = max_steps
        self.meas: list[tuple[int, int]] = []
        self.qops = 0
        self.tracing = trace
        self.trace: list[str] = []
        o = tgt.options
        self.meas_id = int(o.get("measure_gate_id", -1))
        self.resume_id = int(o.get("resume_gate_id", -1))
        self.custom = list(tgt.instrs.values())

    # -- memory helpers
    def _check(self, addr: int, size: int) -> None:
        if addr < self.asm.data_base or addr + size > len(self.mem):
            raise EmulationError(f"memory access {addr:#x} outside the data section")

    def load(self, addr: int, size: int) -> int:
        self._check(addr, size)
        return int.from_bytes(self.mem[addr:addr + size], "little")

    def store(self, addr: int, size: int, v: int) -> None:
        self._check(addr, size)
        self.mem[addr:addr + size] = (v & ((1 << (8 * size)) - 1)).to_bytes(size, "little")

    def set(self, rd: int, v: int) -> None:
        if rd:
            self.regs[rd] = v & 0xFFFFFFFF

    # -- vector helpers
    def velems(self, vr: int, eew: int, count: int) -> list[int]:
        b = eew // 8
        base = vr * self.vbytes
        if base + count * b > len(self.vrf):
            raise EmulationError("vector register group exceeds v31")
        return [int.from_bytes(self.vrf[base + i * b: base + (i + 1) * b], "little") for i in range(count)]

    def qubit(self, q: int) -> int:
        if not 0 <= q < self.n:
            raise EmulationError(f"instruction addresses qubit {q}, but the circuit has {self.n} qubits")
        return q

    # -- quantum
    def gate(self, cls: str, gid: int, qubits, params=()) -> None:
        g = self.tgt.gate_by_id(cls, gid)
        if g is None:
            raise EmulationError(f"unknown {cls} gate id {gid:#x}")
        self.sv.apply(g.name, tuple(self.qubit(q) for q in qubits), tuple(params))
        self.qops += 1
        if self.tracing:
            self.trace.append(f"{g.name} {list(qubits)}" + (f" {params}" if params else ""))
        if self.gate_flip:
            for q in qubits:
                self._maybe_flip(q, "gate")

    def _maybe_flip(self, q: int, why: str) -> None:
        if self.sv.rng.random() < (self.gate_flip if why == "gate" else self.idle_flip):
            self.sv.apply("x", (q,))
            self.injected_errors += 1
            if self.tracing:
                self.trace.append(f"  noise: bit flip on q{q} ({why})")

    def measure(self, q: int) -> int:
        q = self.qubit(q)
        if self.probe is not None:
            r = self.probe(len(self.meas))
        else:
            r = 0 if self.defer else self.sv.measure(q)
        self.meas.append((q, r))
        self.qops += 1
        if self.tracing:
            self.trace.append(f"measure q{q} -> {r}")
        return r

    def exec_custom(self, spec, ops: dict[str, int]) -> None:
        k = spec.kind
        if k == "gate1":
            g = self.tgt.gate_by_id("single", ops["gate"])
            if g is not None:
                self.gate("single", ops["gate"], (ops["q0"],))
            else:
                ang = Target.fixed_to_angle(self.regs[ops["rs1"]])
                self.gate("rotation", ops["gate"], (ops["q0"],), (ang,))
        elif k == "gate2":
            self.gate("pair", ops["gate"], (ops["q0"], ops["q1"]))
        elif k == "measure":
            self.set(ops["rd"], self.measure(ops["q0"]))
        elif k == "reset":
            self.sv.reset(self.qubit(ops["q0"]))
            self.qops += 1
            if self.tracing:
                self.trace.append(f"reset q{ops['q0']}")
        elif k == "wait":
            if self.idle_flip:
                for q in range(self.n):
                    self._maybe_flip(q, "idle")
        elif k == "sync":
            pass
        elif k == "vsingle":
            qs = self.velems(ops["vs1"], 8, self.vl)
            gid = ops["gate"]
            if gid == self.meas_id:
                for q in qs:
                    self.measure(q)
            elif gid == self.resume_id:
                pass
            else:
                for q in qs:
                    self.gate("single", gid, (q,))
        elif k == "vpair":
            tg = self.velems(ops["vs1"], 8, self.vl)
            ct = self.velems(ops["vs2"], 8, self.vl)
            for c, t in zip(ct, tg):
                self.gate("pair", ops["gate"], (c, t))
        elif k == "vrot_g":
            ang = Target.fixed_to_angle(self.regs[ops["rs2"]])
            for q in self.velems(ops["vs1"], 8, self.vl):
                self.gate("rotation", ops["gate"], (q,), (ang,))
        elif k == "vrot_v":
            if self.lmul not in (0.5, 1, 2):
                raise EmulationError("QV.ROT.V requires LMUL of mf2, m1 or m2")
            qs = self.velems(ops["vs1"], 8, self.vl)
            angs = self.velems(ops["vs2"], 32, self.vl)
            for q, a in zip(qs, angs):
                self.gate("rotation", ops["gate"], (q,), (Target.fixed_to_angle(a),))
        else:
            raise EmulationError(f"no semantics for custom instruction kind '{k}'")

    # -- main loop
    def run(self) -> EmuResult:
        pc, steps = 0, 0
        R = self.regs
        while True:
            steps += 1
            if steps > self.max_steps:
                raise EmulationError("step limit exceeded (infinite loop?)")
            if pc not in self.text:
                raise EmulationError(f"pc {pc:#x} is outside the program")
            w = self.text[pc]
            opc = w & 0x7F
            rd, f3, rs1, rs2 = (w >> 7) & 31, (w >> 12) & 7, (w >> 15) & 31, (w >> 20) & 31
            nxt = pc + 4
            if opc == 0x37:  # lui
                self.set(rd, w & 0xFFFFF000)
            elif opc == 0x17:  # auipc
                self.set(rd, pc + (w & 0xFFFFF000))
            elif opc == 0x13:  # op-imm
                imm = _sx(w >> 20, 12)
                if f3 == 0:
                    self.set(rd, R[rs1] + imm)
                elif f3 == 1:
                    self.set(rd, R[rs1] << (rs2 & 31))
                else:
                    raise EmulationError(f"unsupported op-imm funct3={f3} at {pc:#x}")
            elif opc == 0x33 and f3 == 6 and (w >> 25) == 0:  # or
                self.set(rd, R[rs1] | R[rs2])
            elif opc == 0x03 and f3 == 4:  # lbu
                self.set(rd, self.load((R[rs1] + _sx(w >> 20, 12)) & 0xFFFFFFFF, 1))
            elif opc == 0x23 and f3 == 0:  # sb
                imm = _sx(((w >> 25) << 5) | ((w >> 7) & 31), 12)
                self.store((R[rs1] + imm) & 0xFFFFFFFF, 1, R[rs2])
            elif opc == 0x63 and f3 in (0, 1):  # beq/bne
                imm = ((w >> 31) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3F) << 5) | (((w >> 8) & 0xF) << 1)
                taken = (R[rs1] == R[rs2]) == (f3 == 0)
                if taken:
                    nxt = pc + _sx(imm, 13)
            elif opc == 0x6F:  # jal
                imm = ((w >> 31) << 20) | (((w >> 12) & 0xFF) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3FF) << 1)
                off = _sx(imm, 21)
                if off == 0 and rd == 0:
                    break  # halt loop
                self.set(rd, nxt)
                nxt = pc + off
            elif opc == 0x57 and f3 == 7 and not (w >> 31):  # vsetvli
                vtype = (w >> 20) & 0x7FF
                sew = 8 << ((vtype >> 3) & 7)
                lmul = LMUL_DECODE.get(vtype & 7)
                if lmul is None or sew > 32:
                    raise EmulationError(f"illegal vtype {vtype:#x}")
                vlmax = int(self.vlen * lmul // sew)
                avl = R[rs1] if rs1 else (vlmax if rd else self.vl)
                self.vl, self.sew, self.lmul = min(avl, vlmax), sew, lmul
                self.set(rd, self.vl)
            elif opc == 0x07 and f3 in (0, 6) and ((w >> 25) & 0x7F) == 1 and rs2 == 0:  # vle8/vle32
                eew = 8 if f3 == 0 else 32
                b = eew // 8
                base = rd * self.vbytes
                emul = eew / self.sew * self.lmul
                if base + max(emul, 1) * self.vbytes > len(self.vrf):
                    raise EmulationError("vector load group exceeds v31")
                addr = R[rs1]
                for i in range(self.vl):
                    self.vrf[base + i * b: base + (i + 1) * b] = self.load(addr + i * b, b).to_bytes(b, "little")
            else:
                for spec in self.custom:
                    if spec.matches(w):
                        self.exec_custom(spec, spec.decode(w))
                        break
                else:
                    raise EmulationError(f"illegal instruction {w:08x} at {pc:#x}")
            pc = nxt
        return EmuResult(self.mem, list(R), self.meas, steps, self.qops, self.sv, self.trace)
