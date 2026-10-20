"""Code generation: IR (already decomposed to native gates) -> RISC-V program.

Two strategies, selected by the target description:

scalar  One custom instruction per gate (e.g. rvq-ref).  Classical bits live in a byte array
        addressed by s0; `if` statements become ordinary RISC-V branches.

vector  RVV-based dispatch (e.g. HiSEP-Q 2.0).  The circuit is scheduled into ASAP layers;
        within a layer, all gates of the same type on disjoint qubits are packed into ONE
        vector instruction whose qubit indices are loaded from a data table with vle8.v.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

from .errors import CompileError, Warning_
from .ir import BarrierOp, Circuit, DelayOp, GateOp, IfOp, MeasureOp, ResetOp
from .rvasm import Program, reg, to_s32
from .target import Target


@dataclass
class CodegenResult:
    program: Program
    meta: dict
    warnings: list[Warning_] = field(default_factory=list)


def _fmt_angle(theta: float) -> str:
    for num, den in ((1, 1), (1, 2), (1, 4), (1, 8), (3, 4), (3, 2)):
        for sign in (1, -1):
            if abs(theta - sign * num * math.pi / den) < 1e-12:
                s = "-" if sign < 0 else ""
                n = "" if num == 1 else f"{num}*"
                d = "" if den == 1 else f"/{den}"
                return f"{s}{n}pi{d}"
    return f"{theta:.6g}"


def generate(circ: Circuit, tgt: Target) -> CodegenResult:
    if circ.n_qubits > tgt.max_qubits:
        raise CompileError(f"circuit uses {circ.n_qubits} qubits but target '{tgt.name}' supports {tgt.max_qubits}")
    if tgt.codegen == "scalar":
        return ScalarCodegen(circ, tgt).run()
    return VectorCodegen(circ, tgt).run()


# =========================================================================== scalar

class ScalarCodegen:
    CBITS = "__qrvc_cbits"

    def __init__(self, circ: Circuit, tgt: Target):
        self.c, self.t = circ, tgt
        self.p = Program()
        self.prefix = tgt.options.get("mnemonic_prefix", "q.")
        self.areg = tgt.options.get("angle_register", "t0")
        self.areg_val: int | None = None
        self.nlabel = 0
        self.warnings: list[Warning_] = []
        self.qcount = 0
        self.warned_delay = False

    def new_label(self, stem: str) -> str:
        self.nlabel += 1
        return f".L{stem}{self.nlabel}"

    def put_label(self, name: str) -> None:
        self.p.label(name)
        self.areg_val = None  # control-flow join: register contents unknown

    def q(self, word: int, text: str, comment: str = "") -> None:
        self.p.raw(word, text, comment)
        self.qcount += 1

    def run(self) -> CodegenResult:
        p = self.p
        p.label("_start")
        if self.c.n_clbits:
            if self.c.n_clbits > 2047:
                raise CompileError("scalar code generation supports at most 2047 classical bits")
            p.add_data(self.CBITS, "zero", [self.c.n_clbits], comment=f"{self.c.n_clbits} classical bits, one byte each")
            p.ins("la", "s0", self.CBITS, comment="s0 -> classical bit array")
        self.emit(self.c.ops)
        p.label("__qrvc_halt")
        p.ins("j", "__qrvc_halt", comment="end of program (halt loop)")
        meta = {"cbits_symbol": self.CBITS if self.c.n_clbits else None, "quantum_instructions": self.qcount}
        return CodegenResult(p, meta, self.warnings)

    def emit(self, ops) -> None:
        t, I = self.t, self.t.instrs
        for op in ops:
            if isinstance(op, GateOp):
                g = t.gates[op.name]
                if g.cls == "single":
                    self.q(I["gate1"].encode(gate=g.id, q0=op.qubits[0], rs1=0), f"{self.prefix}{op.name} q{op.qubits[0]}")
                elif g.cls == "rotation":
                    fx = t.angle_to_fixed(op.params[0])
                    if self.areg_val != fx:
                        self.p.ins("li", self.areg, to_s32(fx), comment=f"angle {_fmt_angle(op.params[0])}")
                        self.areg_val = fx
                    self.q(I["gate1"].encode(gate=g.id, q0=op.qubits[0], rs1=reg(self.areg)),
                           f"{self.prefix}{op.name} q{op.qubits[0]}, {self.areg}")
                else:
                    a, b = op.qubits
                    self.q(I["gate2"].encode(gate=g.id, q0=a, q1=b), f"{self.prefix}{op.name} q{a}, q{b}")
            elif isinstance(op, MeasureOp):
                self.q(I["measure"].encode(q0=op.qubit, rd=reg("t1")), f"{self.prefix}meas t1, q{op.qubit}")
                if op.clbit is not None:
                    self.p.ins("sb", "t1", op.clbit, "s0", comment=f"c[{op.clbit}] <- result")
            elif isinstance(op, ResetOp):
                self.q(I["reset"].encode(q0=op.qubit), f"{self.prefix}reset q{op.qubit}")
            elif isinstance(op, BarrierOp):
                self.q(I["sync"].encode(), f"{self.prefix}sync", "barrier")
            elif isinstance(op, DelayOp):
                if len(op.qubits) < self.c.n_qubits and not self.warned_delay:
                    self.warnings.append(Warning_(f"target '{t.name}' has a single global timeline: "
                                                  "delay applies to all qubits", op.pos))
                    self.warned_delay = True
                cycles = t.ns_to_cycles(op.ns)
                fld = next(f for f in I["wait"].fields if f.source == "cycles")
                while cycles > 0:
                    chunk = min(cycles, fld.mask)
                    self.q(I["wait"].encode(cycles=chunk), f"{self.prefix}wait {chunk}", f"{op.ns:g} ns")
                    cycles -= chunk
            elif isinstance(op, IfOp):
                self.emit_if(op)
            else:  # pragma: no cover
                raise CompileError(f"internal: unexpected op {op}")

    def emit_if(self, op: IfOp) -> None:
        p, cond = self.p, op.cond
        bits = cond.clbits
        if len(bits) == 1:
            p.ins("lbu", "t2", bits[0], "s0", comment=f"t2 <- c[{bits[0]}]")
        else:
            p.ins("li", "t2", 0)
            for i, b in enumerate(bits):
                p.ins("lbu", "t3", b, "s0", comment=f"bit {i} <- c[{b}]")
                if i:
                    p.ins("slli", "t3", "t3", i)
                p.ins("or", "t2", "t2", "t3")
        rhs = "zero"
        if cond.value:
            p.ins("li", "t3", cond.value)
            rhs = "t3"
        l_then, l_else, l_end = self.new_label("then"), self.new_label("else"), self.new_label("endif")
        has_else = bool(op.orelse)
        p.ins("bne" if cond.negate else "beq", "t2", rhs, l_then,
              comment=f"if ({'!' if cond.negate else ''}cond == {cond.value})")
        p.ins("j", l_else if has_else else l_end)
        self.put_label(l_then)
        self.emit(op.body)
        if has_else:
            p.ins("j", l_end)
            self.put_label(l_else)
            self.emit(op.orelse)
        self.put_label(l_end)


# =========================================================================== vector

LMULS = [("mf2", 0.5), ("m1", 1), ("m2", 2), ("m4", 4), ("m8", 8)]
V_POOL = ["v8", "v16"]   # qubit-index register groups (each can hold an m8 group)
V_ANG = "v24"            # rotation-angle group (e32, up to m8)
DATA = "__qrvc_data"


class VectorCodegen:
    def __init__(self, circ: Circuit, tgt: Target):
        self.c, self.t = circ, tgt
        self.p = Program()
        o = tgt.options
        self.prefix = o.get("mnemonic_prefix", "qv.")
        self.vlen = int(o.get("vlen", 128))
        self.blk = {"single": 12, "pair": 12, "rotation": 12, "measure": 12}
        self.blk.update(o.get("blk_imm", {}))
        self.meas_id = int(o.get("measure_gate_id", 0x68))
        self.resume_id = int(o.get("resume_gate_id", 0x78))
        self.emit_resume = bool(o.get("emit_resume", True))
        self.single_rs2 = int(o.get("single_rs2", 0))
        self.warnings: list[Warning_] = []
        self.tables: dict[tuple, str] = {}
        self.vtype: tuple | None = None       # (avl, sew, lmul)
        self.vcontent: dict[str, tuple] = {}  # vreg -> (table label, avl, eew)
        self.lru: list[str] = list(V_POOL)     # least recently used first
        self.scalar: dict[str, int] = {}      # scalar reg -> known value
        self.meas_clbits: list[int | None] = []
        self.qcount = 0
        self.gates_packed = 0

    # -- helpers
    def vlmax(self, lmul: float, sew: int = 8) -> int:
        return int(self.vlen * lmul // sew)

    def pick_lmul(self, n: int, sew: int = 8, limit: float = 8) -> str:
        for name, l in LMULS:
            if l <= limit and self.vlmax(l, sew) >= n:
                return name
        raise CompileError("internal: no LMUL fits")

    def li(self, r: str, v: int, comment: str = "") -> None:
        v = to_s32(v)
        if self.scalar.get(r) != v:
            self.p.ins("li", r, v, comment=comment)
            self.scalar[r] = v

    def table(self, kind: str, values: list[int], comment: str) -> str:
        key = (kind, tuple(values))
        if key not in self.tables:
            label = f"__qrvc_{'idx' if kind == 'byte' else 'ang'}{len(self.tables)}"
            self.p.add_data(label, kind, list(values), align=1 if kind == "byte" else 4, comment=comment)
            self.tables[key] = label
        return self.tables[key]

    def setvl(self, n: int, sew: int, lmul: str) -> None:
        if self.vtype != (n, sew, lmul):
            self.li("t1", n)
            self.p.ins("vsetvli", "zero", "t1", sew, lmul, comment=f"VL = {n}")
            self.vtype = (n, sew, lmul)

    def _touch(self, vr: str) -> None:
        if vr in self.lru:
            self.lru.remove(vr)
            self.lru.append(vr)

    def load(self, vr: str, values: list[int], eew: int, comment: str) -> None:
        kind = "byte" if eew == 8 else "word"
        label = self.table(kind, values, comment)
        state = (label, len(values), eew)
        self._touch(vr)
        if self.vcontent.get(vr) == state:
            return
        if self.p.data and self.p.data[1].label == label:  # first table sits at the data base
            ptr = "s1"
        else:
            self.p.ins("addi_sym", "a0", "s1", label, DATA)
            ptr = "a0"
        self.p.ins(f"vle{eew}.v", vr, ptr, comment=comment)
        self.vcontent[vr] = state

    def find(self, values: list[int], exclude: tuple = ()) -> str | None:
        key = ("byte", tuple(values))
        label = self.tables.get(key)
        for vr in V_POOL:
            if vr not in exclude and label and self.vcontent.get(vr) == (label, len(values), 8):
                return vr
        return None

    def indices(self, values: list[int], comment: str, exclude: tuple = ()) -> str:
        """Return a vector register holding `values`, loading into the LRU register if needed."""
        vr = self.find(values, exclude)
        if vr is None:
            vr = next(r for r in self.lru if r not in exclude)
            self.load(vr, values, 8, comment)
        else:
            self._touch(vr)
        return vr

    def q(self, word: int, text: str, comment: str = "") -> None:
        self.p.raw(word, text, comment)
        self.qcount += 1

    # -- scheduling
    def schedule(self) -> list[list]:
        n = self.c.n_qubits
        qf = [0] * n
        cf: dict[int, int] = {}
        layers: list[list] = []
        for op in self.c.ops:
            if isinstance(op, IfOp):
                raise CompileError(
                    f"target '{self.t.name}' has no documented way to move a measurement result into a "
                    "scalar register, so classical feedback ('if') is not supported; use the rvq-ref target",
                    op.pos)
            if isinstance(op, ResetOp):
                raise CompileError(f"target '{self.t.name}' does not define a reset instruction", op.pos)
            if isinstance(op, DelayOp):
                self.warnings.append(Warning_(
                    f"delay ignored: '{self.t.name}' expresses timing only through per-instruction Blk_imm", op.pos))
                continue
            if isinstance(op, BarrierOp):
                if op.qubits:
                    m = max(qf[q] for q in op.qubits)
                    for q in op.qubits:
                        qf[q] = m
                continue
            qs = op.qubits if isinstance(op, GateOp) else (op.qubit,)
            L = max(qf[q] for q in qs)
            if isinstance(op, MeasureOp) and op.clbit is not None:
                L = max(L, cf.get(op.clbit, 0))
                cf[op.clbit] = L + 1
            while len(layers) <= L:
                layers.append([])
            layers[L].append(op)
            for q in qs:
                qf[q] = L + 1
        return layers

    # -- main
    def run(self) -> CodegenResult:
        p = self.p
        p.label("_start")
        p.add_data(DATA, "byte", [], comment="start of qubit-index / angle tables")
        p.ins("la", "s1", DATA, comment="s1 -> table base")
        for layer in self.schedule():
            groups: OrderedDict[tuple, list] = OrderedDict()
            meas: list[MeasureOp] = []
            for op in layer:
                if isinstance(op, MeasureOp):
                    meas.append(op)
                    continue
                g = self.t.gates[op.name]
                groups.setdefault((g.cls, op.name), []).append(op)
            order = {"single": 0, "rotation": 1, "pair": 2}
            for (cls, name), ops in sorted(groups.items(), key=lambda kv: order[kv[0][0]]):
                if cls == "rotation":
                    self.emit_rotations(name, ops)
                else:
                    for k in range(0, len(ops), self.vlmax(8)):
                        self.emit_group(cls, name, ops[k:k + self.vlmax(8)])
            for k in range(0, len(meas), self.vlmax(8)):
                self.emit_measure(meas[k:k + self.vlmax(8)])
        p.label("__qrvc_halt")
        p.ins("j", "__qrvc_halt", comment="end of program (halt loop)")
        meta = {"measure_clbits": self.meas_clbits, "quantum_instructions": self.qcount,
                "gates_packed": self.gates_packed}
        return CodegenResult(p, meta, self.warnings)

    def emit_group(self, cls: str, name: str, ops: list[GateOp]) -> None:
        g = self.t.gates[name]
        n = len(ops)
        self.setvl(n, 8, self.pick_lmul(n))
        self.gates_packed += n
        if cls == "single":
            qs = [o.qubits[0] for o in ops]
            v = self.indices(qs, f"q{qs}")
            word = self.t.instrs["vsingle"].encode(gate=g.id, rs2=self.single_rs2, vs1=int(v[1:]), blk=self.blk["single"])
            self.q(word, f"{self.prefix}{name} {v}, x{self.single_rs2}, {self.blk['single']}",
                   f"{n}x {name} on q{qs}")
        else:
            ctrl = [o.qubits[0] for o in ops]
            tgt = [o.qubits[1] for o in ops]
            vc = self.find(ctrl)
            vt = self.find(tgt, exclude=(vc,) if vc else ())
            if vc is None:
                vc = self.indices(ctrl, f"ctrl q{ctrl}", exclude=(vt,) if vt else ())
            if vt is None:
                vt = self.indices(tgt, f"tgt q{tgt}", exclude=(vc,))
            self._touch(vc)
            self._touch(vt)
            word = self.t.instrs["vpair"].encode(gate=g.id, vs2=int(vc[1:]), vs1=int(vt[1:]), blk=self.blk["pair"])
            self.q(word, f"{self.prefix}{name} {vt}, {vc}, {self.blk['pair']}",
                   f"{n}x {name}: " + ", ".join(f"{a}->{b}" for a, b in zip(ctrl, tgt)))

    def emit_rotations(self, name: str, ops: list[GateOp]) -> None:
        g = self.t.gates[name]
        # same-angle subsets -> QV.ROT.G (up to 128 qubits);  mixed angles -> QV.ROT.V (up to 32)
        by_angle: OrderedDict[int, list] = OrderedDict()
        for o in ops:
            by_angle.setdefault(self.t.angle_to_fixed(o.params[0]), []).append(o)
        if len(by_angle) == 1 or len(ops) > self.vlmax(2):
            for fx, grp in by_angle.items():
                for k in range(0, len(grp), self.vlmax(8)):
                    chunk = grp[k:k + self.vlmax(8)]
                    qs = [o.qubits[0] for o in chunk]
                    self.setvl(len(chunk), 8, self.pick_lmul(len(chunk)))
                    v = self.indices(qs, f"q{qs}")
                    self.li("t0", fx, comment=f"angle {_fmt_angle(chunk[0].params[0])}")
                    word = self.t.instrs["vrot_g"].encode(gate=g.id, rs2=reg("t0"), vs1=int(v[1:]), blk=self.blk["rotation"])
                    self.q(word, f"{self.prefix}{name} {v}, t0, {self.blk['rotation']}",
                           f"{len(chunk)}x {name}({_fmt_angle(chunk[0].params[0])}) on q{qs}")
                    self.gates_packed += len(chunk)
            return
        n = len(ops)
        lm1 = self.pick_lmul(n, 8, limit=2)
        lm2 = {"mf2": "m2", "m1": "m4", "m2": "m8"}[lm1]
        qs = [o.qubits[0] for o in ops]
        angles = [self.t.angle_to_fixed(o.params[0]) for o in ops]
        self.setvl(n, 32, lm2)
        self.load(V_ANG, angles, 32, "angles (fixed point, 2^32 = 2pi)")
        self.setvl(n, 8, lm1)
        v = self.indices(qs, f"q{qs}")
        word = self.t.instrs["vrot_v"].encode(gate=g.id, vs2=24, vs1=int(v[1:]), blk=self.blk["rotation"])
        self.q(word, f"{self.prefix}{name}.v {v}, {V_ANG}, {self.blk['rotation']}",
               f"{n}x {name} with per-qubit angles on q{qs}")
        self.gates_packed += n

    def emit_measure(self, ops: list[MeasureOp]) -> None:
        n = len(ops)
        qs = [o.qubit for o in ops]
        self.setvl(n, 8, self.pick_lmul(n))
        v = self.indices(qs, f"q{qs}")
        vs = self.t.instrs["vsingle"]
        self.q(vs.encode(gate=self.meas_id, rs2=self.single_rs2, vs1=int(v[1:]), blk=self.blk["measure"]),
               f"{self.prefix}meas {v}, x{self.single_rs2}, {self.blk['measure']}",
               f"measure q{qs}; halt until readout")
        self.meas_clbits.extend(o.clbit for o in ops)
        if self.emit_resume:
            self.q(vs.encode(gate=self.resume_id, rs2=self.single_rs2, vs1=int(v[1:]), blk=self.blk["measure"]),
                   f"{self.prefix}resume {v}, x{self.single_rs2}, {self.blk['measure']}", "resume marker")
