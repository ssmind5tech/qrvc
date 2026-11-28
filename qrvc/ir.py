"""Flat intermediate representation and the AST -> IR lowering pass.

After lowering, every qubit and classical bit is a global integer index, every loop is
unrolled, every custom gate is inlined, every angle is a float, and register broadcasts are
expanded into individual operations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import gates as G
from . import parser as P
from .errors import CompileError, SourcePos, Warning_


# --------------------------------------------------------------------------- IR

@dataclass
class GateOp:
    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()
    pos: SourcePos | None = None


@dataclass
class MeasureOp:
    qubit: int
    clbit: int | None
    pos: SourcePos | None = None


@dataclass
class ResetOp:
    qubit: int
    pos: SourcePos | None = None


@dataclass
class BarrierOp:
    qubits: tuple[int, ...]
    pos: SourcePos | None = None


@dataclass
class DelayOp:
    qubits: tuple[int, ...]
    ns: float
    pos: SourcePos | None = None


@dataclass
class Cond:
    """Condition 'packed value of clbits == value' (optionally negated).

    clbits[0] is the least significant bit, matching OpenQASM register semantics."""
    clbits: tuple[int, ...]
    value: int
    negate: bool = False


@dataclass
class IfOp:
    cond: Cond
    body: list
    orelse: list
    pos: SourcePos | None = None


Op = GateOp | MeasureOp | ResetOp | BarrierOp | DelayOp | IfOp


@dataclass
class Circuit:
    n_qubits: int
    n_clbits: int
    ops: list
    qregs: dict[str, tuple[int, int]] = field(default_factory=dict)  # name -> (offset, size)
    cregs: dict[str, tuple[int, int]] = field(default_factory=dict)
    warnings: list[Warning_] = field(default_factory=list)

    def walk(self, ops=None):
        for op in (self.ops if ops is None else ops):
            yield op
            if isinstance(op, IfOp):
                yield from self.walk(op.body)
                yield from self.walk(op.orelse)

    def stats(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for op in self.walk():
            key = op.name if isinstance(op, GateOp) else type(op).__name__.replace("Op", "").lower()
            out[key] = out.get(key, 0) + 1
        return out


# --------------------------------------------------------------------------- expressions

FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "ln": math.log,
    "sqrt": math.sqrt, "arcsin": math.asin, "arccos": math.acos, "arctan": math.atan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "log": math.log,
}
CONSTS = {"pi": math.pi, "π": math.pi, "tau": 2 * math.pi, "τ": 2 * math.pi,
          "euler": math.e, "ℇ": math.e}


def eval_expr(e, env: dict[str, float], pos: SourcePos | None = None) -> float:
    kind = e[0]
    if kind == "num":
        return e[1]
    if kind == "id":
        name = e[1]
        if name in env:
            return env[name]
        if name in CONSTS:
            return CONSTS[name]
        raise CompileError(f"unknown identifier '{name}' in expression", e[2])
    if kind == "neg":
        return -eval_expr(e[1], env, pos)
    if kind == "not":
        return 0 if eval_expr(e[1], env, pos) else 1
    if kind == "bin":
        op, a, b = e[1], eval_expr(e[2], env, pos), eval_expr(e[3], env, pos)
        if op == "+": return a + b
        if op == "-": return a - b
        if op == "*": return a * b
        if op == "/":
            if b == 0:
                raise CompileError("division by zero in expression", pos)
            r = a / b
            return int(r) if isinstance(a, int) and isinstance(b, int) and a % b == 0 else r
        if op == "%": return a % b
        if op in ("^", "**"): return a ** b
        if op == "==": return int(a == b)
        if op == "!=": return int(a != b)
        if op == "<": return int(a < b)
        if op == ">": return int(a > b)
        if op == "<=": return int(a <= b)
        if op == ">=": return int(a >= b)
        if op == "&&": return int(bool(a) and bool(b))
        if op == "||": return int(bool(a) or bool(b))
    if kind == "call":
        fname, args, cpos = e[1], e[2], e[3]
        if fname not in FUNCS:
            raise CompileError(f"unknown function '{fname}'", cpos)
        return FUNCS[fname](*[eval_expr(a, env, pos) for a in args])
    if kind == "index":
        raise CompileError(f"indexing '{e[1]}[..]' is not allowed in a numeric expression", e[3])
    raise CompileError("unsupported expression", pos)


def eval_int(e, env, pos) -> int:
    v = eval_expr(e, env, pos)
    if isinstance(v, float):
        if abs(v - round(v)) > 1e-9:
            raise CompileError(f"expected an integer, got {v}", pos)
        v = int(round(v))
    return v


# --------------------------------------------------------------------------- lowering

BUILTIN_INCLUDES = {"stdgates.inc", "qelib1.inc"}
MAX_UNROLLED_OPS = 1_000_000


class Lowerer:
    def __init__(self) -> None:
        self.qregs: dict[str, tuple[int, int]] = {}
        self.cregs: dict[str, tuple[int, int]] = {}
        self.n_q = 0
        self.n_c = 0
        self.gatedefs: dict[str, P.GateDef] = {}
        self.consts: dict[str, float] = {}
        self.warnings: list[Warning_] = []
        self.count = 0

    # -- argument resolution
    def resolve_q(self, q: P.QArg, env) -> list[int]:
        if q.name not in self.qregs:
            if q.name in self.cregs:
                raise CompileError(f"'{q.name}' is a classical register, expected qubits", q.pos)
            raise CompileError(f"undeclared qubit register '{q.name}'", q.pos)
        off, size = self.qregs[q.name]
        if q.index is not None:
            k = eval_int(q.index, env, q.pos)
            if k < 0:
                k += size
            if not 0 <= k < size:
                raise CompileError(f"index {k} out of range for '{q.name}' (size {size})", q.pos)
            return [off + k]
        if q.range is not None:
            a, step, b = (eval_int(x, env, q.pos) for x in q.range)
            if step == 0:
                raise CompileError("range step cannot be zero", q.pos)
            idx = list(range(a, b + (1 if step > 0 else -1), step))
            for k in idx:
                if not 0 <= k < size:
                    raise CompileError(f"range index {k} out of range for '{q.name}'", q.pos)
            return [off + k for k in idx]
        return list(range(off, off + size))

    def resolve_c(self, c: P.CArg, env) -> list[int]:
        if c.name not in self.cregs:
            if c.name in self.qregs:
                raise CompileError(f"'{c.name}' is a qubit register, expected classical bits", c.pos)
            raise CompileError(f"undeclared classical register '{c.name}'", c.pos)
        off, size = self.cregs[c.name]
        if c.index is not None:
            k = eval_int(c.index, env, c.pos)
            if k < 0:
                k += size
            if not 0 <= k < size:
                raise CompileError(f"index {k} out of range for '{c.name}' (size {size})", c.pos)
            return [off + k]
        return list(range(off, off + size))

    # -- conditions
    def lower_cond(self, e, env, pos) -> Cond:
        # c[i] / c  (truthy), !c[i], c[i] == v, c == v, c != v
        def operand(x):
            if x[0] == "index":
                k = eval_int(x[2], env, x[3])
                name = x[1]
                if name not in self.cregs:
                    raise CompileError(f"'{name}' is not a classical register", x[3])
                off, size = self.cregs[name]
                if not 0 <= k < size:
                    raise CompileError(f"index {k} out of range for '{name}'", x[3])
                return (off + k,)
            if x[0] == "id" and x[1] in self.cregs:
                off, size = self.cregs[x[1]]
                return tuple(range(off, off + size))
            return None

        if e[0] == "not":
            inner = self.lower_cond(e[1], env, pos)
            return Cond(inner.clbits, inner.value, not inner.negate)
        bits = operand(e)
        if bits is not None:
            if len(bits) == 1:
                return Cond(bits, 1)
            return Cond(bits, 0, negate=True)  # register truthiness: value != 0
        if e[0] == "bin" and e[1] in ("==", "!="):
            lhs, rhs = e[2], e[3]
            bits = operand(lhs)
            other = rhs
            if bits is None:
                bits, other = operand(rhs), lhs
            if bits is None:
                raise CompileError("condition must compare a bit or bit register with a constant", pos)
            val = eval_int(other, env, pos)
            if val < 0 or val >= (1 << len(bits)):
                self.warnings.append(Warning_(f"condition value {val} can never match a {len(bits)}-bit register", pos))
            return Cond(bits, val, negate=(e[1] == "!="))
        raise CompileError("unsupported condition: use c[i], !c[i], c[i] == v or c == v", pos)

    # -- statements
    def lower_block(self, stmts, env, qmap=None, in_gate=False) -> list:
        out: list = []
        for s in stmts:
            out.extend(self.lower_stmt(s, env, qmap, in_gate))
        return out

    def _check_budget(self, pos):
        self.count += 1
        if self.count > MAX_UNROLLED_OPS:
            raise CompileError("program expands to more than 1,000,000 operations after unrolling", pos)

    def lower_stmt(self, s, env, qmap, in_gate) -> list:
        if isinstance(s, P.Include):
            if s.filename not in BUILTIN_INCLUDES:
                raise CompileError(f"cannot include '{s.filename}': only stdgates.inc / qelib1.inc are built in", s.pos)
            return []
        if in_gate and not isinstance(s, (P.GateCall, P.Barrier)):
            raise CompileError("only gate calls and barriers are allowed inside a gate body", s.pos)
        if isinstance(s, P.RegDecl):
            if s.name in self.qregs or s.name in self.cregs or s.name in self.consts:
                raise CompileError(f"'{s.name}' is already declared", s.pos)
            size = 1 if s.size is None else eval_int(s.size, env, s.pos)
            if size <= 0:
                raise CompileError("register size must be positive", s.pos)
            if s.kind == "qubit":
                self.qregs[s.name] = (self.n_q, size)
                self.n_q += size
            else:
                self.cregs[s.name] = (self.n_c, size)
                self.n_c += size
            return []
        if isinstance(s, P.ConstDecl):
            self.consts[s.name] = eval_expr(s.value, env, s.pos)
            env[s.name] = self.consts[s.name]
            return []
        if isinstance(s, P.GateDef):
            if s.name in self.gatedefs:
                raise CompileError(f"gate '{s.name}' is already defined", s.pos)
            if G.canonical(s.name) in G.SIGNATURES:
                # redefinition of a standard gate (e.g. user copied qelib1) -> keep builtin
                self.warnings.append(Warning_(f"ignoring redefinition of built-in gate '{s.name}'", s.pos))
                return []
            self.gatedefs[s.name] = s
            return []
        if isinstance(s, P.GateCall):
            return self.lower_call(s, env, qmap)
        if isinstance(s, P.Measure):
            qs = self.resolve_q(s.qarg, env)
            if s.carg is None:
                return [MeasureOp(q, None, s.pos) for q in qs]
            cs = self.resolve_c(s.carg, env)
            if len(qs) != len(cs):
                raise CompileError(f"measure size mismatch: {len(qs)} qubits into {len(cs)} bits", s.pos)
            for _ in qs:
                self._check_budget(s.pos)
            return [MeasureOp(q, c, s.pos) for q, c in zip(qs, cs)]
        if isinstance(s, P.Reset):
            return [ResetOp(q, s.pos) for q in self.resolve_q(s.qarg, env)]
        if isinstance(s, P.Barrier):
            if qmap is not None:
                qs = [q for a in s.qargs for q in self._gate_qarg(a, qmap)] if s.qargs else list(qmap.values())
            else:
                qs = [q for a in s.qargs for q in self.resolve_q(a, env)] if s.qargs else list(range(self.n_q))
            return [BarrierOp(tuple(qs), s.pos)]
        if isinstance(s, P.Delay):
            val, unit = s.duration
            v = eval_expr(val, env, s.pos)
            if unit == "dt":
                raise CompileError("'dt' durations are target-dependent and not supported; use ns/us", s.pos)
            ns = v * P.DURATION_UNITS[unit]
            qs = [q for a in s.qargs for q in self.resolve_q(a, env)] if s.qargs else list(range(self.n_q))
            return [DelayOp(tuple(qs), ns, s.pos)]
        if isinstance(s, P.If):
            cond = self.lower_cond(s.cond, env, s.pos)
            body = self.lower_block(s.body, dict(env))
            orelse = self.lower_block(s.orelse, dict(env))
            return [IfOp(cond, body, orelse, s.pos)]
        if isinstance(s, P.For):
            it = s.iterable
            if it[0] == "range":
                a, step, b = (eval_int(x, env, s.pos) for x in it[1:])
                if step == 0:
                    raise CompileError("loop step cannot be zero", s.pos)
                values = range(a, b + (1 if step > 0 else -1), step)
            else:
                values = [eval_expr(x, env, s.pos) for x in it[1]]
            out = []
            for v in values:
                e2 = dict(env)
                e2[s.var] = v
                out.extend(self.lower_block(s.body, e2))
            return out
        raise CompileError(f"unsupported statement {type(s).__name__}", s.pos)

    def _gate_qarg(self, a: P.QArg, qmap: dict[str, int]) -> list[int]:
        if a.index is not None or a.range is not None:
            raise CompileError("qubit arguments inside a gate body cannot be indexed", a.pos)
        if a.name not in qmap:
            raise CompileError(f"unknown qubit argument '{a.name}' in gate body", a.pos)
        return [qmap[a.name]]

    def lower_call(self, s: P.GateCall, env, qmap) -> list:
        name = G.canonical(s.name)
        params = tuple(float(eval_expr(p, env, s.pos)) for p in s.params)
        # resolve qubit args (each is a list, maybe length > 1 => broadcast)
        if qmap is not None:
            args = [self._gate_qarg(a, qmap) for a in s.qargs]
        else:
            args = [self.resolve_q(a, env) for a in s.qargs]
        if name in G.SIGNATURES:
            npar, nq = G.SIGNATURES[name]
        elif s.name in self.gatedefs:
            d = self.gatedefs[s.name]
            npar, nq = len(d.params), len(d.qubits)
        else:
            raise CompileError(f"unknown gate '{s.name}'", s.pos)
        if len(params) != npar:
            raise CompileError(f"gate '{s.name}' takes {npar} parameter(s), got {len(params)}", s.pos)
        if len(args) != nq:
            raise CompileError(f"gate '{s.name}' acts on {nq} qubit(s), got {len(args)}", s.pos)
        sizes = {len(a) for a in args if len(a) != 1}
        if len(sizes) > 1:
            raise CompileError("broadcast registers must all have the same size", s.pos)
        width = sizes.pop() if sizes else 1
        out = []
        for k in range(width):
            qs = tuple(a[k] if len(a) > 1 else a[0] for a in args)
            if len(set(qs)) != len(qs):
                raise CompileError(f"gate '{s.name}' applied to duplicate qubits {qs}", s.pos)
            if name in G.SIGNATURES:
                self._check_budget(s.pos)
                out.append(GateOp(name, qs, params, s.pos))
            else:
                d = self.gatedefs[s.name]
                genv = dict(self.consts)
                genv.update(zip(d.params, params))
                gmap = dict(zip(d.qubits, qs))
                out.extend(self.lower_block(d.body, genv, gmap, in_gate=True))
        return out


def lower(prog: P.Program) -> Circuit:
    lw = Lowerer()
    env: dict[str, float] = {}
    ops = lw.lower_block(prog.statements, env)
    if lw.n_q == 0:
        raise CompileError("program declares no qubits")
    return Circuit(lw.n_q, lw.n_c, ops, lw.qregs, lw.cregs, lw.warnings)


def compile_source(src: str, filename: str = "<input>") -> Circuit:
    return lower(P.parse(src, filename))
