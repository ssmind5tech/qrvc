"""IR -> IR passes: decomposition to a target's native gate set, and peephole optimisation."""
from __future__ import annotations

import math
from functools import lru_cache

from . import gates as G
from .errors import CompileError
from .ir import BarrierOp, Circuit, DelayOp, GateOp, IfOp, MeasureOp, ResetOp

TWO_PI = 2 * math.pi


# --------------------------------------------------------------------------- decomposition

class Decomposer:
    def __init__(self, native: set[str]):
        self.native = frozenset(native)

    @lru_cache(maxsize=None)
    def _plan(self, name: str, stack: frozenset = frozenset()) -> int | None:
        """Index of the first rule for `name` that fully reaches the native set, or None."""
        if name in self.native:
            return -1
        if name in stack:
            return None
        npar = G.SIGNATURES[name][0]
        dummy = tuple(0.3 + 0.1 * i for i in range(npar))
        for i, rule in enumerate(G.RULES.get(name, [])):
            if all(self._plan(g, stack | {name}) is not None for g, _, _ in rule(dummy)):
                return i
        return None

    def expand(self, op: GateOp) -> list[GateOp]:
        idx = self._plan(op.name)
        if idx is None:
            raise CompileError(
                f"gate '{op.name}' cannot be decomposed into this target's native gates "
                f"({', '.join(sorted(self.native))})", op.pos)
        if idx == -1:
            return [op]
        out: list[GateOp] = []
        for g, qpos, p in G.RULES[op.name][idx](op.params):
            out.extend(self.expand(GateOp(g, tuple(op.qubits[k] for k in qpos), tuple(p), op.pos)))
        return out

    def run(self, ops: list) -> list:
        out = []
        for op in ops:
            if isinstance(op, GateOp):
                out.extend(self.expand(op))
            elif isinstance(op, IfOp):
                out.append(IfOp(op.cond, self.run(op.body), self.run(op.orelse), op.pos))
            else:
                out.append(op)
        return out


def decompose(circ: Circuit, native: set[str]) -> Circuit:
    return Circuit(circ.n_qubits, circ.n_clbits, Decomposer(native).run(circ.ops),
                   circ.qregs, circ.cregs, circ.warnings)


# --------------------------------------------------------------------------- peephole

def _norm_angle(a: float) -> float:
    a = math.fmod(a, 2 * TWO_PI)  # rotations have period 4*pi (2*pi up to global phase)
    return a


def _is_identity_rotation(a: float) -> bool:
    r = math.fmod(abs(a), TWO_PI)
    return min(r, TWO_PI - r) < 1e-12


def peephole(ops: list) -> list:
    """Cancel adjacent inverse pairs and merge adjacent same-axis rotations.

    'Adjacent' means no other operation touches any of the involved qubits in between.
    Runs to a fixed point. Control flow and non-gate ops act as barriers on their qubits
    (IfOp bodies are optimised independently and fence every qubit)."""
    changed = True
    while changed:
        changed = False
        out: list = []
        last: dict[int, int] = {}  # qubit -> index in `out` of the last op touching it
        for op in ops:
            if isinstance(op, IfOp):
                op = IfOp(op.cond, peephole(op.body), peephole(op.orelse), op.pos)
                out.append(op)
                last = {}  # control flow fences every qubit
                continue
            qubits = _qubits_of(op)
            if isinstance(op, GateOp):
                prev_idx = {last.get(q) for q in op.qubits}
                if len(prev_idx) == 1 and None not in prev_idx:
                    j = prev_idx.pop()
                    prev = out[j]
                    if isinstance(prev, GateOp) and prev.qubits == op.qubits:
                        merged = _combine(prev, op)
                        if merged is not None:
                            changed = True
                            out[j] = None  # tombstone
                            for q in op.qubits:
                                last.pop(q, None)
                            if merged != "cancel":
                                out.append(merged)
                                for q in merged.qubits:
                                    last[q] = len(out) - 1
                            # earlier ops on these qubits are not re-linked (conservative);
                            # the fixed-point loop catches newly exposed pairs next round
                            continue
            out.append(op)
            for q in qubits:
                last[q] = len(out) - 1
        ops = [o for o in out if o is not None]
    return ops


def _qubits_of(op) -> tuple[int, ...]:
    if isinstance(op, GateOp):
        return op.qubits
    if isinstance(op, (MeasureOp, ResetOp)):
        return (op.qubit,)
    if isinstance(op, (BarrierOp, DelayOp)):
        return op.qubits
    return ()


def _combine(a: GateOp, b: GateOp):
    if a.name == b.name and a.name in G.SELF_INVERSE:
        return "cancel"
    if (a.name, b.name) in G.INVERSE_PAIRS:
        return "cancel"
    if a.name == b.name and a.name in G.ROTATIONS:
        ang = _norm_angle(a.params[0] + b.params[0])
        if _is_identity_rotation(ang):
            return "cancel"
        return GateOp(a.name, a.qubits, (ang,), a.pos)
    return None


def optimize(circ: Circuit) -> Circuit:
    return Circuit(circ.n_qubits, circ.n_clbits, peephole(circ.ops), circ.qregs, circ.cregs, circ.warnings)
