"""Small dense statevector simulator.

Used twice: as the *reference* semantics of the source circuit, and as the quantum backend
of the RISC-V emulator that executes compiled programs.  Qubit 0 is the least significant
bit of basis-state indices (same convention as Qiskit).
"""
from __future__ import annotations

import numpy as np

from . import gates as G
from .ir import BarrierOp, Circuit, DelayOp, GateOp, IfOp, MeasureOp, ResetOp

MAX_SIM_QUBITS = 24


class StateVector:
    def __init__(self, n: int, rng: np.random.Generator | None = None):
        if n > MAX_SIM_QUBITS:
            raise ValueError(f"simulation limited to {MAX_SIM_QUBITS} qubits (circuit has {n})")
        self.n = n
        self.psi = np.zeros((2,) * n, dtype=complex)
        self.psi[(0,) * n] = 1.0
        self.rng = rng or np.random.default_rng()

    def _axis(self, q: int) -> int:
        # tensor axis 0 is the most significant qubit (n-1)
        return self.n - 1 - q

    def apply(self, name: str, qubits: tuple[int, ...], params: tuple[float, ...] = ()) -> None:
        m = G.matrix(name, tuple(params))
        k = len(qubits)
        axes = [self._axis(q) for q in qubits]
        m = m.reshape((2,) * (2 * k))
        moved = np.moveaxis(self.psi, axes, list(range(k)))
        out = np.tensordot(m, moved, axes=(list(range(k, 2 * k)), list(range(k))))
        self.psi = np.moveaxis(out, list(range(k)), axes)

    def prob1(self, q: int) -> float:
        a = self._axis(q)
        sl = [slice(None)] * self.n
        sl[a] = 1
        return float(np.sum(np.abs(self.psi[tuple(sl)]) ** 2))

    def measure(self, q: int) -> int:
        p1 = min(max(self.prob1(q), 0.0), 1.0)
        r = int(self.rng.random() < p1)
        a = self._axis(q)
        sl = [slice(None)] * self.n
        sl[a] = 1 - r
        self.psi[tuple(sl)] = 0
        norm = np.linalg.norm(self.psi)
        self.psi /= norm
        return r

    def reset(self, q: int) -> None:
        if self.measure(q) == 1:
            self.apply("x", (q,))

    def vector(self) -> np.ndarray:
        """Flat statevector, index bit i = qubit i."""
        return self.psi.reshape(-1)

    def probabilities(self) -> np.ndarray:
        return np.abs(self.vector()) ** 2


def has_midcircuit_behaviour(circ: Circuit) -> bool:
    """True if the circuit needs per-shot simulation (feedback, resets, or gates after measurement)."""
    measured: set[int] = set()
    for op in circ.ops:
        if isinstance(op, (IfOp, ResetOp)):
            return True
        if isinstance(op, MeasureOp):
            measured.add(op.qubit)
        elif isinstance(op, GateOp) and measured & set(op.qubits):
            return True
    return False


def final_state(circ: Circuit) -> np.ndarray:
    """Statevector before measurement, for circuits without mid-circuit behaviour."""
    sv = StateVector(circ.n_qubits)
    for op in circ.ops:
        if isinstance(op, GateOp):
            sv.apply(op.name, op.qubits, op.params)
    return sv.vector()


def _cond_true(cond, cbits: list[int]) -> bool:
    v = sum(cbits[b] << i for i, b in enumerate(cond.clbits))
    return (v == cond.value) != cond.negate


def run_shot(circ: Circuit, rng: np.random.Generator) -> list[int]:
    sv = StateVector(circ.n_qubits, rng)
    cbits = [0] * circ.n_clbits

    def ex(ops):
        for op in ops:
            if isinstance(op, GateOp):
                sv.apply(op.name, op.qubits, op.params)
            elif isinstance(op, MeasureOp):
                r = sv.measure(op.qubit)
                if op.clbit is not None:
                    cbits[op.clbit] = r
            elif isinstance(op, ResetOp):
                sv.reset(op.qubit)
            elif isinstance(op, IfOp):
                ex(op.body if _cond_true(op.cond, cbits) else op.orelse)
            elif isinstance(op, (BarrierOp, DelayOp)):
                pass
    ex(circ.ops)
    return cbits


def bits_to_key(cbits: list[int]) -> str:
    return "".join(str(b) for b in reversed(cbits)) if cbits else ""


def sample(circ: Circuit, shots: int, seed: int | None = None) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    counts: dict[str, int] = {}
    if not has_midcircuit_behaviour(circ):
        # fast path: sample final distribution once
        probs = np.abs(final_state(circ)) ** 2
        probs /= probs.sum()
        meas = [(op.qubit, op.clbit) for op in circ.ops if isinstance(op, MeasureOp)]
        outcomes = rng.choice(len(probs), size=shots, p=probs)
        for idx in outcomes:
            cbits = [0] * circ.n_clbits
            for q, c in meas:
                if c is not None:
                    cbits[c] = (int(idx) >> q) & 1
            k = bits_to_key(cbits)
            counts[k] = counts.get(k, 0) + 1
        return counts
    for _ in range(shots):
        k = bits_to_key(run_shot(circ, rng))
        counts[k] = counts.get(k, 0) + 1
    return counts
