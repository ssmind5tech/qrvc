"""Built-in gate library (OpenQASM 3 stdgates.inc + OpenQASM 2 qelib1.inc).

For every gate we know:
  * its signature (number of angle parameters, number of qubits),
  * its exact unitary (used by the reference simulator),
  * one or more decompositions into simpler gates (used to reach a target's native set).

Decompositions are exact up to a *global* phase of the whole gate, which is unobservable
because every decomposition is applied to top-level (uncontrolled) gates.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

pi = math.pi

# name -> (n_params, n_qubits)
SIGNATURES: dict[str, tuple[int, int]] = {
    "id": (0, 1), "x": (0, 1), "y": (0, 1), "z": (0, 1), "h": (0, 1),
    "s": (0, 1), "sdg": (0, 1), "t": (0, 1), "tdg": (0, 1), "sx": (0, 1), "sxdg": (0, 1),
    "rx": (1, 1), "ry": (1, 1), "rz": (1, 1), "p": (1, 1),
    "u1": (1, 1), "u2": (2, 1), "u3": (3, 1), "u": (3, 1),
    "cx": (0, 2), "cy": (0, 2), "cz": (0, 2), "ch": (0, 2), "swap": (0, 2),
    "crx": (1, 2), "cry": (1, 2), "crz": (1, 2), "cp": (1, 2),
    "cu1": (1, 2), "cu3": (3, 2), "cu": (4, 2),
    "rxx": (1, 2), "ryy": (1, 2), "rzz": (1, 2),
    "ccx": (0, 3), "cswap": (0, 3),
}

ALIASES = {
    "U": "u3", "CX": "cx", "cnot": "cx", "phase": "p", "cphase": "cp",
    "toffoli": "ccx", "fredkin": "cswap", "i": "id",
}

# Gates that are inverses of each other with no parameters (for peephole cancellation)
SELF_INVERSE = {"x", "y", "z", "h", "cx", "cz", "swap", "ccx", "cswap", "id"}
INVERSE_PAIRS = {("s", "sdg"), ("sdg", "s"), ("t", "tdg"), ("tdg", "t"), ("sx", "sxdg"), ("sxdg", "sx")}
ROTATIONS = {"rx", "ry", "rz"}


def canonical(name: str) -> str:
    return ALIASES.get(name, name)


# --------------------------------------------------------------------------- matrices

def _u3(t: float, p: float, l: float) -> np.ndarray:
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -np.exp(1j * l) * s],
                     [np.exp(1j * p) * s, np.exp(1j * (p + l)) * c]], dtype=complex)


def _controlled(u: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=complex)
    m[2:, 2:] = u
    return m


SQ2 = 1 / math.sqrt(2)


def matrix(name: str, params: tuple[float, ...] = ()) -> np.ndarray:
    """Exact unitary. Qubit order: first listed qubit is the most significant index."""
    n = name
    if n == "id":
        return np.eye(2, dtype=complex)
    if n == "x":
        return np.array([[0, 1], [1, 0]], dtype=complex)
    if n == "y":
        return np.array([[0, -1j], [1j, 0]], dtype=complex)
    if n == "z":
        return np.diag([1, -1]).astype(complex)
    if n == "h":
        return np.array([[1, 1], [1, -1]], dtype=complex) * SQ2
    if n == "s":
        return np.diag([1, 1j])
    if n == "sdg":
        return np.diag([1, -1j])
    if n == "t":
        return np.diag([1, np.exp(1j * pi / 4)])
    if n == "tdg":
        return np.diag([1, np.exp(-1j * pi / 4)])
    if n == "sx":
        return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
    if n == "sxdg":
        return 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]], dtype=complex)
    if n == "rx":
        (t,) = params
        c, s = math.cos(t / 2), math.sin(t / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    if n == "ry":
        (t,) = params
        c, s = math.cos(t / 2), math.sin(t / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    if n == "rz":
        (t,) = params
        return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])
    if n in ("p", "u1"):
        (l,) = params
        return np.diag([1, np.exp(1j * l)])
    if n == "u2":
        p, l = params
        return _u3(pi / 2, p, l)
    if n in ("u3", "u"):
        return _u3(*params)
    if n == "cx":
        return _controlled(matrix("x"))
    if n == "cy":
        return _controlled(matrix("y"))
    if n == "cz":
        return _controlled(matrix("z"))
    if n == "ch":
        return _controlled(matrix("h"))
    if n == "swap":
        return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    if n in ("crx", "cry", "crz"):
        return _controlled(matrix(n[1:], params))
    if n in ("cp", "cu1"):
        return _controlled(matrix("p", params))
    if n == "cu3":
        return _controlled(_u3(*params))
    if n == "cu":
        t, p, l, g = params
        return _controlled(np.exp(1j * g) * _u3(t, p, l))
    if n in ("rxx", "ryy", "rzz"):
        (t,) = params
        pm = matrix(n[1])  # x / y / z
        k = np.kron(pm, pm)
        return math.cos(t / 2) * np.eye(4) - 1j * math.sin(t / 2) * k
    if n == "ccx":
        m = np.eye(8, dtype=complex)
        m[6:, 6:] = matrix("x")
        return m
    if n == "cswap":
        m = np.eye(8, dtype=complex)
        m[5, 5] = m[6, 6] = 0
        m[5, 6] = m[6, 5] = 1
        return m
    raise KeyError(name)


# --------------------------------------------------------------------------- decompositions
# A rule maps (params) -> list of (gate, qubit_positions, params).  Qubit positions index
# into the original gate's qubit list.

Step = tuple[str, tuple[int, ...], tuple[float, ...]]
Rule = Callable[[tuple[float, ...]], list[Step]]

# Multiple alternative rules per gate; the decomposer picks the first one that is realisable
# with the target's native set.
RULES: dict[str, list[Rule]] = {
    # ---- trivial / phase-equivalent single-qubit rewrites
    "id": [lambda p: []],
    "p": [lambda p: [("rz", (0,), (p[0],))]],
    "u1": [lambda p: [("rz", (0,), (p[0],))]],
    "u2": [lambda p: [("u3", (0,), (pi / 2, p[0], p[1]))]],
    "u": [lambda p: [("u3", (0,), p)]],
    "u3": [lambda p: [("rz", (0,), (p[2],)), ("ry", (0,), (p[0],)), ("rz", (0,), (p[1],))]],
    # ---- base single-qubit gates, expressed via rotations (fallbacks)
    "x": [lambda p: [("rx", (0,), (pi,))], lambda p: [("h", (0,), ()), ("z", (0,), ()), ("h", (0,), ())]],
    "y": [lambda p: [("ry", (0,), (pi,))], lambda p: [("z", (0,), ()), ("x", (0,), ())]],
    "z": [lambda p: [("rz", (0,), (pi,))], lambda p: [("s", (0,), ()), ("s", (0,), ())],
          lambda p: [("h", (0,), ()), ("x", (0,), ()), ("h", (0,), ())]],
    "h": [lambda p: [("z", (0,), ()), ("ry", (0,), (pi / 2,))],
          lambda p: [("rz", (0,), (pi,)), ("ry", (0,), (pi / 2,))]],
    "s": [lambda p: [("rz", (0,), (pi / 2,))], lambda p: [("t", (0,), ()), ("t", (0,), ())]],
    "sdg": [lambda p: [("rz", (0,), (-pi / 2,))], lambda p: [("s", (0,), ()), ("z", (0,), ())]],
    "t": [lambda p: [("rz", (0,), (pi / 4,))]],
    "tdg": [lambda p: [("rz", (0,), (-pi / 4,))]],
    "sx": [lambda p: [("rx", (0,), (pi / 2,))],
           lambda p: [("sdg", (0,), ()), ("h", (0,), ()), ("sdg", (0,), ())]],
    "sxdg": [lambda p: [("rx", (0,), (-pi / 2,))],
             lambda p: [("s", (0,), ()), ("h", (0,), ()), ("s", (0,), ())]],
    "rx": [lambda p: [("h", (0,), ()), ("rz", (0,), (p[0],)), ("h", (0,), ())]],
    "ry": [lambda p: [("sdg", (0,), ()), ("rx", (0,), (p[0],)), ("s", (0,), ())]],
    "rz": [lambda p: [("h", (0,), ()), ("rx", (0,), (p[0],)), ("h", (0,), ())]],
    # ---- two-qubit
    "cx": [lambda p: [("h", (1,), ()), ("cz", (0, 1), ()), ("h", (1,), ())]],
    "cz": [lambda p: [("h", (1,), ()), ("cx", (0, 1), ()), ("h", (1,), ())]],
    "cy": [lambda p: [("sdg", (1,), ()), ("cx", (0, 1), ()), ("s", (1,), ())]],
    "ch": [lambda p: [("s", (1,), ()), ("h", (1,), ()), ("t", (1,), ()), ("cx", (0, 1), ()),
                      ("tdg", (1,), ()), ("h", (1,), ()), ("sdg", (1,), ())]],
    "swap": [lambda p: [("cx", (0, 1), ()), ("cx", (1, 0), ()), ("cx", (0, 1), ())]],
    "crz": [lambda p: [("rz", (1,), (p[0] / 2,)), ("cx", (0, 1), ()),
                       ("rz", (1,), (-p[0] / 2,)), ("cx", (0, 1), ())]],
    "cry": [lambda p: [("ry", (1,), (p[0] / 2,)), ("cx", (0, 1), ()),
                       ("ry", (1,), (-p[0] / 2,)), ("cx", (0, 1), ())]],
    "crx": [lambda p: [("h", (1,), ()), ("crz", (0, 1), p), ("h", (1,), ())]],
    "cp": [lambda p: [("p", (0,), (p[0] / 2,)), ("cx", (0, 1), ()), ("p", (1,), (-p[0] / 2,)),
                      ("cx", (0, 1), ()), ("p", (1,), (p[0] / 2,))]],
    "cu1": [lambda p: [("cp", (0, 1), p)]],
    "cu3": [lambda p: [("cu", (0, 1), (p[0], p[1], p[2], 0.0))]],
    "cu": [lambda p: [
        ("p", (0,), (p[3],)),
        ("p", (0,), ((p[2] + p[1]) / 2,)), ("p", (1,), ((p[2] - p[1]) / 2,)),
        ("cx", (0, 1), ()), ("u3", (1,), (-p[0] / 2, 0.0, -(p[1] + p[2]) / 2)),
        ("cx", (0, 1), ()), ("u3", (1,), (p[0] / 2, p[1], 0.0))]],
    "rzz": [lambda p: [("cx", (0, 1), ()), ("rz", (1,), (p[0],)), ("cx", (0, 1), ())]],
    "rxx": [lambda p: [("h", (0,), ()), ("h", (1,), ()), ("rzz", (0, 1), p), ("h", (0,), ()), ("h", (1,), ())]],
    "ryy": [lambda p: [("rx", (0,), (pi / 2,)), ("rx", (1,), (pi / 2,)), ("rzz", (0, 1), p),
                       ("rx", (0,), (-pi / 2,)), ("rx", (1,), (-pi / 2,))]],
    # ---- three-qubit
    "ccx": [lambda p: [
        ("h", (2,), ()), ("cx", (1, 2), ()), ("tdg", (2,), ()), ("cx", (0, 2), ()), ("t", (2,), ()),
        ("cx", (1, 2), ()), ("tdg", (2,), ()), ("cx", (0, 2), ()), ("t", (1,), ()), ("t", (2,), ()),
        ("h", (2,), ()), ("cx", (0, 1), ()), ("t", (0,), ()), ("tdg", (1,), ()), ("cx", (0, 1), ())]],
    "cswap": [lambda p: [("cx", (2, 1), ()), ("ccx", (0, 1, 2), ()), ("cx", (2, 1), ())]],
}
