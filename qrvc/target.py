"""Retargetable ISA descriptions.

A target is a TOML file describing
  * which gates are native and their gate IDs,
  * the bit layout of each custom instruction (as a list of [hi, lo, source] fields,
    where source is either a constant or an operand name),
  * code-generation options (scalar vs vector strategy, timing, angle encoding, ...).

The same description drives the encoder (compiler) and the decoder (emulator), so a new
custom extension can be supported by writing a TOML file, without touching Python code.
"""
from __future__ import annotations

import math
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .errors import CompileError

BUILTIN_DIR = Path(__file__).parent / "targets"

SCALAR_KINDS = {"gate1", "gate2", "measure", "reset", "wait", "sync"}
VECTOR_KINDS = {"vsingle", "vpair", "vrot_g", "vrot_v"}
GATE_CLASSES = {"single", "rotation", "pair"}


@dataclass
class FieldSpec:
    hi: int
    lo: int
    source: int | str  # constant value or operand name

    @property
    def width(self) -> int:
        return self.hi - self.lo + 1

    @property
    def mask(self) -> int:
        return (1 << self.width) - 1


@dataclass
class InstrSpec:
    kind: str
    mnemonic: str
    fields: list[FieldSpec]

    def operands(self) -> list[str]:
        return [f.source for f in self.fields if isinstance(f.source, str)]

    def encode(self, **ops: int) -> int:
        word = 0
        for f in self.fields:
            if isinstance(f.source, str):
                if f.source not in ops:
                    raise CompileError(f"internal: missing operand '{f.source}' for {self.mnemonic}")
                v = ops[f.source]
                if v < 0 or v > f.mask:
                    raise CompileError(
                        f"operand {f.source}={v} does not fit the {f.width}-bit field [{f.hi}:{f.lo}] of "
                        f"'{self.mnemonic}'")
            else:
                v = f.source
            word |= (v & f.mask) << f.lo
        return word

    def matches(self, word: int) -> bool:
        return all(((word >> f.lo) & f.mask) == f.source for f in self.fields if not isinstance(f.source, str))

    def decode(self, word: int) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.fields:
            if isinstance(f.source, str):
                out[f.source] = (word >> f.lo) & f.mask
        return out


@dataclass
class GateSpec:
    name: str
    cls: str  # single | rotation | pair
    id: int
    placeholder: bool = False


@dataclass
class Target:
    name: str
    description: str
    codegen: str  # scalar | vector
    march: str
    clock_mhz: float
    data_base: int
    max_qubits: int
    gates: dict[str, GateSpec]
    instrs: dict[str, InstrSpec]
    options: dict = field(default_factory=dict)
    source: str = ""
    references: list[str] = field(default_factory=list)

    @property
    def native(self) -> set[str]:
        return set(self.gates)

    def gate_by_id(self, cls: str, gid: int) -> GateSpec | None:
        for g in self.gates.values():
            if g.cls == cls and g.id == gid:
                return g
        return None

    def angle_to_fixed(self, theta: float) -> int:
        """Encode an angle as an unsigned 32-bit fixed-point word (2**32 == 2*pi)."""
        frac = (theta / (2 * math.pi)) % 1.0
        return int(round(frac * (1 << 32))) & 0xFFFFFFFF

    @staticmethod
    def fixed_to_angle(word: int) -> float:
        return (word & 0xFFFFFFFF) / (1 << 32) * 2 * math.pi

    def ns_to_cycles(self, ns: float) -> int:
        return int(round(ns * self.clock_mhz / 1000.0))


def _parse_fields(raw, where: str) -> list[FieldSpec]:
    fields = []
    covered = 0
    for item in raw:
        if not (isinstance(item, list) and len(item) == 3):
            raise CompileError(f"{where}: each field must be [hi, lo, source]")
        hi, lo, src = item
        if not (0 <= lo <= hi <= 31):
            raise CompileError(f"{where}: invalid bit range [{hi}:{lo}]")
        f = FieldSpec(hi, lo, src)
        bits = f.mask << lo
        if covered & bits:
            raise CompileError(f"{where}: field [{hi}:{lo}] overlaps another field")
        covered |= bits
        if not isinstance(src, str) and not 0 <= src <= f.mask:
            raise CompileError(f"{where}: constant {src} does not fit field [{hi}:{lo}]")
        fields.append(f)
    if covered != 0xFFFFFFFF:
        raise CompileError(f"{where}: fields must cover all 32 bits (missing mask {~covered & 0xFFFFFFFF:#010x})")
    return fields


def load_target(name_or_path: str) -> Target:
    p = Path(name_or_path)
    if not p.suffix:
        p = BUILTIN_DIR / f"{name_or_path}.toml"
    if not p.exists():
        raise CompileError(f"unknown target '{name_or_path}' (available: {', '.join(list_targets())})")
    with open(p, "rb") as fh:
        try:
            data = tomllib.load(fh)
        except tomllib.TOMLDecodeError as e:
            raise CompileError(f"{p}: invalid TOML: {e}") from None
    t = data.get("target", {})
    codegen = t.get("codegen", "scalar")
    if codegen not in ("scalar", "vector"):
        raise CompileError(f"{p}: codegen must be 'scalar' or 'vector'")
    gates: dict[str, GateSpec] = {}
    for gname, g in data.get("gates", {}).items():
        cls = g.get("class")
        if cls not in GATE_CLASSES:
            raise CompileError(f"{p}: gate '{gname}' has invalid class {cls!r}")
        gates[gname] = GateSpec(gname, cls, int(g["id"]), bool(g.get("placeholder", False)))
    instrs: dict[str, InstrSpec] = {}
    for key, spec in data.get("instructions", {}).items():
        instrs[key] = InstrSpec(key, spec.get("mnemonic", key), _parse_fields(spec["fields"], f"{p}:[instructions.{key}]"))
    needed = SCALAR_KINDS if codegen == "scalar" else VECTOR_KINDS
    missing = needed - set(instrs)
    if missing:
        raise CompileError(f"{p}: {codegen} targets must define instructions: {', '.join(sorted(missing))}")
    return Target(
        name=t.get("name", p.stem),
        description=t.get("description", ""),
        codegen=codegen,
        march=t.get("march", "rv32im"),
        clock_mhz=float(t.get("clock_mhz", 100)),
        data_base=int(t.get("data_base", 0x1000)),
        max_qubits=int(t.get("max_qubits", 256)),
        gates=gates,
        instrs=instrs,
        options=data.get("options", {}),
        source=str(p),
        references=list(t.get("references", [])),
    )


def list_targets() -> list[str]:
    return sorted(f.stem for f in BUILTIN_DIR.glob("*.toml"))
