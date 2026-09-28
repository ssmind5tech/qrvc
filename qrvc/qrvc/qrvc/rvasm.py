"""A tiny RISC-V assembler for exactly the instructions qrvc emits.

It produces two equivalent views of a program:
  * GNU-as compatible assembly text (custom instructions as `.4byte` words + mnemonic comments),
  * resolved machine code (listing / hex / raw binary) laid out at text base 0 and the
    target's data base, exactly as `ld -Ttext=0 -Tdata=<base>` would place it.
The test-suite cross-checks both views against the real GNU toolchain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .errors import CompileError

ABI = ["zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2", "a3",
       "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11",
       "t3", "t4", "t5", "t6"]


def reg(r: str | int) -> int:
    if isinstance(r, int):
        return r
    r = r.strip()
    if r.startswith("x") and r[1:].isdigit():
        return int(r[1:])
    if r == "fp":
        return 8
    if r in ABI:
        return ABI.index(r)
    raise CompileError(f"internal: bad register {r!r}")


def vreg(r: str | int) -> int:
    if isinstance(r, int):
        return r
    if r.startswith("v") and r[1:].isdigit():
        return int(r[1:])
    raise CompileError(f"internal: bad vector register {r!r}")


def _signed(v: int, bits: int) -> bool:
    return -(1 << (bits - 1)) <= v < (1 << (bits - 1))


def to_s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def split_hi_lo(v: int) -> tuple[int, int]:
    v = to_s32(v)
    hi = ((v + 0x800) >> 12) & 0xFFFFF
    lo = v - to_s32(hi << 12)
    lo = to_s32(lo) if not _signed(lo, 12) else lo
    return hi, lo


# --------------------------------------------------------------------------- encoders

def enc_r(op, f3, f7, rd, rs1, rs2):
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op


def enc_i(op, f3, rd, rs1, imm):
    if not _signed(imm, 12):
        raise CompileError(f"internal: immediate {imm} out of 12-bit range")
    return ((imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op


def enc_s(op, f3, rs1, rs2, imm):
    if not _signed(imm, 12):
        raise CompileError(f"internal: store offset {imm} out of range")
    imm &= 0xFFF
    return ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | ((imm & 0x1F) << 7) | op


def enc_b(op, f3, rs1, rs2, off):
    if not _signed(off, 13) or off & 1:
        raise CompileError(f"branch offset {off} out of range (+-4 KiB)")
    o = off & 0x1FFF
    return (((o >> 12) & 1) << 31) | (((o >> 5) & 0x3F) << 25) | (rs2 << 20) | (rs1 << 15) | \
        (f3 << 12) | (((o >> 1) & 0xF) << 8) | (((o >> 11) & 1) << 7) | op


def enc_u(op, rd, imm20):
    return ((imm20 & 0xFFFFF) << 12) | (rd << 7) | op


def enc_j(op, rd, off):
    if not _signed(off, 21) or off & 1:
        raise CompileError(f"jump offset {off} out of range (+-1 MiB)")
    o = off & 0x1FFFFF
    return (((o >> 20) & 1) << 31) | (((o >> 1) & 0x3FF) << 21) | (((o >> 11) & 1) << 20) | \
        (((o >> 12) & 0xFF) << 12) | (rd << 7) | op


SEW = {8: 0, 16: 1, 32: 2, 64: 3}
LMUL = {"m1": 0, "m2": 1, "m4": 2, "m8": 3, "mf8": 5, "mf4": 6, "mf2": 7}
VLOAD_WIDTH = {8: 0b000, 16: 0b101, 32: 0b110, 64: 0b111}


def enc_vsetvli(rd, rs1, sew: int, lmul: str, ta=True, ma=True):
    vtype = LMUL[lmul] | (SEW[sew] << 3) | (int(ta) << 6) | (int(ma) << 7)
    return (vtype << 20) | (rs1 << 15) | (0b111 << 12) | (rd << 7) | 0x57


def enc_vle(vd, rs1, eew: int):
    # nf=0 mew=0 mop=00 vm=1 lumop=00000
    return (1 << 25) | (rs1 << 15) | (VLOAD_WIDTH[eew] << 12) | (vd << 7) | 0x07


# --------------------------------------------------------------------------- program model

@dataclass
class Label:
    name: str


@dataclass
class Ins:
    op: str               # mnemonic (standard or pseudo)
    args: tuple           # operands as strings / ints
    comment: str = ""


@dataclass
class Raw:
    """A custom instruction: pre-encoded word + its human-readable mnemonic."""
    word: int
    text: str
    comment: str = ""


@dataclass
class DataBlock:
    label: str
    kind: str  # 'byte' | 'word' | 'zero'
    values: list[int]
    align: int = 1
    comment: str = ""


@dataclass
class Program:
    text: list = field(default_factory=list)
    data: list[DataBlock] = field(default_factory=list)
    entry: str = "_start"

    def label(self, name: str) -> None:
        self.text.append(Label(name))

    def ins(self, op: str, *args, comment: str = "") -> None:
        self.text.append(Ins(op, tuple(args), comment))

    def raw(self, word: int, text: str, comment: str = "") -> None:
        self.text.append(Raw(word, text, comment))

    def add_data(self, label: str, kind: str, values: list[int], align: int = 1, comment: str = "") -> str:
        self.data.append(DataBlock(label, kind, values, align, comment))
        return label


# --------------------------------------------------------------------------- assembly

def _size(item) -> int:
    if isinstance(item, Label):
        return 0
    if isinstance(item, Raw):
        return 4
    op, args = item.op, item.args
    if op == "li":
        v = to_s32(int(args[1]))
        if _signed(v, 12):
            return 4
        hi, lo = split_hi_lo(v)
        return 4 if lo == 0 else 8
    if op == "la":
        return 8
    return 4


def _data_size(d: DataBlock) -> int:
    if d.kind == "byte":
        return len(d.values)
    if d.kind == "word":
        return 4 * len(d.values)
    if d.kind == "zero":
        return d.values[0]
    raise CompileError(f"internal: bad data kind {d.kind}")


@dataclass
class Assembled:
    words: list[tuple[int, int, str, str]]  # (address, word, asm text, comment)
    text_size: int
    data_base: int
    data: bytes
    symbols: dict[str, int]


def assemble(prog: Program, data_base: int) -> Assembled:
    # pass 1: addresses
    symbols: dict[str, int] = {}
    pc = 0
    for it in prog.text:
        if isinstance(it, Label):
            if it.name in symbols:
                raise CompileError(f"internal: duplicate label {it.name}")
            symbols[it.name] = pc
        pc += _size(it)
    text_size = pc
    if text_size > data_base:
        # the target's data_base is a minimum: move data to the next 4 KiB boundary after the code
        data_base = (text_size + 0xFFF) & ~0xFFF
    addr = data_base
    data = bytearray()
    for d in prog.data:
        while addr % d.align:
            data.append(0)
            addr += 1
        symbols[d.label] = addr
        sz = _data_size(d)
        if d.kind == "byte":
            data += bytes(v & 0xFF for v in d.values)
        elif d.kind == "word":
            for v in d.values:
                data += (v & 0xFFFFFFFF).to_bytes(4, "little")
        else:
            data += bytes(sz)
        addr += sz

    # pass 2: encode
    out: list[tuple[int, int, str, str]] = []
    pc = 0

    def emit(word, text, comment=""):
        nonlocal pc
        out.append((pc, word & 0xFFFFFFFF, text, comment))
        pc += 4

    def sym(name):
        if name not in symbols:
            raise CompileError(f"internal: undefined label {name}")
        return symbols[name]

    for it in prog.text:
        if isinstance(it, Label):
            continue
        if isinstance(it, Raw):
            emit(it.word, it.text, it.comment)
            continue
        op, a, c = it.op, it.args, it.comment
        if op == "li":
            rd, v = reg(a[0]), to_s32(int(a[1]))
            if _signed(v, 12):
                emit(enc_i(0x13, 0, rd, 0, v), f"addi {a[0]}, zero, {v}", c)
            else:
                hi, lo = split_hi_lo(v)
                emit(enc_u(0x37, rd, hi), f"lui {a[0]}, {hi:#x}", c)
                if lo:
                    emit(enc_i(0x13, 0, rd, rd, lo), f"addi {a[0]}, {a[0]}, {lo}")
        elif op == "la":
            rd, target = reg(a[0]), sym(a[1])
            off = target - pc
            hi, lo = split_hi_lo(off)
            emit(enc_u(0x17, rd, hi), f"auipc {a[0]}, {hi:#x}", c or f"la {a[0]}, {a[1]}")
            emit(enc_i(0x13, 0, rd, rd, lo), f"addi {a[0]}, {a[0]}, {lo}")
        elif op == "addi":
            emit(enc_i(0x13, 0, reg(a[0]), reg(a[1]), int(a[2])), f"addi {a[0]}, {a[1]}, {a[2]}", c)
        elif op == "addi_sym":
            off = sym(a[2]) - sym(a[3])
            emit(enc_i(0x13, 0, reg(a[0]), reg(a[1]), off), f"addi {a[0]}, {a[1]}, {off}", c or f"-> {a[2]}")
        elif op == "slli":
            emit(enc_i(0x13, 1, reg(a[0]), reg(a[1]), int(a[2]) & 0x1F), f"slli {a[0]}, {a[1]}, {a[2]}", c)
        elif op == "or":
            emit(enc_r(0x33, 6, 0, reg(a[0]), reg(a[1]), reg(a[2])), f"or {a[0]}, {a[1]}, {a[2]}", c)
        elif op == "lbu":
            emit(enc_i(0x03, 4, reg(a[0]), reg(a[2]), int(a[1])), f"lbu {a[0]}, {a[1]}({a[2]})", c)
        elif op == "sb":
            emit(enc_s(0x23, 0, reg(a[2]), reg(a[0]), int(a[1])), f"sb {a[0]}, {a[1]}({a[2]})", c)
        elif op in ("beq", "bne"):
            off = sym(a[2]) - pc
            emit(enc_b(0x63, 0 if op == "beq" else 1, reg(a[0]), reg(a[1]), off), f"{op} {a[0]}, {a[1]}, {a[2]}", c)
        elif op == "j":
            emit(enc_j(0x6F, 0, sym(a[0]) - pc), f"j {a[0]}", c)
        elif op == "vsetvli":
            rd, rs1, sew, lmul = a
            emit(enc_vsetvli(reg(rd), reg(rs1), sew, lmul), f"vsetvli {rd}, {rs1}, e{sew}, {lmul}, ta, ma", c)
        elif op in ("vle8.v", "vle32.v"):
            eew = 8 if op == "vle8.v" else 32
            emit(enc_vle(vreg(a[0]), reg(a[1]), eew), f"{op} {a[0]}, ({a[1]})", c)
        else:
            raise CompileError(f"internal: assembler does not support '{op}'")
    return Assembled(out, text_size, data_base, bytes(data), symbols)


# --------------------------------------------------------------------------- output formats

def gas_text(prog: Program, header: list[str], march: str, symbols: dict[str, int]) -> str:
    lines = [f"# {h}" if h else "#" for h in header]
    lines.append(f"# assemble with: riscv64-unknown-elf-as -march={march} -mabi=ilp32")
    lines.append("    .option norelax")
    lines.append("    .section .text")
    lines.append(f"    .globl {prog.entry}")
    for it in prog.text:
        if isinstance(it, Label):
            lines.append(f"{it.name}:")
        elif isinstance(it, Raw):
            cm = f"  # {it.text}" + (f"  ({it.comment})" if it.comment else "")
            lines.append(f"    .4byte 0x{it.word:08x}{cm}")
        else:
            op, a = it.op, it.args
            if op in ("lbu", "sb"):
                s = f"{op} {a[0]}, {a[1]}({a[2]})"
            elif op == "vsetvli":
                s = f"vsetvli {a[0]}, {a[1]}, e{a[2]}, {a[3]}, ta, ma"
            elif op in ("vle8.v", "vle32.v"):
                s = f"{op} {a[0]}, ({a[1]})"
            elif op == "li":
                s = f"li {a[0]}, {to_s32(int(a[1]))}"
            elif op == "addi_sym":
                # GNU as rejects symbol arithmetic in addi; emit the resolved offset
                s = f"addi {a[0]}, {a[1]}, {symbols[a[2]] - symbols[a[3]]}"
                it = Ins(op, a, it.comment or f"-> {a[2]}")
            else:
                s = f"{op} " + ", ".join(str(x) for x in a)
            lines.append(f"    {s:<34}" + (f"# {it.comment}" if it.comment else "").rstrip())
    if prog.data:
        lines.append("")
        lines.append("    .section .data")
        for d in prog.data:
            if d.align > 1:
                lines.append(f"    .balign {d.align}")
            lines.append(f"{d.label}:" + (f"  # {d.comment}" if d.comment else ""))
            if d.kind == "zero":
                lines.append(f"    .zero {d.values[0]}")
            elif d.values:
                directive = ".byte" if d.kind == "byte" else ".4byte"
                fmt = (lambda v: str(v)) if d.kind == "byte" else (lambda v: f"0x{v & 0xFFFFFFFF:08x}")
                for k in range(0, len(d.values), 16):
                    lines.append(f"    {directive} " + ", ".join(fmt(v) for v in d.values[k:k + 16]))
    return "\n".join(l.rstrip() for l in lines) + "\n"


def listing(asm: Assembled) -> str:
    lines = []
    for addr, word, text, comment in asm.words:
        cm = f"  # {comment}" if comment else ""
        lines.append(f"{addr:#06x}  {word:08x}  {text}{cm}")
    if asm.data:
        lines.append("")
        lines.append(f"# .data @ {asm.data_base:#06x} ({len(asm.data)} bytes)")
        for k in range(0, len(asm.data), 16):
            chunk = asm.data[k:k + 16]
            lines.append(f"{asm.data_base + k:#06x}  " + " ".join(f"{b:02x}" for b in chunk))
    return "\n".join(lines) + "\n"


def hex_words(asm: Assembled) -> str:
    return "\n".join(f"{w:08x}" for _, w, _, _ in asm.words) + "\n"


def text_bytes(asm: Assembled) -> bytes:
    return b"".join(w.to_bytes(4, "little") for _, w, _, _ in asm.words)
