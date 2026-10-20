"""Hand-written lexer and recursive-descent parser for a practical OpenQASM 2/3 subset.

Supported:
  OPENQASM 2.0 / 3.0 headers, include (stdgates.inc / qelib1.inc are built in)
  qubit[n] q; qubit q; qreg q[n];   bit[n] c; bit c; creg c[n];
  const int/uint/float/angle declarations (compile-time constants)
  gate definitions (inlined), gate calls with parameters, register broadcast
  measure (both syntaxes), reset, barrier, delay[duration]
  if (...) stmt/block [else ...]  on bits / bit registers
  for [type] i in [a:b] / [a:step:b] / {x, y, z} { ... }   (unrolled at compile time)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import CompileError, SourcePos


# --------------------------------------------------------------------------- lexer

KEYWORDS = {
    "OPENQASM", "include", "qubit", "qreg", "bit", "creg", "gate", "measure", "reset",
    "barrier", "delay", "if", "else", "for", "in", "const", "int", "uint", "float",
    "angle", "bool", "true", "false", "U", "CX", "opaque", "while", "def", "ctrl",
    "inv", "pow", "negctrl", "return", "break", "continue", "input", "output",
}

DURATION_UNITS = {"ns": 1.0, "us": 1e3, "µs": 1e3, "ms": 1e6, "s": 1e9, "dt": None}

SYMBOLS = [
    "->", "==", "!=", "<=", ">=", "&&", "||", "**", "++",
    ";", ",", "(", ")", "[", "]", "{", "}", "=", "+", "-", "*", "/", "^",
    ":", "<", ">", "!", "~", "@", "%",
]


@dataclass
class Token:
    kind: str  # 'id', 'kw', 'int', 'float', 'str', 'dur', 'sym', 'eof'
    value: Any
    pos: SourcePos

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Token({self.kind}, {self.value!r}, {self.pos.line}:{self.pos.col})"


def tokenize(src: str, filename: str = "<input>") -> list[Token]:
    toks: list[Token] = []
    i, line, col = 0, 1, 1
    n = len(src)

    def adv(k: int) -> None:
        nonlocal i, line, col
        for _ in range(k):
            if src[i] == "\n":
                line += 1
                col = 1
            else:
                col += 1
            i += 1

    while i < n:
        c = src[i]
        if c in " \t\r\n":
            adv(1)
            continue
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                adv(1)
            continue
        if src.startswith("/*", i):
            start = SourcePos(filename, line, col)
            j = src.find("*/", i + 2)
            if j < 0:
                raise CompileError("unterminated block comment", start)
            adv(j + 2 - i)
            continue
        pos = SourcePos(filename, line, col)
        if c == '"':
            j = src.find('"', i + 1)
            if j < 0:
                raise CompileError("unterminated string", pos)
            toks.append(Token("str", src[i + 1:j], pos))
            adv(j + 1 - i)
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            while j < n and (src[j].isdigit() or src[j] == "_"):
                j += 1
            is_float = False
            if j < n and src[j] == "." and not src.startswith("..", j):
                is_float = True
                j += 1
                while j < n and src[j].isdigit():
                    j += 1
            if j < n and src[j] in "eE" and j + 1 < n and (src[j + 1].isdigit() or src[j + 1] in "+-"):
                is_float = True
                j += 1
                if src[j] in "+-":
                    j += 1
                while j < n and src[j].isdigit():
                    j += 1
            text = src[i:j].replace("_", "")
            value: Any = float(text) if is_float else int(text)
            # duration literal?
            unit = None
            for u in ("ns", "us", "µs", "ms", "dt", "s"):
                if src.startswith(u, j) and not (j + len(u) < n and (src[j + len(u)].isalnum() or src[j + len(u)] == "_")):
                    unit = u
                    break
            if unit is not None:
                toks.append(Token("dur", (float(value), unit), pos))
                adv(j + len(unit) - i)
            else:
                toks.append(Token("float" if is_float else "int", value, pos))
                adv(j - i)
            continue
        if c.isalpha() or c == "_" or c in "πτℇ$":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            toks.append(Token("kw" if word in KEYWORDS else "id", word, pos))
            adv(j - i)
            continue
        for s in SYMBOLS:
            if src.startswith(s, i):
                toks.append(Token("sym", s, pos))
                adv(len(s))
                break
        else:
            raise CompileError(f"unexpected character {c!r}", pos)
    toks.append(Token("eof", None, SourcePos(filename, line, col)))
    return toks


# --------------------------------------------------------------------------- AST

@dataclass
class Node:
    pos: SourcePos


# Expressions are small tuples for simplicity:
#   ("num", value) ("id", name) ("neg", e) ("not", e) ("bin", op, a, b)
#   ("call", fname, [args]) ("index", name, expr)
Expr = tuple


@dataclass
class QArg(Node):
    name: str
    index: Expr | None = None          # single index
    range: tuple | None = None         # (start, step, stop) inclusive, exprs or None


@dataclass
class CArg(Node):
    name: str
    index: Expr | None = None


@dataclass
class Include(Node):
    filename: str


@dataclass
class RegDecl(Node):
    kind: str  # 'qubit' or 'bit'
    name: str
    size: Expr | None  # None => single (non-array) declaration


@dataclass
class ConstDecl(Node):
    name: str
    value: Expr


@dataclass
class GateDef(Node):
    name: str
    params: list[str]
    qubits: list[str]
    body: list[Node]


@dataclass
class GateCall(Node):
    name: str
    params: list[Expr]
    qargs: list[QArg]
    modifiers: list[str] = field(default_factory=list)


@dataclass
class Measure(Node):
    qarg: QArg
    carg: CArg | None


@dataclass
class Reset(Node):
    qarg: QArg


@dataclass
class Barrier(Node):
    qargs: list[QArg]


@dataclass
class Delay(Node):
    duration: tuple  # (value_expr, unit)
    qargs: list[QArg]


@dataclass
class If(Node):
    cond: Expr
    body: list[Node]
    orelse: list[Node]


@dataclass
class For(Node):
    var: str
    iterable: tuple  # ("range", start, step, stop) or ("set", [exprs])
    body: list[Node]


@dataclass
class Program:
    version: str | None
    statements: list[Node]


# --------------------------------------------------------------------------- parser

class Parser:
    def __init__(self, tokens: list[Token]):
        self.toks = tokens
        self.i = 0

    # -- helpers
    @property
    def cur(self) -> Token:
        return self.toks[self.i]

    def peek(self, k: int = 1) -> Token:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def at(self, kind: str, value: Any = None) -> bool:
        t = self.cur
        return t.kind == kind and (value is None or t.value == value)

    def at_sym(self, s: str) -> bool:
        return self.at("sym", s)

    def at_kw(self, k: str) -> bool:
        return self.at("kw", k)

    def eat(self, kind: str, value: Any = None) -> Token:
        t = self.cur
        if not self.at(kind, value):
            want = repr(value) if value is not None else kind
            got = repr(t.value) if t.kind != "eof" else "end of file"
            raise CompileError(f"expected {want}, found {got}", t.pos)
        self.i += 1
        return t

    def sym(self, s: str) -> Token:
        return self.eat("sym", s)

    def ident(self) -> Token:
        t = self.cur
        if t.kind == "id" or (t.kind == "kw" and t.value in ("U", "CX")):
            self.i += 1
            return t
        got = repr(t.value) if t.kind != "eof" else "end of file"
        raise CompileError(f"expected identifier, found {got}", t.pos)

    # -- program
    def parse_program(self) -> Program:
        version = None
        if self.at_kw("OPENQASM"):
            self.i += 1
            t = self.cur
            if t.kind in ("int", "float"):
                version = str(t.value)
                self.i += 1
            else:
                raise CompileError("expected version number after OPENQASM", t.pos)
            self.sym(";")
        stmts: list[Node] = []
        while not self.at("eof"):
            stmts.append(self.statement())
        return Program(version, stmts)

    def block_or_statement(self) -> list[Node]:
        if self.at_sym("{"):
            self.sym("{")
            body: list[Node] = []
            while not self.at_sym("}"):
                if self.at("eof"):
                    raise CompileError("missing '}'", self.cur.pos)
                body.append(self.statement())
            self.sym("}")
            return body
        return [self.statement()]

    def statement(self) -> Node:
        t = self.cur
        pos = t.pos
        if t.kind == "kw":
            k = t.value
            if k == "include":
                self.i += 1
                name = self.eat("str").value
                self.sym(";")
                return Include(pos, name)
            if k in ("qubit", "bit"):
                return self.new_style_decl(k)
            if k in ("qreg", "creg"):
                self.i += 1
                name = self.ident().value
                self.sym("[")
                size = self.expr()
                self.sym("]")
                self.sym(";")
                return RegDecl(pos, "qubit" if k == "qreg" else "bit", name, size)
            if k == "const":
                self.i += 1
                self.scalar_type()
                name = self.ident().value
                self.sym("=")
                val = self.expr()
                self.sym(";")
                return ConstDecl(pos, name, val)
            if k in ("int", "uint", "float", "angle", "bool"):
                # treat typed initialised declarations as compile-time constants
                self.scalar_type()
                name = self.ident().value
                if not self.at_sym("="):
                    raise CompileError(
                        "classical variables must be initialised (only compile-time constants are supported)", pos)
                self.sym("=")
                val = self.expr()
                self.sym(";")
                return ConstDecl(pos, name, val)
            if k == "gate":
                return self.gate_def()
            if k == "opaque":
                raise CompileError("opaque gates are not supported", pos)
            if k == "measure":
                self.i += 1
                q = self.qarg()
                carg = None
                if self.at_sym("->"):
                    self.i += 1
                    carg = self.carg()
                self.sym(";")
                return Measure(pos, q, carg)
            if k == "reset":
                self.i += 1
                q = self.qarg()
                self.sym(";")
                return Reset(pos, q)
            if k == "barrier":
                self.i += 1
                qs = [] if self.at_sym(";") else self.qarg_list()
                self.sym(";")
                return Barrier(pos, qs)
            if k == "delay":
                self.i += 1
                self.sym("[")
                dur = self.duration()
                self.sym("]")
                qs = [] if self.at_sym(";") else self.qarg_list()
                self.sym(";")
                return Delay(pos, dur, qs)
            if k == "if":
                self.i += 1
                self.sym("(")
                cond = self.expr()
                self.sym(")")
                body = self.block_or_statement()
                orelse: list[Node] = []
                if self.at_kw("else"):
                    self.i += 1
                    orelse = self.block_or_statement()
                return If(pos, cond, body, orelse)
            if k == "for":
                return self.for_loop()
            if k in ("ctrl", "negctrl", "inv", "pow"):
                raise CompileError(f"gate modifier '{k} @' is not supported yet", pos)
            if k in ("while", "def", "input", "output", "return", "break", "continue"):
                raise CompileError(f"'{k}' is not supported by this compiler (unsupported OpenQASM 3 feature)", pos)
            if k in ("U", "CX"):
                return self.gate_call()
        if t.kind == "id":
            # assignment 'c[0] = measure q[0];' or gate call
            if self.peek().kind == "sym" and self.peek().value in ("=", "["):
                save = self.i
                try:
                    carg = self.carg()
                    if self.at_sym("="):
                        self.i += 1
                        if self.at_kw("measure"):
                            self.i += 1
                            q = self.qarg()
                            self.sym(";")
                            return Measure(pos, q, carg)
                        raise CompileError("only 'bit = measure qubit;' assignments are supported", pos)
                except CompileError:
                    self.i = save
                    raise
                self.i = save
            return self.gate_call()
        got = repr(t.value) if t.kind != "eof" else "end of file"
        raise CompileError(f"unexpected {got}", pos)

    def scalar_type(self) -> None:
        t = self.cur
        if t.kind == "kw" and t.value in ("int", "uint", "float", "angle", "bool"):
            self.i += 1
            if self.at_sym("["):
                self.sym("[")
                self.expr()
                self.sym("]")
            return
        raise CompileError("expected a type (int, uint, float, angle, bool)", t.pos)

    def new_style_decl(self, kind: str) -> Node:
        pos = self.cur.pos
        self.i += 1
        size = None
        if self.at_sym("["):
            self.sym("[")
            size = self.expr()
            self.sym("]")
        name = self.ident().value
        if self.at_sym("="):
            raise CompileError("initialised bit/qubit declarations are not supported", self.cur.pos)
        self.sym(";")
        return RegDecl(pos, kind, name, size)

    def gate_def(self) -> Node:
        pos = self.cur.pos
        self.eat("kw", "gate")
        name = self.ident().value
        params: list[str] = []
        if self.at_sym("("):
            self.sym("(")
            if not self.at_sym(")"):
                params.append(self.ident().value)
                while self.at_sym(","):
                    self.i += 1
                    params.append(self.ident().value)
            self.sym(")")
        qubits = [self.ident().value]
        while self.at_sym(","):
            self.i += 1
            qubits.append(self.ident().value)
        self.sym("{")
        body: list[Node] = []
        while not self.at_sym("}"):
            if self.at("eof"):
                raise CompileError("missing '}' in gate definition", self.cur.pos)
            body.append(self.statement())
        self.sym("}")
        return GateDef(pos, name, params, qubits, body)

    def gate_call(self) -> Node:
        pos = self.cur.pos
        name = self.ident().value
        params: list[Expr] = []
        if self.at_sym("("):
            self.sym("(")
            if not self.at_sym(")"):
                params.append(self.expr())
                while self.at_sym(","):
                    self.i += 1
                    params.append(self.expr())
            self.sym(")")
        if self.at_sym("["):
            raise CompileError("gate durations (gate[duration]) are not supported", self.cur.pos)
        qargs = self.qarg_list()
        self.sym(";")
        return GateCall(pos, name, params, qargs)

    def for_loop(self) -> Node:
        pos = self.cur.pos
        self.eat("kw", "for")
        if self.cur.kind == "kw" and self.cur.value in ("int", "uint", "float", "angle"):
            self.scalar_type()
        var = self.ident().value
        self.eat("kw", "in")
        if self.at_sym("["):
            self.sym("[")
            a = self.expr()
            self.sym(":")
            b = self.expr()
            if self.at_sym(":"):
                self.i += 1
                c = self.expr()
                iterable = ("range", a, b, c)  # start:step:stop
            else:
                iterable = ("range", a, ("num", 1), b)
            self.sym("]")
        elif self.at_sym("{"):
            self.sym("{")
            items = [self.expr()]
            while self.at_sym(","):
                self.i += 1
                items.append(self.expr())
            self.sym("}")
            iterable = ("set", items)
        else:
            raise CompileError("expected a range [a:b] or set {..} after 'in'", self.cur.pos)
        body = self.block_or_statement()
        return For(pos, var, iterable, body)

    def duration(self) -> tuple:
        t = self.cur
        if t.kind == "dur":
            self.i += 1
            return (("num", t.value[0]), t.value[1])
        # expression * unit literal is not supported; allow bare identifier constants in ns
        e = self.expr()
        return (e, "ns")

    def qarg_list(self) -> list[QArg]:
        qs = [self.qarg()]
        while self.at_sym(","):
            self.i += 1
            qs.append(self.qarg())
        return qs

    def qarg(self) -> QArg:
        t = self.ident()
        if self.at_sym("["):
            self.sym("[")
            a = self.expr()
            if self.at_sym(":"):
                self.i += 1
                b = self.expr()
                if self.at_sym(":"):
                    self.i += 1
                    c = self.expr()
                    rng = (a, b, c)
                else:
                    rng = (a, ("num", 1), b)
                self.sym("]")
                return QArg(t.pos, t.value, None, rng)
            self.sym("]")
            return QArg(t.pos, t.value, a)
        return QArg(t.pos, t.value)

    def carg(self) -> CArg:
        t = self.ident()
        if self.at_sym("["):
            self.sym("[")
            a = self.expr()
            self.sym("]")
            return CArg(t.pos, t.value, a)
        return CArg(t.pos, t.value)

    # -- expressions (precedence climbing)
    BINARY_PREC = {
        "||": 1, "&&": 2, "==": 3, "!=": 3, "<": 4, ">": 4, "<=": 4, ">=": 4,
        "+": 5, "-": 5, "*": 6, "/": 6, "%": 6, "**": 8, "^": 8,
    }

    def expr(self, min_prec: int = 1) -> Expr:
        lhs = self.unary()
        while self.cur.kind == "sym" and self.cur.value in self.BINARY_PREC:
            op = self.cur.value
            prec = self.BINARY_PREC[op]
            if prec < min_prec:
                break
            self.i += 1
            right_assoc = op in ("**", "^")
            rhs = self.expr(prec if right_assoc else prec + 1)
            lhs = ("bin", op, lhs, rhs)
        return lhs

    def unary(self) -> Expr:
        if self.at_sym("-"):
            self.i += 1
            return ("neg", self.unary())
        if self.at_sym("+"):
            self.i += 1
            return self.unary()
        if self.at_sym("!") or self.at_sym("~"):
            self.i += 1
            return ("not", self.unary())
        return self.primary()

    def primary(self) -> Expr:
        t = self.cur
        if t.kind in ("int", "float"):
            self.i += 1
            return ("num", t.value)
        if t.kind == "kw" and t.value in ("true", "false"):
            self.i += 1
            return ("num", 1 if t.value == "true" else 0)
        if t.kind == "sym" and t.value == "(":
            self.i += 1
            e = self.expr()
            self.sym(")")
            return e
        if t.kind == "id":
            self.i += 1
            if self.at_sym("("):
                self.sym("(")
                args = []
                if not self.at_sym(")"):
                    args.append(self.expr())
                    while self.at_sym(","):
                        self.i += 1
                        args.append(self.expr())
                self.sym(")")
                return ("call", t.value, args, t.pos)
            if self.at_sym("["):
                self.sym("[")
                idx = self.expr()
                self.sym("]")
                return ("index", t.value, idx, t.pos)
            return ("id", t.value, t.pos)
        if t.kind == "kw" and t.value == "measure":
            raise CompileError("'measure' cannot be used inside an expression", t.pos)
        got = repr(t.value) if t.kind != "eof" else "end of file"
        raise CompileError(f"expected an expression, found {got}", t.pos)


def parse(src: str, filename: str = "<input>") -> Program:
    return Parser(tokenize(src, filename)).parse_program()
