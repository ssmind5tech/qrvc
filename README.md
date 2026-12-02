# qrvc: OpenQASM → RISC-V quantum-extension compiler

`qrvc` is a lightweight compiler that translates **OpenQASM 2/3** directly into **RISC-V assembly
with custom quantum instructions**. The quantum extension is described in a small TOML file, so
you can retarget the compiler without touching its code.

It includes a built-in emulator that executes the compiled machine code and proves it equivalent
to the source circuit. A VS Code extension wraps it all.

New here? Start with the [introduction](https://github.com/ssmind5tech/qrvc/blob/main/docs/INTRODUCTION.md): a short, non-technical overview of what qrvc does, who it is for, and how it has been validated.

```
OpenQASM ──parse──► AST ──lower──► IR ──decompose──► native IR ──optimise──► codegen ──► RISC-V
                     (loops unrolled,   (target's gate set)   (peephole)   scalar | vector
                      gates inlined)                                        │
                                            reference simulator ◄── verify ─┴─► emulator (runs the machine words)
```

## Install

```bash
pip install qrvc            # Python 3.10+, depends only on numpy
qrvc targets
```

To work on qrvc itself, or to use the examples, labs and tools in this repository:

```bash
git clone https://github.com/ssmind5tech/qrvc
cd qrvc
pip install -e ".[test]"
```

## Quick start

```bash
qrvc compile examples/bell8.qasm -t hisepq2 -o bell8.s   # GNU-as source
qrvc compile examples/bell8.qasm -t hisepq2 --emit lst   # address / word / disassembly
qrvc compile examples/qft4.qasm  --emit hex --stats       # one 32-bit word per line
qrvc verify  examples/teleport.qasm                       # emulate + check equivalence
qrvc run     examples/teleport.qasm --shots 1000          # outcome histogram
```

Output of `qrvc compile examples/bell8.qasm -t hisepq2 --emit lst`, where 8 Bell pairs take 4 quantum instructions:

```
0x0000  00001497  auipc s1, 0x1  # s1 -> table base
0x0004  00048493  addi s1, s1, 0
0x0008  00800313  addi t1, zero, 8
0x000c  0c737057  vsetvli zero, t1, e8, mf2, ta, ma  # VL = 8
0x0010  02048407  vle8.v v8, (s1)  # q[0, 2, 4, 6, 8, 10, 12, 14]
0x0014  c8040657  qv.h v8, x0, 12  # 8x h on q[0, 2, 4, 6, 8, 10, 12, 14]
0x0018  00848513  addi a0, s1, 8  # -> __qrvc_idx1
0x001c  02050807  vle8.v v16, (a0)  # tgt q[1, 3, 5, 7, 9, 11, 13, 15]
0x0020  cc881657  qv.cx v16, v8, 12  # 8x cx: 0->1, 2->3, ...
0x0024  d0040657  qv.meas v8, x0, 12  # measure q[0, 2, ...]; halt until readout
0x0028  f0040657  qv.resume v8, x0, 12  # resume marker
0x002c  0000006f  j __qrvc_halt
```

The GAS output emits custom instructions as `.4byte` words with the mnemonic in a comment, so it
assembles with an **unmodified** GNU or LLVM toolchain:

```bash
riscv64-unknown-elf-as -march=rv32imv -mabi=ilp32 bell8.s -o bell8.o
```

## Supported OpenQASM

- **Declarations:** OpenQASM 2.0 and 3.0 headers; `include "stdgates.inc"` / `"qelib1.inc"`; `qubit`/`qreg`/`bit`/`creg`; `const` and initialised `int/float/angle` compile-time constants.
- **Gates:** all 36 standard gates, including `U`/`CX`, `u1..u3`, `cu`, `crx..crz`, `cp`, `rxx/ryy/rzz`, `ccx`, `cswap`. User `gate` definitions are inlined, and register broadcast (`h q;`) is supported.
- **Operations:** `measure` (both syntaxes, including whole registers), `reset`, `barrier`, and `delay[100ns]`.
- **Control flow:** `if (c[0])`, `if (c == 5)`, `if (c[1] != 1) {...} else {...}`, and `for i in [a:b]`, `[a:s:b]`, `{..}` (unrolled).
- **Expressions:** arithmetic with `pi`, `tau`, `euler`, and `sin cos tan exp ln sqrt arcsin arccos arctan`.

Unsupported constructs get a positioned error rather than silent miscompilation. These are:

- gate modifiers (`ctrl @`, `inv @`)
- `while` and `def`
- runtime classical variables and arithmetic
- `opaque`

## Built-in targets

| target | strategy | description |
|---|---|---|
| `rvq-ref` | scalar | Reference extension in the **custom-0** opcode: one instruction per gate, 8-bit qubit immediates, angle in a GPR (32-bit fixed point, 2³² = 2π), `q.meas rd` writes the result to a register, and `if` becomes ordinary branches. |
| `hisepq2` | vector | **HiSEP-Q 2.0** RVV extension (Guo et al., arXiv:2607.07372): `QV.SINGLE/PAIR/ROT.G/ROT.V` in OP-V, per the paper's Table II. |

**How the vector strategy works.** It schedules the circuit into ASAP layers, respecting qubit and
classical-bit dependencies and barriers. Within each layer, all same-type gates go into **one**
vector instruction:

- Qubit-index tables are loaded with `vle8.v`, using the smallest LMUL that fits (up to m8, i.e. 128 qubits).
- Same-angle rotations use `QV.ROT.G`.
- Mixed-angle rotations use `QV.ROT.V` with an e32 angle table (LMUL×4 rule, at most 32 qubits).
- A small register allocator reuses tables already resident in `v8`/`v16`.

On Bell-8 this gives 12 instructions versus 14 in the paper's hand-written listing. Sequential
circuits such as the QFT gain little from vectorization, as the paper also observes.

> ⚠️ **HiSEP-Q 2.0 caveats.** The paper specifies GateIDs only for H (0x64), CNOT (0x66),
> MEASURE (0x68) and resume (0x78). All other IDs in `hisepq2.toml` are marked
> `placeholder = true`. qrvc warns in the output header whenever one is used. Take the real
> values from the RTL at github.com/caps-tum/HiSEP-Q-2.0 before running on hardware.
>
> The paper's own Listing 2 encodes `qv.cx` differently from its Table II; qrvc follows
> Table II. The paper documents no path from measurement results back to scalar registers, so
> classical feedback (`if`) and `reset` are rejected on this target with an explanation.

## Adding your own target

Copy a TOML file and change it. Each instruction is a list of `[hi, lo, source]` bit fields,
where `source` is a constant or an operand name. The loader checks that the fields cover all
32 bits without overlapping. The same description drives both the encoder and the emulator's
decoder.

```toml
[target]
name = "mychip"
codegen = "scalar"          # or "vector"
march = "rv32im"
clock_mhz = 250             # used to convert delay[...] into q.wait cycles

[gates]                     # the native gate set; everything else is decomposed into it
h  = { class = "single",   id = 4 }
rz = { class = "rotation", id = 18 }
cz = { class = "pair",     id = 1 }

[instructions.gate1]        # scalar targets need: gate1 gate2 measure reset wait sync
mnemonic = "q.g1"
fields = [[31,24,"q0"], [23,20,0], [19,15,"rs1"], [14,12,0], [11,7,"gate"], [6,0,0x0B]]
# ...
```

```bash
qrvc compile prog.qasm -t ./mychip.toml
```

The decomposer searches the rule library for a path into whatever native set you declare. For
example, with only `{h, rz, cz}`, a `cx` becomes `h·cz·h` and a `ccx` becomes 6 `cz` plus
single-qubit gates. If no path exists, you get an error naming the gate.

## How verification works

`qrvc verify` never trusts the IR. It executes the **encoded machine words** on an RV32 + RVV-subset
emulator whose quantum semantics come from the target's TOML decoder, backed by a statevector
simulator (up to 24 qubits).

**Circuits whose measurements come at the end** get an **exact** equivalence check:

1. The compiled program's final statevector must equal the source circuit's up to global phase (fidelity = 1 to within 10⁻⁹).
2. The measurement-to-classical-bit mapping must be identical. The emulator recovers it by feeding binary-coded probe values as measurement results.

**Circuits with feedback, resets, or gates after measurement** are checked **statistically**: total
variation distance between the outcome distributions of the reference simulator and the emulated
program. The pass threshold comes from Monte Carlo simulation of pure sampling noise (about a
1-in-1000 false-alarm rate), so a buggy program cannot loosen its own threshold by producing
extra outcomes.

The verifier has been tested against deliberately broken targets and tampered measurement
mappings, and it rejects both.

## Testing

```bash
pip install pytest && python -m pytest -q     # 147 tests, about 90 s (1 needs qiskit)
```

The suite covers the following:

- Every decomposition rule is checked numerically against exact unitaries.
- Encodings are checked against the words printed in the HiSEP-Q 2.0 paper.
- 50 random circuits over all 30 supported gate types are compiled for both targets at `-O0` and `-O1`, and each must give exact state equality.
- Random circuits with mid-circuit feedback are checked statistically.
- Error messages must carry source positions.
- When RISC-V binutils are installed, all examples are assembled and linked with **GNU `as` + `ld`** and must match qrvc's machine code byte for byte, in both `.text` and `.data`.

## Independent cross-check against Qiskit

The built-in verifier shares its gate definitions with the compiler, so a wrong matrix could
fool both. `tools/crosscheck.py` removes that shared blind spot by using **Qiskit** as the
reference instead:

```bash
pip install qiskit
git clone --depth 1 https://github.com/pnnl/QASMBench.git
python tools/crosscheck.py QASMBench/small QASMBench/medium --skip-transpiled --csv results.csv
```

The script checks each circuit in one of two ways:

- **Terminal measurements:** Qiskit's statevector must equal the state produced by running qrvc's machine code, and every classical bit must receive the same qubit's measurement. A pass here (`PASS`) is proof of equivalence.
- **Mid-circuit measurement, reset or `if`:** Qiskit simulates the circuit shot by shot with its own measurement and reset semantics, and the outcome distribution is compared with the emulated program's (`PASS~`, statistical).

Current result on QASMBench small + medium (circuits up to 16 qubits and 20,000 operations): **48
circuits, 91 file × target comparisons, 0 mismatches**. Of these, 82 were proven exactly
equivalent and 9 agreed statistically. Five circuits are rejected on `hisepq2` because they
need feedback or reset.

Options: `-t hisepq2` (one target), `--max-qubits 20`, `--max-ops 50000`, `--shots 4000`. The
exit code is 1 if anything mismatches, so the script can run in CI.

A sampling check can only detect errors that change the outcome distribution. The `PASS~`
results were validated by planting wrong `if` conditions: every change that altered what Qiskit
itself observes was flagged.

## Running on an emulated RISC-V core (QEMU)

`tools/qemu_run.py` runs the compiled program on `qemu-system-riscv32`, a RISC-V
implementation independent of qrvc's own emulator. It works by trap-and-emulate:

1. The program runs natively in QEMU, so every classical instruction (loads, stores,
   branches on measurement results) is executed by QEMU.
2. Each custom quantum instruction raises an illegal-instruction exception.
3. The firmware in `tools/qemu/` forwards the trapped instruction over the UART to the host
   script, which applies it to a statevector simulator and returns measurement results.

```bash
sudo apt install qemu-system-misc gcc-riscv64-unknown-elf     # Ubuntu / WSL
python tools/qemu_run.py examples/                             # or QASMBench/small ...
python tools/qemu_run.py examples/teleport.qasm -v             # show the UART traffic
```

Circuits with terminal measurements get the exact checks (statevector fidelity and
measurement mapping) with QEMU in the loop. All circuits are also sampled (`--shots`).

Result on QASMBench small: **39 circuits, 0 mismatches**. The 4 unsupported files are broken
benchmark files that Qiskit cannot parse either. Only scalar targets are supported: HiSEP-Q
opcodes overlap real RVV instructions, so they would not trap.

## Running on a real board (C-DAC ARIES)

The same checks run on a C-DAC ARIES board (v2, v3 or ECO: THEJAS32 SoC, VEGA ET1031 RV32IM core
at 100 MHz) over its USB-serial port. All classical instructions then run on Indian silicon, and
each quantum instruction traps into the firmware as in QEMU.

```bash
pip install pyserial
python tools/aries_run.py --port /dev/ttyUSB0 examples/ --shots 100     # press RESET when asked
python labs/qec/run_lab.py --board aries --port /dev/ttyUSB0 --shots 200
```

The first run uploads a 2.5 KB resident loader through the board's boot ROM (UART boot mode,
one press of RESET). It also reports which counters the core has and how it traps. After that,
every circuit is loaded over the serial port with a CRC check, with no further resets. The VEGA
ET1031 silently ignores custom-0 instructions instead of trapping, so on that core each quantum
instruction is preceded by an `ecall`, which the firmware forwards to the host. All classical code,
including feedback on measurement results, still runs natively on the core. See
[`tools/board/README.md`](https://github.com/ssmind5tech/qrvc/blob/main/tools/board/README.md) for the memory map, the protocol and
troubleshooting.

**Result on a C-DAC ARIES ECO (VEGA ET1031, 100 MHz): all 8 example and error-correction-lab
circuits pass,** 6 with the exact checks (statevector fidelity 1.000000000000 and correct
measurement mapping) and 2 by sampling. With the same seed the outcome distributions are identical
to QEMU's, so the ET1031 took exactly the same branches as an independent emulator in every shot.
Each quantum instruction takes about 7 ms, almost all of it the USB-serial round trip.

`--board qemu-sim` runs the identical loader flow in QEMU with the board's 250 KB memory map,
so the hardware path is tested without a board (`tests/test_board.py`). On WSL, attach the board
to Linux first with [usbipd-win](https://github.com/dorssel/usbipd-win).

## Teaching lab: quantum error correction

`labs/qec/` contains a ready-to-run lab (about 90 minutes, undergraduate level) on the
three-qubit repetition code. The repair step runs as real RISC-V branches on the emulated
control processor. It includes:

- three programs: an unprotected qubit, an encoded qubit without correction, and the full code with feedback correction;
- `run_lab.py`, which sweeps the error rate and compares with theory (3p^2 - 2p^3), optionally on QEMU;
- a worksheet with 13 questions, including an advanced part where noisy gates make correction counterproductive (the fault-tolerance threshold).

It uses the emulator's bit-flip noise model, also available directly:

```bash
qrvc run labs/qec/3_repetition_code.qasm --shots 1 --trace --idle-flip 0.3
python labs/qec/run_lab.py
```

`--idle-flip p` flips each qubit with probability p during each wait instruction (`delay`).
`--gate-flip p` flips each qubit a gate acts on, right after the gate.

## VS Code extension

`vscode-extension/` contains a thin wrapper around the CLI (plain JavaScript, no build step). It provides:

- syntax highlighting
- live diagnostics
- a side-by-side assembly preview that follows your edits
- listing view, Verify, and Run commands
- a status-bar target picker

Download `qrvc-vscode-0.1.0.vsix` from the [Releases page](https://github.com/ssmind5tech/qrvc/releases) and install it with **Extensions → … → Install from VSIX**, then set
`qrvc.pythonPath` if qrvc isn't installed in your default `python3`.

## Limitations and next steps

- The vector code generator loads qubit tables even for layers with only one or two gates, so
  sequential circuits come out larger than on the scalar target (e.g. QASMBench `adder_n10`: 345
  vs 155 instructions), while wide ones shrink a lot (`dnn_n16`: 714 vs 4,951). A small-layer
  fallback is the obvious next optimization.
- No qubit routing or connectivity constraints: the logical qubit index is the physical index.
- **Scalar target:** `if` bodies are limited to about 4 KiB of code (no branch relaxation), and `q.wait` is a global timeline.
- **Vector target:** delays are ignored (timing is expressed only through `Blk_imm`), and there is no feedback or reset support (see above).
- The optimizer is a peephole pass only (inverse cancellation and rotation merging). Commutation-aware scheduling, single-qubit resynthesis, and routing are natural next passes.
- Simulation-based verification tops out at 24 qubits. Compilation itself does not have this limit.
