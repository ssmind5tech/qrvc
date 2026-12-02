# qrvc: OpenQASM to RISC-V Quantum Extension Compiler

## What it is

qrvc is a software tool that translates quantum computer programs into instructions a RISC-V processor can execute. It is designed for quantum control processors: the conventional chips that operate a quantum computer's qubits and respond to measurement results in real time.

Each hardware design is described in a short configuration file, so one tool serves many designs without reprogramming. qrvc also checks its own output automatically, confirming that each translated program behaves exactly like the original. It is currently an alpha research prototype, released as open source under the MIT license.

## How it works

![How qrvc works: a quantum program goes through the qrvc compiler, configured by a hardware profile, into a RISC-V program that runs on a control processor; verification checks the program against the original](how-it-works.svg)

A developer writes a quantum program in the industry-standard OpenQASM language. qrvc translates it into instructions for the chosen hardware, guided by a hardware profile, and the result runs on a RISC-V control processor. Every output can be verified automatically against the original program.

## Key capabilities

- **Accepts standard quantum programs.** qrvc reads OpenQASM 2 and 3, the most widely used languages for describing quantum circuits.
- **Supports different hardware.** Two hardware designs are built in: a reference design suited to programs that react to measurements, and HiSEP-Q 2.0, a published design from the Technical University of Munich that processes many qubits at once. New designs are added with a configuration file, not new code.
- **Adapts to each design automatically.** Operations a design does not support directly are rewritten using the ones it does.
- **Produces compact code.** On designs that handle many qubits per instruction, qrvc groups operations to reduce program size.
- **Works with standard tools.** Output is accepted, unchanged, by the standard GNU and LLVM development tools for RISC-V.
- **Checks its own work.** Every translated program can be verified automatically against the original.
- **Integrates with Visual Studio Code.** An editor extension highlights errors while typing and shows the translated program side by side.

## Requirements

qrvc runs on any standard computer with Python 3.10 or later. All other components are optional and needed only for additional checks.

| Component | Purpose | Required |
| --- | --- | --- |
| Python 3.10+ with NumPy | Runs the compiler | Yes |
| Qiskit (IBM's open-source quantum toolkit) | Independent check of results | Optional |
| GNU RISC-V development tools | Confirms output matches the industry-standard toolchain | Optional |
| QEMU processor emulator | Runs translated programs on a simulated RISC-V processor | Optional |
| Visual Studio Code | Editor extension | Optional |

Linux is the tested platform. On Windows, qrvc runs inside the Windows Subsystem for Linux (WSL) with Ubuntu 22.04 or 24.04.

## Installation and usage

qrvc installs with a single command from its project folder:

```bash
pip install -e .
```

It is operated from the command line. The four main commands are:

| Command | Result |
| --- | --- |
| `qrvc compile program.qasm -o program.s` | Translates a quantum program into a RISC-V program file |
| `qrvc compile program.qasm -t hisepq2` | Translates for a specific hardware design (here, HiSEP-Q 2.0) |
| `qrvc verify program.qasm` | Confirms the translated program behaves exactly like the original |
| `qrvc run program.qasm --shots 1000` | Simulates the program 1,000 times and reports the measured outcomes |

The included [README](../README.md) documents further options, including custom hardware profiles, output formats and the independent verification tools.

## Who can use it, and for what

qrvc is best suited today to organizations designing or evaluating quantum control hardware, and to education and research. It is not yet intended for operating production quantum computers.

| Audience | Application |
| --- | --- |
| Quantum hardware designers | Compare candidate instruction designs on real benchmark programs before building hardware |
| RISC-V processor teams | Assess a processor, such as C-DAC's VEGA family, as a controller for quantum computers |
| Universities and training programs | Teach how quantum programs reach hardware, using low-cost boards and simulation |
| Research groups | Study compilation and verification methods for quantum control systems |
| Software and verification engineers | Adopt its automated checking approach for similar translation tools |

## Validation

qrvc has passed every check to date with no errors, and the results have been reproduced on two independent computers.

| Check | What it confirms | Result |
| --- | --- | --- |
| Automated test suite | 147 tests, including randomly generated programs | All pass |
| Comparison with IBM's Qiskit | Results match an independent, widely used quantum simulator on 48 standard benchmark programs | 0 mismatches |
| Comparison with GNU tools | Output is identical, byte for byte, to what the standard RISC-V toolchain produces | Identical |
| Execution on a simulated processor | Programs run correctly on QEMU, an independent RISC-V emulator, across 39 benchmarks | 0 mismatches |
| Deliberate fault tests | Intentionally introduced errors are caught by the checks | All caught |

The benchmark programs come from QASMBench, a public suite maintained by Pacific Northwest National Laboratory. qrvc's output has not yet been run on physical quantum control hardware.

## Current limitations and roadmap

As a prototype, qrvc has known limitations:

- It has not yet been tested on physical quantum control hardware.
- Some instruction codes for the HiSEP-Q design are provisional, because the published paper does not specify them all.
- It supports the core of OpenQASM 3 but not its more advanced real-time programming features.
- Timing is modelled only approximately.
- Automated verification is practical for programs of up to about 16 qubits.

Planned next steps, in order of priority:

1. Demonstrate qrvc on real hardware, such as a VEGA ET1031 processor on an ARIES development board.
2. Support OpenQASM 3's advanced real-time features.
3. Model instruction timing accurately.
4. Further reduce code size for sequential programs on multi-qubit designs.
