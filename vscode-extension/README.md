# qrvc for VS Code

OpenQASM 2/3 support plus one-click compilation to RISC-V quantum custom-extension assembly,
powered by the `qrvc` compiler.

## Features

- **Syntax highlighting** for `.qasm` files.
- **Live diagnostics** as you type (unknown gates, bad indices, unsupported features, target limitations).
- **Compile to RISC-V** (`Ctrl+Alt+B`, or the chip icon in the editor title). The assembly opens side by side and updates as you edit.
- **Show Machine-Code Listing**: addresses, encoded words, and disassembly.
- **Verify**: emulates the compiled machine code and proves it equivalent to your source circuit.
- **Run on Emulator**: shows a histogram of measurement outcomes.
- **Target picker** in the status bar: `rvq-ref`, `hisepq2`, or any `.toml` target description.
- **Save Assembly File** writes a `.s` file ready for `riscv64-unknown-elf-as`.

## Requirements

Python 3.10+ with qrvc installed:

    pip install /path/to/qrvc      # or: pip install -e .  inside the qrvc repo

If qrvc lives in a virtual environment, set `qrvc.pythonPath` to that interpreter.

## Settings

| Setting | Default | |
|---|---|---|
| `qrvc.pythonPath` | `python3` | interpreter with qrvc installed |
| `qrvc.target` | `rvq-ref` | built-in target or path to a `.toml` file |
| `qrvc.optimizationLevel` | `1` | `0` disables peephole optimisation |
| `qrvc.liveDiagnostics` | `true` | check while typing |
| `qrvc.shots` | `1024` | shots for Run / Verify |
