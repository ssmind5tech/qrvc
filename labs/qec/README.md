# Lab: Quantum error correction on a RISC-V control processor

**Time:** about 90 minutes · **Level:** undergraduate · **Prerequisites:** basic quantum gates (X, CNOT), measurement

## Goal

Qubits are fragile: while a quantum computer stores information, random errors flip qubits.
In this lab you will protect a qubit with the **three-qubit repetition code** and measure how much
it helps.

The key idea is the **feedback loop**. A classical processor, here a RISC-V core, reads
measurement results in the middle of the program and decides, instruction by instruction, which
qubit to repair. You will see that loop as real RISC-V branch instructions.

## Background in one page

**The noise.** During storage, each qubit independently flips (0 becomes 1, 1 becomes 0) with
probability *p*.

**The code.** Instead of storing a 1 in one qubit, store it in three: `111`. If one qubit flips,
say to `101`, the majority still says 1. But we must not simply *look* at the data qubits, since
measuring them would destroy a quantum state. Instead, two helper qubits (**ancillas**) measure
only the **parities**: whether qubits 0 and 1 agree, and whether qubits 1 and 2 agree. This
two-bit result is the **syndrome**:

| Syndrome `s` (s1 s0) | Meaning | Repair |
|---|---|---|
| 00 (s = 0) | all agree | none |
| 01 (s = 1) | qubit 0 disagrees | flip qubit 0 |
| 11 (s = 3) | qubit 1 disagrees | flip qubit 1 |
| 10 (s = 2) | qubit 2 disagrees | flip qubit 2 |

The repair depends on a measurement made moments earlier, so the processor must branch in real
time. That is the job of a quantum control processor.

**The prediction.** The code fails only if two or more of the three qubits flip:
P(fail) = 3p² − 2p³. For p = 0.1 that is 2.8%, versus 10% for an unprotected qubit.

## Setup

From the qrvc project folder, with its Python environment active:

```bash
python -m pytest -q -k "lab or noise or repetition"    # quick self-check: all pass
```

The three programs are in `labs/qec/`:

| File | What it does |
|---|---|
| `1_unprotected.qasm` | stores logical 1 in a single qubit |
| `2_encoded_no_correction.qasm` | encodes into three qubits, decodes, and reads one qubit, with **no** correction |
| `3_repetition_code.qasm` | the full code: encode, store, measure the syndrome, repair, decode |

## Part 1: read the program and its machine code (20 min)

1. Open `3_repetition_code.qasm` and read the comments.
2. Compile it and look at the RISC-V output:
   ```bash
   qrvc compile labs/qec/3_repetition_code.qasm --emit lst
   ```
   In VS Code, you can instead open the file and press `Ctrl+Alt+B`.
3. Find the three `if` statements in the listing. Each becomes `lbu` (load the syndrome bits),
   `beq` (compare and branch) and a `q.x` gate on the branch target.

**Questions**

- Q1. How many RISC-V instructions does the program have, and how many are quantum instructions?
- Q2. Which instructions store the syndrome bits after measurement? Where in memory do they go?
- Q3. Try `qrvc compile labs/qec/3_repetition_code.qasm -t hisepq2`. Why does HiSEP-Q 2.0 reject it?

## Part 2: watch one noisy run (15 min)

Run a single shot with a high error rate and print every quantum operation:

```bash
qrvc run labs/qec/3_repetition_code.qasm --shots 1 --trace --idle-flip 0.3
```

Lines marked `noise: bit flip` show where errors struck. Repeat the command a few times.

**Questions**

- Q4. Find a run with exactly one flip on a data qubit (q0, q1 or q2). What syndrome was measured, and which `x` repair was applied?
- Q5. Find a run with two data-qubit flips. What happened to the final result, and why?
- Q6. Sometimes an ancilla (q3 or q4) flips during storage. Why does that not matter here? (Hint: look at what happens to the ancillas right after storage.)

## Part 3: measure the benefit (20 min)

Sweep the error rate across all three programs:

```bash
python labs/qec/run_lab.py
```

This prints a table and writes `labs/qec/results.csv` and `results.png`. Expected shape:

| p | Unprotected | Encoded, no correction | Repetition code | Theory |
|---|---|---|---|---|
| 0.05 | ≈ 0.05 | ≈ 0.05 | ≈ 0.007 | 0.0073 |
| 0.10 | ≈ 0.10 | ≈ 0.10 | ≈ 0.028 | 0.0280 |
| 0.30 | ≈ 0.30 | ≈ 0.30 | ≈ 0.216 | 0.2160 |

**Questions**

- Q7. Encoding into three qubits without correction does **not** help. Explain why from the program.
- Q8. By what factor does the code reduce the error rate at p = 0.01? Derive it from 3p² − 2p³ and compare with your measurement. Why is the measured value noisy there?
- Q9. At what p does the code stop helping? Show it algebraically.

## Part 4: an independent processor (10 min, needs QEMU)

Repeat a few points with the classical code executed by QEMU, an independent RISC-V emulator,
instead of qrvc's own:

```bash
python labs/qec/run_lab.py --qemu --shots 200 --p 0.05 0.1 0.2
```

This takes about a minute per error rate. Every branch in the repair logic now runs on QEMU.

If you have a C-DAC ARIES board, run the same points on real silicon instead. The repair logic
then executes on the board's VEGA ET1031 core:

```bash
python labs/qec/run_lab.py --board aries --port /dev/ttyUSB0 --shots 200 --p 0.05 0.1 0.2
```

- Q10. Do the results agree with Part 3 within sampling noise? What does this independent run rule out?

## Part 5 (advanced): when correction makes things worse (25 min)

Real gates are noisy too. Add a 2% flip probability after every gate:

```bash
python labs/qec/run_lab.py --gate-flip 0.02 --p 0.01 0.05 0.1 0.2
```

You should find that at low storage noise the "protected" qubit now fails **more often** than the
unprotected one.

- Q11. Count the gates each data qubit and ancilla passes through in `3_repetition_code.qasm`. Use that to explain the result.
- Q12. Lower `--gate-flip` (try 0.005 and 0.001). Roughly where does the code start helping again? This crossover is the idea behind the **fault-tolerance threshold**.
- Q13. Suggest one change to the program that would reduce the number of gates exposed to noise.

## What to hand in

Answers to Q1–Q13, your `results.png` from Part 3, and one plot from Part 5.

## Limits of this lab

- The noise model has only bit flips (X errors). Real qubits also suffer phase errors, which this code cannot correct; a full quantum code, such as the surface code, handles both.
- The qubits are simulated. The classical control flow is real RISC-V machine code, running on qrvc's emulator or on QEMU.
