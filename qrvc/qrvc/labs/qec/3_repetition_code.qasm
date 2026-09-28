// Lab: quantum error correction, program 3 of 3
// The three-qubit repetition (bit-flip) code with active correction.
// After storage, two helper qubits (ancillas) measure the parities d0^d1 and d1^d2
// without disturbing the data. The RISC-V control processor reads those results and
// branches to fix the one qubit that disagrees; this is the feedback loop.
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] d;      // data qubits
qubit[2] a;      // ancillas for the syndrome measurement
bit[2] s;        // syndrome: s[0] = parity(d0, d1), s[1] = parity(d1, d2)
bit[1] r;        // final logical result

x d[0];                     // prepare logical 1
cx d[0], d[1];              // encode: |1> -> |111>
cx d[0], d[2];
delay[1us];                 // storage: noise acts here

reset a;                    // fresh ancillas, prepared after storage
cx d[0], a[0];              // a0 = d0 xor d1
cx d[1], a[0];
cx d[1], a[1];              // a1 = d1 xor d2
cx d[2], a[1];
s[0] = measure a[0];
s[1] = measure a[1];

if (s == 1) x d[0];         // only d0 disagrees with the others
if (s == 3) x d[1];         // d1 disagrees with both neighbours
if (s == 2) x d[2];         // only d2 disagrees

cx d[0], d[1];              // decode
cx d[0], d[2];
r[0] = measure d[0];
