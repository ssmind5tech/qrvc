// Lab: quantum error correction, program 2 of 3
// Encode logical 1 into three qubits (|111>), store, decode, read qubit 0.
// There is NO correction step: does encoding alone help?
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] d;
bit[1] r;

x d[0];                     // prepare logical 1
cx d[0], d[1];              // encode: |1> -> |111>
cx d[0], d[2];
delay[1us];                 // storage: noise acts here
cx d[0], d[1];              // decode
cx d[0], d[2];
r[0] = measure d[0];
