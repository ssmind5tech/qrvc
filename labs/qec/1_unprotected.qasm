// Lab: quantum error correction, program 1 of 3
// An unprotected qubit: store logical 1 for 1 us, then read it.
// Any bit flip during storage turns the answer into 0.
OPENQASM 3.0;
include "stdgates.inc";
qubit[1] d;
bit[1] r;

x d[0];          // prepare logical 1
delay[1us];      // storage: noise acts here
r[0] = measure d[0];
