// Quantum teleportation with mid-circuit measurement and classical feed-forward
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;

// state to teleport: ry(1.1) rz(0.4) |0>
ry(1.1) q[0];
rz(0.4) q[0];

h q[1];
cx q[1], q[2];

cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];

if (c[1] == 1) x q[2];
if (c[0] == 1) z q[2];

// undo the preparation: q[2] should now be |0> with certainty
rz(-0.4) q[2];
ry(-1.1) q[2];
c[2] = measure q[2];
