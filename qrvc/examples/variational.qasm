// A layer of a hardware-efficient ansatz: per-qubit angles exercise QV.ROT.V
OPENQASM 3.0;
include "stdgates.inc";
qubit[6] q;
bit[6] c;
ry(0.11) q[0]; ry(0.52) q[1]; ry(1.03) q[2]; ry(1.57) q[3]; ry(2.09) q[4]; ry(2.61) q[5];
cz q[0], q[1]; cz q[2], q[3]; cz q[4], q[5];
cz q[1], q[2]; cz q[3], q[4];
rz(0.7) q;
c = measure q;
