// OpenQASM 2 style GHZ state with a custom gate and register broadcast
OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
creg c[5];
gate entangle a, b { cx a, b; }
h q[0];
entangle q[0], q[1];
entangle q[1], q[2];
entangle q[2], q[3];
entangle q[3], q[4];
barrier q;
measure q -> c;
