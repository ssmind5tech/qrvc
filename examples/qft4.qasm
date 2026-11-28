// 4-qubit QFT on |0101>, with the standard controlled-phase ladder and final swaps
OPENQASM 3.0;
include "stdgates.inc";
const int n = 4;
qubit[n] q;
bit[n] c;
x q[0];
x q[2];
for int j in [0:n-1] {
  h q[j];
  for int k in [j+1:n-1] {
    cp(pi / 2**(k-j)) q[k], q[j];
  }
}
swap q[0], q[3];
swap q[1], q[2];
c = measure q;
