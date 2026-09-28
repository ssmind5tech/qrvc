// 8 Bell pairs - the example from the HiSEP-Q 2.0 paper (Listing 1)
OPENQASM 3.0;
include "stdgates.inc";
qubit[16] q;
bit[8] c;
for int i in [0:7] {
  h q[2*i];
  cx q[2*i], q[2*i+1];
  measure q[2*i] -> c[i];
}
