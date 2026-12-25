// (double)(float)x written out for two and four elements.  With a plain cast GCC 11.4 at -O3 leaves out the rounding to
// float (its straight-line vectoriser); 7.5, 9.3, 9.4, 10.3 and 11.5 are right.  roundtrip.h is written by the test: the
// CPU prelude's __double2float_rn, or a plain cast.  Exit status: 0 right, 1 wrong.  (tests/edge.py)
#include <cstdio>

#include "roundtrip.h"

__attribute__((noinline)) void two(double* __restrict o, const double* x, const double* q) {
  float v[2];
  double d[2];
  v[0] = __double2float_rn(x[0]);
  v[1] = __double2float_rn(x[1]);
  d[0] = (double)v[0];
  d[1] = (double)v[1];
  o[0] = q[0] * d[0];
  o[1] = q[1] * d[1];
}

__attribute__((noinline)) void four(double* __restrict o, const double* x, const double* q) {
  float v[4];
  double d[4];
  v[0] = __double2float_rn(x[0]);
  v[1] = __double2float_rn(x[1]);
  v[2] = __double2float_rn(x[2]);
  v[3] = __double2float_rn(x[3]);
  d[0] = (double)v[0];
  d[1] = (double)v[1];
  d[2] = (double)v[2];
  d[3] = (double)v[3];
  o[0] = q[0] * d[0];
  o[1] = q[1] * d[1];
  o[2] = q[2] * d[2];
  o[3] = q[3] * d[3];
}

int main() {
  const double x[4] = {0.1, 1e-300, 1.0 / 3, 0.7}, q[4] = {1, 1, 1, 1};
  double o[4], want[4];
  int bad = 0;
  for (int i = 0; i < 4; ++i) {
    volatile float f = (float)x[i];
    want[i] = f;
  }
  two(o, x, q);
  for (int i = 0; i < 2; ++i) bad += o[i] != want[i];
  four(o, x, q);
  for (int i = 0; i < 4; ++i) bad += o[i] != want[i];
  printf("%d of 6 wrong\n", bad);
  return bad != 0;
}
