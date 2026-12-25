// A wrong value from GCC 10.3, 11.4 and 11.5 (7.5, 9.3 and 9.4 are right): g++ -O3 -march=haswell -mtune=znver2 vzeroupper.cc
// prints x[7] = 1 where 2.5 is right, and is right with -mno-vzeroupper.  The value of g's argument is kept in a register
// across a vzeroupper (-fgcse-after-reload), which GCC then takes to destroy it: the instruction that sets it is deleted.
// Exit status 1 = wrong.  Every variable is set before it is read.  tests/edge.py builds and runs this file.
#include <cstdio>
extern "C" __attribute__((noipa)) double g(double v) { return v * 0.5 + 1.0; }
extern "C" __attribute__((noipa)) double h(double v) { return v - 0.25; }
extern "C" __attribute__((noipa)) void f(double* __restrict x, double* __restrict a, double* __restrict b, int n) {
  double p3 = 0.0;
  double p4 = 0.0;
  double p5 = x[5];
  double p6 = x[6];
  double p7 = x[7];
  double p8 = x[8];
  double p9 = x[9];
  for (int i = 0; i < 4; ++i) a[i] = b[i] + 1.0;
  double t0, t1, t2;
    if (p8 > p4) {
      t0 = p9;
      t1 = h(p3);
      t2 = p9;
    } else {
        t0 = p9;
        t1 = 1.5;
        t2 = 1.5;
    }
  if (t0 > 0.5) x[7] += g(p9);
  if (t1 > 0.5) x[1] += h(p7);
  x[4] += g(t2);
  x[5] += p5;
  x[6] += p6;
  x[7] += p7;
  x[8] += p8;
  x[9] += p9;
}
int main() {
  int bad = 0;
  const double S[2] = {1.0, -1.0};
  for (double s : S) {
    double x[10] = {0, 0, 0, 0, 0, 0, 0, 0, s, 3.0}, a[8] = {}, b[8] = {};
    f(x, a, b, 1);
    const double right = 3.0 * 0.5 + 1.0;
    printf("x[7] = %g, right is %g\n", x[7], right); bad |= x[7] != right;
  }
  return bad;
}
