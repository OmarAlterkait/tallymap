// One row per i, one sum per j over two lanes; the lane's flag c picks the array the term is read from.  At -O3 for a
// CPU with AVX2, GCC 10.3, 11.4 and 11.5 give other sums: they turn the picks into masked loads (if-conversion) and
// vectorise the loop over j.  Right with -fno-tree-loop-if-convert.  Exit status: 0 right, 1 wrong.  (tests/edge.py)
#include <cstdio>

__attribute__((noinline)) void sums(const int* __restrict c, const float* __restrict a, const float* __restrict b,
                                    float* __restrict r) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 2; ++j) {
      float s = c[2 * i] == 0 ? a[4 * i + j] : b[4 * i + j];
      s = s + (c[2 * i + 1] == 0 ? a[4 * i + j + 2] : b[4 * i + j + 2]);
      r[2 * i + j] = s;
    }
}

int main() {
  const int c[6] = {0, 1, 1, 0, 1, 1};
  const float want[6] = {102, 104, 110, 112, 218, 220};
  float a[12], b[12], r[6];
  for (int k = 0; k < 12; ++k) a[k] = k, b[k] = 100 + k;
  sums(c, a, b, r);
  int bad = 0;
  for (int k = 0; k < 6; ++k) bad += r[k] != want[k];
  printf("sums %g %g %g %g %g %g, right is 102 104 110 112 218 220\n", r[0], r[1], r[2], r[3], r[4], r[5]);
  return bad != 0;
}
