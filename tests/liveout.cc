// Two integers multiplied side by side in one loop; the first is also read behind the loop as the unsigned number it was before
// its last conversion.  At -O3 GCC 11.4 and 11.5 vectorise the pair and take that number from the scalar statements they leave in the
// vector loop, which run rounds / 4 times: too early a round.  Right with -fno-tree-loop-vectorize and at -O2.
// Exit status: 0 right, 1 wrong.  (tests/edge.py)
#include <cstdio>

template <class S, class U> __attribute__((noinline)) void powers(int n, const S* p, U m, S* r, U* q) {
  S a = p[0], b = p[1];
  for (int c = 0; c < n; ++c) { a = (S)((U)a * m); b = (S)((U)b * m); }
  r[0] = a; r[1] = b;
  q[0] = (U)a / 7;
}

template <class S, class U> int wrong() {
  int bad = 0;
  for (int n = 0; n < 34; ++n) {
    const S p[2] = {5, 11};
    U want = 5, q[1];
    S r[2];
    for (int c = 0; c < n; ++c) { volatile U w = want * (U)3; want = w; }
    powers<S, U>(n, p, 3, r, q);
    bad += q[0] != (U)(want / 7);
  }
  return bad;
}

int main() {
  const int a = wrong<int, unsigned>(), b = wrong<short, unsigned short>();
  printf("%d and %d of 34 wrong\n", a, b);
  return a + b != 0;
}
