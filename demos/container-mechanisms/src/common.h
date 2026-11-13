#include <cstdio>
#include <cstdlib>
static unsigned rng = 12345;
static int next_int(int m) { rng = rng * 1103515245u + 12345u; return (int)((rng >> 8) % (unsigned)m); }
