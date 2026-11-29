#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
/* count all matches of re in subj, pcre2demo-style global loop */
static long all_matches(pcre2_code *re, const unsigned char *s, size_t n,
                        uint32_t extra, int jitcall) {
  pcre2_match_data *md = pcre2_match_data_create_from_pattern(re, NULL);
  size_t off = 0;
  long cnt = 0;
  uint32_t opts = 0;
  for (;;) {
    int rc = jitcall ? pcre2_jit_match(re, s, n, off, opts, md, NULL)
                     : pcre2_match(re, s, n, off, opts, md, NULL);
    if (rc < 0)
      break;
    cnt++;
    PCRE2_SIZE *ov = pcre2_get_ovector_pointer(md);
    off = ov[1] > ov[0] ? ov[1] : ov[1] + 1;
    if (off > n)
      break;
    opts = extra; /* 2nd and subsequent calls */
  }
  pcre2_match_data_free(md);
  return cnt;
}
int main(int argc, char **argv) {
  size_t n = argc > 1 ? atol(argv[1]) : 1000000;
  const char *pat = argc > 2 ? argv[2] : "[0-9]+";
  unsigned char *s = malloc(n + 8);
  size_t i = 0;
  unsigned r = 1;
  const char *words[] = {"alpha ",
                         "beta ",
                         "gr\xc3\xb6\xc3\x9f"
                         "e ",
                         "\xe6\x97\xa5\xe6\x9c\xac ",
                         "x=",
                         "\xce\xbb "};
  while (i < n) {
    r = r * 1103515245u + 12345u;
    if ((r >> 16) % 8 == 0) {
      int k = snprintf((char *)s + i, n + 8 - i, "%u ", (r >> 8) % 1000);
      i += k;
    } else {
      const char *w = words[(r >> 16) % 6];
      size_t k = strlen(w);
      if (i + k > n)
        break;
      memcpy(s + i, w, k);
      i += k;
    }
  }
  n = i;
  s[n] = 0;
  int err;
  PCRE2_SIZE eo;
  for (int jit = 0; jit < 2; jit++) {
    pcre2_code *re = pcre2_compile((PCRE2_SPTR)pat, PCRE2_ZERO_TERMINATED,
                                   PCRE2_UTF, &err, &eo, NULL);
    if (jit)
      pcre2_jit_compile(re, PCRE2_JIT_COMPLETE);
    double t0 = now();
    long c1 = all_matches(re, s, n, 0, 0);
    double t1 = now();
    long c2 = all_matches(re, s, n, PCRE2_NO_UTF_CHECK, 0);
    double t2 = now();
    long c3 = 0;
    double t3 = t2;
    if (jit) {
      c3 = all_matches(re, s, n, 0, 1);
      t3 = now();
    }
    printf("n=%zu pat=%s %s matches=%ld  check-every-call %.4fs  NO_UTF_CHECK "
           "%.4fs  speedup %.1fx",
           n, pat, jit ? "JIT   " : "interp", c1, t1 - t0, t2 - t1,
           (t1 - t0) / (t2 - t1));
    if (jit)
      printf("  jit_match %.4fs (%ld)", t3 - t2, c3);
    printf("%s\n", c1 == c2 ? "" : "  MISMATCH");
    pcre2_code_free(re);
  }
}
