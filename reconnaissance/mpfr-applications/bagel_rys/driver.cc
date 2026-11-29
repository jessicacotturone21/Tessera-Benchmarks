#include "mpreal.h"
#include <chrono>
#include <cstdio>
#include <vector>
using namespace std;
using mpfr::mpreal;
void rysroot_gmp(const vector<mpreal> &, vector<mpreal> &, vector<mpreal> &,
                 const int, const int);
void rysroot_gmp_hoisted(const vector<mpreal> &, vector<mpreal> &,
                         vector<mpreal> &, const int, const int);
int main(int argc, char **argv) {
  mpreal::set_default_prec(2048);
  int nroots[] = {1, 3, 7, 13, 25, 40};
  for (int nr : nroots) {
    // one Chebyshev box: 12 points in T in [2,4] (get_C calls rysroot_gmp once
    // per point)
    double tA = 0, tB = 0;
    double maxdiff = 0;
    for (int rep = 0; rep < 3; rep++) {
      for (int arm = 0; arm < 2; arm++) {
        auto t0 = chrono::steady_clock::now();
        vector<mpreal> keep;
        for (int i = 0; i < 12; i++) {
          vector<mpreal> ta(1);
          ta[0] = mpreal(2.05 + i / 7.0);
          vector<mpreal> dx(nr), dw(nr);
          if (arm == 0)
            rysroot_gmp(ta, dx, dw, nr, 1);
          else
            rysroot_gmp_hoisted(ta, dx, dw, nr, 1);
          keep.push_back(dx[0]);
          keep.push_back(dw[nr - 1]);
        }
        double dt =
            chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        if (arm == 0) {
          if (rep == 0 || dt < tA)
            tA = dt;
        } else {
          if (rep == 0 || dt < tB)
            tB = dt;
        }
        static vector<mpreal> ref;
        if (arm == 0)
          ref = keep;
        else
          for (size_t k = 0; k < keep.size(); k++)
            if (keep[k] != ref[k])
              maxdiff = 1;
      }
    }
    printf("nroot=%2d  orig=%.4fs  hoisted=%.4fs  speedup=%.2fx  "
           "results_identical=%s\n",
           nr, tA, tB, tA / tB, maxdiff == 0 ? "yes" : "NO");
  }
}
