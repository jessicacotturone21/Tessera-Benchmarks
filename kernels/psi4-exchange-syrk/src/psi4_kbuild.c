// A reproduction of Psi4's density-fitted exchange build, DFHelper::compute_K
// (psi4/src/psi4/lib3index/dfhelper.cc:3346-3372, commit 64fc540), called once
// per block of the auxiliary index (dfhelper.cc:3150), with its first
// transform DFHelper::first_transform_pQq (same file). Simplified: no Schwarz
// screening (every function pair counts, so sp_size = nbf), one density, and
// the same (Q|mn) block reused for every auxiliary block instead of read from
// disk.
//
//   psi4_kbuild nbf nocc block_size nblocks symmetric [out.bin]
//
// Prints the time for all blocks, and the part spent in the K product; writes
// K.
#include "psi4_tessera.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int nbf_;
static double k_time = 0;

// dfhelper.cc first_transform_pQq: for each p, (Qm)(mb) -> (Qb), stored as
// T[p][Q][b] (row p of T is block_size * bsize long).
__attribute__((noinline)) static void
first_transform_pQq(int bsize, int block_size, double *Mp, double *Tp,
                    double *Bp) {
  for (int k = 0; k < nbf_; k++)
    C_DGEMM('N', 'N', block_size, bsize, nbf_, 1.0,
            &Mp[(size_t)k * block_size * nbf_], nbf_, Bp, bsize, 0.0,
            &Tp[(size_t)k * block_size * bsize], bsize);
}

// dfhelper.cc compute_K, for one density.
__attribute__((noinline)) static void
compute_K(double *Clp, double *Crp, double *Kp, double *T1p, double *T2p,
          double *Mp, int nocc, int block_size, int lr_symmetric) {
  // compute first tmp
  first_transform_pQq(nocc, block_size, Mp, T1p, Clp);
  // compute second tmp
  if (lr_symmetric) {
    T2p = T1p;
  } else {
    first_transform_pQq(nocc, block_size, Mp, T2p, Crp);
  }
  // compute K
  double t0 = now();
#ifdef MANUAL
  if (T2p == T1p)
    tl_gemm_aat(nbf_, nocc * block_size, 1.0, T1p, nocc * block_size, 1.0, Kp,
                nbf_);
  else
#endif
    C_DGEMM('N', 'T', nbf_, nbf_, nocc * block_size, 1.0, T1p,
            nocc * block_size, T2p, nocc * block_size, 1.0, Kp, nbf_);
  k_time += now() - t0;
}

int main(int argc, char **argv) {
  if (argc < 6) {
    fprintf(stderr,
            "usage: %s nbf nocc block_size nblocks symmetric [out.bin]\n",
            argv[0]);
    return 1;
  }
  nbf_ = atoi(argv[1]);
  int nocc = atoi(argv[2]), block_size = atoi(argv[3]), nblocks = atoi(argv[4]),
      sym = atoi(argv[5]);
  size_t nbf = nbf_;
  double *Mp = malloc(sizeof(double) * nbf * block_size * nbf);
  double *Cl = malloc(sizeof(double) * nbf * nocc),
         *Cr = malloc(sizeof(double) * nbf * nocc);
  double *T1 = malloc(sizeof(double) * nbf * block_size * nocc),
         *T2 = malloc(sizeof(double) * nbf * block_size * nocc);
  double *K = calloc(nbf * nbf, sizeof(double));
  srand(11);
  for (size_t i = 0; i < nbf * block_size * nbf; ++i)
    Mp[i] = rand() / (double)RAND_MAX - 0.5;
  for (size_t i = 0; i < nbf * nocc; ++i) {
    Cl[i] = rand() / (double)RAND_MAX - 0.5;
    Cr[i] = sym ? Cl[i] : rand() / (double)RAND_MAX - 0.5;
  }
  double t0 = now();
  for (int b = 0; b < nblocks; ++b)
    compute_K(Cl, Cr, K, T1, T2, Mp, nocc, block_size, sym);
  double total = now() - t0;
  double sum = 0;
  for (size_t i = 0; i < nbf * nbf; ++i)
    sum += K[i];
  printf("nbf=%d nocc=%d block=%d k=%d blocks=%d sym=%d  total %.4f s  "
         "K-product %.4f s  sum(K) %.10e\n",
         nbf_, nocc, block_size, nocc * block_size, nblocks, sym, total, k_time,
         sum);
  if (argc > 6) {
    FILE *f = fopen(argv[6], "wb");
    fwrite(K, sizeof(double), nbf * nbf, f);
    fclose(f);
  }
  return 0;
}
