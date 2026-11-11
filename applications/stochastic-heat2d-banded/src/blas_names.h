/* Fortran BLAS symbol names: plain (dgemm_), or with the scipy-openblas
   wheels' prefix (scipy_dgemm_) when built with -DOPENBLAS_SCIPY_PREFIX. */
#ifndef BLAS_NAMES_H
#define BLAS_NAMES_H
#ifdef OPENBLAS_SCIPY_PREFIX
#define BLAS_FN(name) scipy_##name##_
#else
#define BLAS_FN(name) name##_
#endif
#endif
