/* LAPACKE symbol names: plain (LAPACKE_dgesv), or with the scipy-openblas
   wheels' prefix (scipy_LAPACKE_dgesv) when built with -DOPENBLAS_SCIPY_PREFIX.
 */
#ifndef LAPACKE_NAMES_H
#define LAPACKE_NAMES_H
#include <lapacke.h>
#ifdef OPENBLAS_SCIPY_PREFIX
#define LAPACKE(name) scipy_LAPACKE_##name
#else
#define LAPACKE(name) LAPACKE_##name
#endif
#endif
