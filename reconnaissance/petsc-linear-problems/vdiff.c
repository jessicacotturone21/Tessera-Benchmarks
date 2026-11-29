#include <petscvec.h>
int main(int argc, char **argv) {
  Vec a, b;
  PetscViewer v;
  PetscReal na, nd;
  char f1[256], f2[256];
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-a", f1, 256, NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-b", f2, 256, NULL));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &a));
  PetscCall(VecCreate(PETSC_COMM_WORLD, &b));
  PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD, f1, FILE_MODE_READ, &v));
  PetscCall(VecLoad(a, v));
  PetscCall(PetscViewerDestroy(&v));
  PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD, f2, FILE_MODE_READ, &v));
  PetscCall(VecLoad(b, v));
  PetscCall(PetscViewerDestroy(&v));
  PetscCall(VecNorm(a, NORM_2, &na));
  PetscCall(VecAXPY(b, -1, a));
  PetscCall(VecNorm(b, NORM_2, &nd));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "|a|=%g |a-b|/|a|=%g\n", (double)na,
                        (double)(nd / na)));
  PetscCall(VecDestroy(&a));
  PetscCall(VecDestroy(&b));
  PetscCall(PetscFinalize());
  return 0;
}
