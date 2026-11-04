#!/bin/bash
S=/tmp/claude-1031/-mnt2-jessicacotturone21/a8282517-cca9-4f67-8e66-2ac5a18e4a42/scratchpad
R=${1:-3}; CORE=${CORE:-13}
run() { # dir exe args...
  local d=$1; shift
  out=$(cd $d && taskset -c $CORE "$@" -ksp_converged_reason -log_view 2>&1)
  tot=$(echo "$out" | awk '/^Time \(sec\):/{print $3}')
  ks=$(echo "$out" | awk '/^KSPSolve /{print $4}')
  pc=$(echo "$out" | awk '/^PCSetUp /{print $4}')
  cr=$(echo "$out" | grep -E "Linear solve" | head -1 | sed 's/Linear solve //')
  echo "total=$tot kspsolve=$ks pcsetup=$pc [$cr]"
}
L=$S/bench/libmesh; P=$S/clones/PetIGA-3.19/demo
for r in $(seq $R); do
  echo "r=$r intro_ex4 d3n40 default       $(run $L ./introduction_ex4 -d 3 -n 40)"
  echo "r=$r intro_ex4 d3n40 cg+icc        $(run $L ./introduction_ex4 -d 3 -n 40 -ksp_type cg -pc_type icc)"
  echo "r=$r intro_ex4 d3n40 cg            $(run $L ./introduction_ex4 -d 3 -n 40 -ksp_type cg)"
  echo "r=$r soe_ex4 250x50 default        $(run $L ./systems_of_equations_ex4 -nx 250 -ny 50)"
  echo "r=$r soe_ex4 250x50 cg(run.sh)     $(run $L ./systems_of_equations_ex4 -nx 250 -ny 50 -ksp_type cg)"
  echo "r=$r soe_ex4 250x50 cg+icc         $(run $L ./systems_of_equations_ex4 -nx 250 -ny 50 -ksp_type cg -pc_type icc)"
  echo "r=$r soe_ex6 80x20x10 reverted     $(run $L ./soe_ex6_reverted -nx 80 -ny 20 -nz 10)"
  echo "r=$r soe_ex6 80x20x10 upstream-cg  $(run $L ./systems_of_equations_ex6 -nx 80 -ny 20 -nz 10)"
  echo "r=$r soe_ex6 80x20x10 revert+cg+icc $(run $L ./soe_ex6_reverted -nx 80 -ny 20 -nz 10 -ksp_type cg -pc_type icc)"
  echo "r=$r petiga Elasticity3D 48 default $(run $P ./Elasticity3D -iga_elements 48 -iga_degree 1)"
  echo "r=$r petiga Elasticity3D 48 cg      $(run $P ./Elasticity3D -iga_elements 48 -iga_degree 1 -ksp_type cg)"
  echo "r=$r petiga Elasticity 3d 32 default(gmres+icc) $(run $P ./Elasticity -iga_dim 3 -iga_elements 32 -iga_degree 1)"
  echo "r=$r petiga Elasticity 3d 32 cg     $(run $P ./Elasticity -iga_dim 3 -iga_elements 32 -iga_degree 1 -ksp_type cg)"
done
