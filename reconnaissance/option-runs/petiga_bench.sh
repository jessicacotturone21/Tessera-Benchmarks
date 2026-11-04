#!/bin/bash
# usage: petiga_bench.sh rounds  -- runs each case with default vs "-ksp_type cg -pc_type icc" interleaved
D=/tmp/claude-1031/-mnt2-jessicacotturone21/a8282517-cca9-4f67-8e66-2ac5a18e4a42/scratchpad/clones/PetIGA-3.19/demo
R=${1:-3}; CORE=${CORE:-7}
cases=(
"Poisson3D -iga_elements 96 -iga_degree 1"
"Poisson3D -iga_elements 128 -iga_degree 1"
"Poisson -iga_dim 3 -iga_elements 96 -iga_degree 1"
"Laplace -iga_dim 3 -iga_elements 96 -iga_degree 1"
"L2Projection -d 3 -N 64 -p 2"
"Elasticity3D -iga_elements 48 -iga_degree 1"
)
arms=("" "-ksp_type cg -pc_type icc")
for r in $(seq $R); do
 for c in "${cases[@]}"; do
  for ai in 0 1; do
   out=$(cd $D && taskset -c $CORE ./$c ${arms[$ai]} -ksp_converged_reason -log_view 2>&1)
   tot=$(echo "$out" | awk '/^Time \(sec\):/{print $3}')
   ks=$(echo "$out" | awk '/^KSPSolve /{print $4}')
   pc=$(echo "$out" | awk '/^PCSetUp /{print $4}')
   it=$(echo "$out" | grep -o "iterations [0-9]*" | head -1 | awk '{print $2}')
   echo "round=$r case=\"$c\" arm=$ai total=$tot kspsolve=$ks pcsetup=$pc its=$it"
  done
 done
done
