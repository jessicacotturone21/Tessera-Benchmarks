#!/usr/bin/env bash
#
# Make build/run/N<n>/options.toml: ExaConstit's test/data/voce_ea.toml -- a
# crystal-plasticity problem on an auto-generated unit cube -- on an n x n x n
# hex8 mesh with no serial refinement, with the material switched to a UMAT
# (below).
#
#   ./make_options.sh <n>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"
N="$1"
DATA="$EXA_BUILDS/ExaConstit/test/data"
mkdir -p "build/run/N$N"
ln -sf "$DATA/custom_dt.txt" "build/run/N$N/custom_dt.txt"
# The material becomes one region of ExaConstit's UMAT model, in the current
# [[Materials]] format -- SimulationState only creates the def_grad_beg field
# AbaqusUmatModel works from for a UMAT region, and the legacy [Model] format
# cannot name a UMAT library (option_parser_v2.cpp: its [Model.UMAT] branch is
# unreachable). The UMAT is ExaConstit's test UMAT, src/umats/umat.cxx, from the
# library the build made. No crystal plasticity, so no grains. The keys are the
# ones MaterialOptions::from_toml reads (name, cp), which is not how
# src/options.toml spells them (material_name, crystal_plasticity).
UMAT_LIB="$(cd build && pwd)/libexaumat.so"
python3 - "$DATA/voce_ea.toml" "build/run/N$N/options.toml" "$N" "$UMAT_LIB" <<'PY'
import re, sys
src, dst, n, lib = sys.argv[1:]
s = open(src).read()
s = s.replace("ncuts = [5, 5, 5]", f"ncuts = [{n}, {n}, {n}]").replace("ref_ser = 1", "ref_ser = 0")
s = s.replace('Version = "0.6.0"', 'Version = "0.9.0"')
s = re.sub(r"\[Properties\].*?(?=\[BCs\])", "", s, flags=re.S)
s = re.sub(r"\[Model\].*?(?=# Options related to our time steps)", "", s, flags=re.S)
s += f"""
[[Materials]]
    name = "umat_test"
    region_id = 1
    temperature = 298.0
    mech_type = "umat"
    [Materials.Properties]
        num_props = 2
        values = [3000.0, 0.35]
    [Materials.State_Vars]
        num_vars = 5
        values = [0.0, 0.0, 0.0, 0.0, 0.0]
    [Materials.Model]
        mech_type = "umat"
        cp = false
        [Materials.Model.UMAT]
            library_path = "{lib}"
            function_name = "umat_"
            load_strategy = "persistent"
            enable_dynamic_loading = true
"""
open(dst, "w").write(s)
PY
grep -q "ncuts = \[$N, $N, $N\]" "build/run/N$N/options.toml"
echo "build/run/N$N/options.toml"
