#!/usr/bin/env bash
#
# Times the programs built by build.sh. Four measurements, one per mode:
#
#   ./run.sh phases [rounds]            quad_bench, gxx/rcbase/annotated, each
#                                       phase timed (assembly, RHS, solve)
#   ./run.sh examples [rounds]          quad_bench, ex1, ex26, ex14: rcbase vs
#                                       annotated, against MFEM built with and
#                                       without -march=native; wall time
#   ./run.sh abs-l1-jacobi [rounds]     miniapps/diag-smoothers, 1 and 8 ranks
#   ./run.sh mg-abs-l1-jacobi [rounds]
#
# rounds defaults to 3. Arms are interleaved within each round. Single-rank
# runs are pinned to CPU $CPU, 8-rank runs to CPUS8 (default 9-16). Results go
# to results/<date>_<mode>.txt. The runs are long (examples: hours), so every
# mode but phases is resumable: rerun with RES=<that results file> and the
# measurements already in it are skipped. To outlive the session:
#   setsid nohup ./run.sh examples > build/run_examples.out 2>&1 < /dev/null &
#
# Each mode waits until the 1-minute load average is below MAX_LOAD (default
# 8) before it starts: the machine is shared.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../env.sh"
cd "$HERE"

MODE="${1:-}"
case "$MODE" in phases|examples|abs-l1-jacobi|mg-abs-l1-jacobi) ;;
  *) echo "usage: $0 phases|examples|abs-l1-jacobi|mg-abs-l1-jacobi [rounds]" >&2; exit 1 ;; esac
ROUNDS="${2:-3}"
CPUS8="${CPUS8:-9-16}"
MAX_LOAD="${MAX_LOAD:-8}"
B="$HERE/build"
DATA="$MFEM_DIR/data"
mkdir -p results "$B/runs"
RES="${RES:-$HERE/results/$(date +%Y-%m-%d_%H%M%S)_$MODE.txt}"
RUN="$B/runs/$MODE"; mkdir -p "$RUN"

while awk -v m="$MAX_LOAD" '{exit !($1 >= m)}' /proc/loadavg; do sleep 30; done
[[ -s $RES ]] && what=resumed || what=started
load() { cut -d' ' -f1-3 /proc/loadavg; }

case "$MODE" in

phases)
  # name | order | options
  CONFIGS=(
    "pa_p1|1|-pa -r 3 -src 0" "pa_p2|2|-pa -r 3 -src 0" "pa_p3|3|-pa -r 3 -src 0" "pa_p4|4|-pa -r 3 -src 0"
    "pa_p3_src1|3|-pa -r 3 -src 1"
    "sparse_p1|1|-no-pa -r 2 -src 0" "sparse_p2|2|-no-pa -r 2 -src 0"
    "sparse_p3|3|-no-pa -r 2 -src 0" "sparse_p4|4|-no-pa -r 2 -src 0"
  )
  echo "# quad_bench phases, $what $(date), CPU $CPU, rounds $ROUNDS, load $(load)" | tee -a "$RES"
  for round in $(seq 1 "$ROUNDS"); do
    for cfg in "${CONFIGS[@]}"; do
      IFS='|' read -r name p opts <<< "$cfg"
      for arm in gxx rcbase annotated; do
        # Round 1 also writes each solution vector, so the summary can report
        # the largest pointwise difference between rcbase and annotated.
        dump=(); [[ $round == 1 ]] && dump=(-dump "$RUN/${name}_${arm}.txt")
        line=$(taskset -c "$CPU" "$B/quad_bench_$arm" -p "$p" $opts "${dump[@]}" 2>&1 \
               | grep -E "^points|^TIME|^CHECK" | tr '\n' ' ')
        echo "round $round config $name arm $arm $line" | tee -a "$RES"
      done
    done
  done
  echo "# load at end: $(load)" | tee -a "$RES"
  python3 -I "$HERE/summarize_phases.py" "$RES" "$RUN" | tee -a "$RES"
  ;;

examples)
  QB=(
    "pa_p1|-p 1 -pa -r 3 -src 0" "pa_p2|-p 2 -pa -r 3 -src 0"
    "pa_p3|-p 3 -pa -r 3 -src 0" "pa_p4|-p 4 -pa -r 3 -src 0"
    "pa_p3_src1|-p 3 -pa -r 3 -src 1"
    "sparse_p1|-p 1 -no-pa -r 2 -src 0" "sparse_p2|-p 2 -no-pa -r 2 -src 0"
    "sparse_p3|-p 3 -no-pa -r 2 -src 0" "sparse_p4|-p 4 -no-pa -r 2 -src 0"
  )
  EX1=(
    "fichera_pa_p1|-m $DATA/fichera.mesh -o 1 -pa" "fichera_pa_p2|-m $DATA/fichera.mesh -o 2 -pa"
    "fichera_pa_p3|-m $DATA/fichera.mesh -o 3 -pa" "fichera_pa_p4|-m $DATA/fichera.mesh -o 4 -pa"
    "beam_pa_p2|-m $DATA/beam-hex.mesh -o 2 -pa"   "beam_pa_p3|-m $DATA/beam-hex.mesh -o 3 -pa"
    "fichera_sparse_p2|-m $DATA/fichera.mesh -o 2" "fichera_sparse_p3|-m $DATA/fichera.mesh -o 3"
  )
  EX26=(
    "fichera|-m $DATA/fichera.mesh" "fichera_gr1|-m $DATA/fichera.mesh -gr 1"
    "beam_gr1|-m $DATA/beam-hex.mesh -gr 1" "fichera_or3|-m $DATA/fichera.mesh -or 3"
  )
  EX14=(
    "fichera_pa_p1|-m $DATA/fichera.mesh -r 3 -o 1 -pa" "fichera_pa_p2|-m $DATA/fichera.mesh -r 3 -o 2 -pa"
    "fichera_pa_p3|-m $DATA/fichera.mesh -r 3 -o 3 -pa" "fichera_pa_p4|-m $DATA/fichera.mesh -r 3 -o 4 -pa"
    "beam_pa_p3|-m $DATA/beam-hex.mesh -r 3 -o 3 -pa"   "fichera_sparse_p2|-m $DATA/fichera.mesh -r 3 -o 2"
  )
  BENCHES="${BENCHES:-quad_bench ex1 ex26 ex14}"
  # Whether a measurement is already in the results file.
  have() { grep -q "^round $1 bench $2 config $3 lib $4 arm $5 \(TIME\|wall [0-9]\)" "$RES" 2>/dev/null; }
  exe() { [[ $2 == native ]] && echo "$B/$1_$3" || echo "$B/$1_$3_noarch"; }
  # Runs one program in its own directory; prints wall time and iterations.
  timed() {
    local dir=$1; shift
    mkdir -p "$dir"
    local out; out=$(cd "$dir" && /usr/bin/time -f "WALL %e" taskset -c "$CPU" "$@" -no-vis 2>&1)
    echo "wall $(grep -o 'WALL [0-9.]*' <<< "$out" | cut -d' ' -f2) iterations $(grep -c 'Iteration :' <<< "$out")"
  }
  echo "# examples, $what $(date), CPU $CPU, rounds $ROUNDS, benches $BENCHES, load $(load)" | tee -a "$RES"
  for round in $(seq 1 "$ROUNDS"); do
    ran=0
    [[ " $BENCHES " == *" quad_bench "* ]] && qb=("${QB[@]}") || qb=()
    for cfg in ${qb[@]+"${qb[@]}"}; do
      IFS='|' read -r name opts <<< "$cfg"
      for lib in native noarch; do for arm in rcbase annotated; do
        have $round quad_bench $name $lib $arm && continue; ran=1
        dump=(); [[ $round == 1 ]] && dump=(-dump "$RUN/qb_${name}_${lib}_${arm}.txt")
        line=$(taskset -c "$CPU" "$(exe quad_bench $lib $arm)" $opts "${dump[@]}" 2>&1 | grep -E "^TIME" | tr '\n' ' ')
        echo "round $round bench quad_bench config $name lib $lib arm $arm $line" | tee -a "$RES"
      done; done
    done
    for prog in $BENCHES; do
      case $prog in ex1) cfgs=("${EX1[@]}") ;; ex26) cfgs=("${EX26[@]}") ;; ex14) cfgs=("${EX14[@]}") ;; *) continue ;; esac
      for cfg in "${cfgs[@]}"; do
        IFS='|' read -r name opts <<< "$cfg"
        for lib in native noarch; do for arm in rcbase annotated; do
          have $round $prog $name $lib $arm && continue; ran=1
          line=$(timed "$RUN/$prog/$name/$lib/$arm" "$(exe $prog $lib $arm)" $opts)
          echo "round $round bench $prog config $name lib $lib arm $arm $line" | tee -a "$RES"
        done; done
      done
    done
    [[ $ran == 1 ]] && echo "# load after round $round: $(load)" | tee -a "$RES"
  done
  python3 -I "$HERE/summarize_examples.py" "$RES" "$RUN" | tee -a "$RES"
  ;;

abs-l1-jacobi|mg-abs-l1-jacobi)
  MESH="$DATA/ref-cube.mesh"
  # name|ranks|options
  if [[ $MODE == abs-l1-jacobi ]]; then
    # -pc 1 is the miniapp's default (|A| 1 from AbsMult), -pc 2 the element
    # L(p,q)-Jacobi diagonal.
    CFGS=(
      "np1_p1_pc1|1|-rs 5 -o 1 -pc 1" "np1_p1_pc2|1|-rs 5 -o 1 -pc 2"
      "np1_p2_pc1|1|-rs 5 -o 2 -pc 1" "np1_p2_pc2|1|-rs 5 -o 2 -pc 2"
      "np1_p3_pc1|1|-rs 5 -o 3 -pc 1" "np1_p3_pc2|1|-rs 5 -o 3 -pc 2"
      "np1_p4_pc1|1|-rs 5 -o 4 -pc 1" "np1_p4_pc2|1|-rs 5 -o 4 -pc 2"
      "np1_p2_pc1_kershaw|1|-rs 5 -o 2 -pc 1 -Ky 0.3 -Kz 0.3"
      "np8_p2_pc1|8|-rs 5 -rp 1 -o 2 -pc 1" "np8_p2_pc2|8|-rs 5 -rp 1 -o 2 -pc 2"
      "np8_p3_pc1|8|-rs 5 -rp 1 -o 3 -pc 1" "np8_p3_pc2|8|-rs 5 -rp 1 -o 3 -pc 2"
    )
  else
    # -gl geometric levels, -ol order levels (each doubles the order). Every
    # level's smoother is the |A| 1 Jacobi from AbsMult.
    CFGS=(
      "np1_gl2_p1|1|-rs 3 -o 1 -gl 2 -ol 1" "np1_gl2_p2|1|-rs 3 -o 2 -gl 2 -ol 1"
      "np1_gl2_ol2_p4|1|-rs 3 -o 1 -gl 2 -ol 2" "np1_gl2_ol3_p8|1|-rs 2 -o 1 -gl 2 -ol 3"
      "np1_gl2_p1_kershaw|1|-rs 3 -o 1 -gl 2 -ol 1 -Ky 0.3 -Kz 0.3"
      "np8_gl2_p1|8|-rs 3 -rp 1 -o 1 -gl 2 -ol 1" "np8_gl2_p2|8|-rs 3 -rp 1 -o 2 -gl 2 -ol 1"
    )
  fi
  have() { grep -q "^round $1 config $2 arm $3 wall [0-9]" "$RES" 2>/dev/null; }
  echo "# $MODE, $what $(date), CPU $CPU / $CPUS8, rounds $ROUNDS, load $(load)" | tee -a "$RES"
  for round in $(seq 1 "$ROUNDS"); do
    for cfg in "${CFGS[@]}"; do
      IFS='|' read -r name np opts <<< "$cfg"
      cpus=$CPU; [[ $np == 8 ]] && cpus=$CPUS8
      # Alternate which arm runs first, so neither always runs second.
      arms="rcbase annotated"; (( round % 2 == 0 )) && arms="annotated rcbase"
      for arm in $arms; do
        have $round $name $arm && continue
        dir="$RUN/$name/$arm"; mkdir -p "$dir"
        out=$(cd "$dir" && /usr/bin/time -f "WALL %e" mpirun -np $np --cpu-set $cpus --bind-to core \
                "$B/${MODE}_$arm" -m $MESH $opts -no-vis 2>&1)
        echo "round $round config $name arm $arm wall $(grep -o 'WALL [0-9.]*' <<< "$out" | cut -d' ' -f2)" \
             "iterations $(grep -c 'Iteration :' <<< "$out")" \
             "error $(grep -o 'L^2} = [-+0-9.e]*' <<< "$out" | cut -d' ' -f3)" | tee -a "$RES"
      done
    done
    echo "# load after round $round: $(load)" | tee -a "$RES"
  done
  python3 -I - "$RES" <<'EOF' | tee -a "$RES"
import re, statistics as st, sys
from collections import defaultdict
t, its, err = defaultdict(list), {}, {}
for l in open(sys.argv[1]):
    m = re.match(r"round \d+ config (\S+) arm (\S+) wall ([0-9.]+) iterations (\d+) error (\S*)", l)
    if m:
        t[m[1], m[2]].append(float(m[3])); its[m[1], m[2]] = m[4]; err[m[1], m[2]] = m[5]
print("\n# medians (s), wall time of the run; speedup = rcbase / annotated")
print(f"{'config':20s} {'rcbase':>8s} {'annot':>8s} {'speedup':>8s}  iterations (rc/annot)  L2 error (rc/annot)")
for c in dict.fromkeys(k[0] for k in t):
    r, a = st.median(t[c, "rcbase"]), st.median(t[c, "annotated"])
    print(f"{c:20s} {r:8.2f} {a:8.2f} {r / a:7.2f}x  {its[c, 'rcbase']:>5s}/{its[c, 'annotated']:<5s}"
          f"             {err[c, 'rcbase']}/{err[c, 'annotated']}")
EOF
  ;;
esac
