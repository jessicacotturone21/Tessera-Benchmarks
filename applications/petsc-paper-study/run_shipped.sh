#!/usr/bin/env bash
# Second pass (3 Nov 2026): headline baseline = PETSc's files as shipped.
# check (all five arms) -> time (manual vs shipped_tessera, same shuffled rounds) -> equal accuracy (same two arms).
#   setsid nohup ./run_shipped.sh > results/log_shipped.txt 2>&1 &
cd "$(dirname "$0")" || exit 1
echo "$(date) check";  ./study.py check > results/log_check_shipped.txt 2>&1
echo "$(date) time";   ./study.py time --reps 10 --big-reps 5 --arms manual,shipped_tessera > results/log_time_shipped.txt 2>&1
echo "$(date) equal";  ./study.py equal --reps 5 --tiers 40k,160k --arms manual,shipped_tessera > results/log_equal_shipped.txt 2>&1
echo "$(date) all measurements finished" | tee results/DONE_shipped
