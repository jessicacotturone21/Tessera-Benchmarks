#!/usr/bin/env bash
# Finishes the study if the Claude Code session that started it goes away.
#   setsid nohup ./finish_detached.sh <pid of 'study.py time'> > results/log_finish.txt 2>&1 &
# Waits for the running timing pass; if it was killed before finishing, re-times the programs it
# did not finish; then runs the equal-accuracy pass unless the original chain is already running it.
# Writes results/DONE at the end.
cd "$(dirname "$0")" || exit 1
TIME_PID=$1
echo "$(date) waiting for timing pass (pid $TIME_PID)"
while kill -0 "$TIME_PID" 2>/dev/null; do sleep 30; done
sleep 15

if ! grep -q '^wrote' results/log_time.txt; then
  # Killed partway. A program is finished when its last block (640k, round 5) has all 4 arms.
  missing=$(python3 - <<'EOF'
import csv, glob
f = sorted(glob.glob("results/time_*.csv"))[-1]
rows = [r for r in csv.DictReader(l for l in open(f) if not l.startswith("#"))]
todo = [p for p in ("bench", "ex2", "ex54", "ex55", "ex56")
        if sum(1 for r in rows if r["program"] == p and r["tier"] == "640k" and r["round"] == "5") < 3]
print(",".join(todo))
EOF
)
  echo "$(date) timing pass did not finish; re-timing: $missing"
  [[ -n $missing ]] && ./study.py time --reps 10 --big-reps 5 --only "$missing" > results/log_time_resume.txt 2>&1
fi

if pgrep -f 'study.py equal' > /dev/null; then
  echo "$(date) original chain is running the equal-accuracy pass; waiting for it"
  while pgrep -f 'study.py equal' > /dev/null; do sleep 30; done
elif ! grep -q '^wrote' results/log_equal.txt 2>/dev/null; then
  echo "$(date) running the equal-accuracy pass"
  ./study.py equal --reps 5 --tiers 40k,160k > results/log_equal.txt 2>&1
fi
echo "$(date) all measurements finished" | tee results/DONE
