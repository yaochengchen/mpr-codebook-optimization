#!/usr/bin/env bash
# Revision campaign for the IEEE Access resubmission.
#
#   bash revision/run_revision.sh quick                 # tests + CPU smoke test of every script (foreground)
#   bash revision/run_revision.sh gputest               # GPU checks of the CUDA-graph / Triton code
#   bash revision/run_revision.sh start --set pu1 --gpus 0,1,2,3   # tests, then the campaign in the background
#   bash revision/run_revision.sh status                # progress + ETA
#   bash revision/run_revision.sh stop                  # stop everything (finished jobs are kept)
#
# Anything after "start" / "quick" is passed to run_revision.py (--set, --gpus, --only, --skip_timing).
# Results: revision/results (override: MPR_RESULTS=/path bash revision/run_revision.sh start)
# Restarting resumes: finished jobs are skipped, interrupted ones rerun.
cd "$(dirname "$0")"
JOBS='python[0-9.]* (-u )?r[0-9]+_[a-z0-9_]+\.py'

stop_all() {
  pkill -f 'run_revision\.py' 2>/dev/null
  pkill -f -- "$JOBS" 2>/dev/null
  sleep 3
  pkill -9 -f -- "$JOBS" 2>/dev/null
}

case "${1:-}" in
  quick)
    set -e
    python test_revision.py
    export MPR_RESULTS="$PWD/results_quick"
    rm -rf "$MPR_RESULTS"
    python -u run_revision.py --quick "${@:2}"
    echo
    echo "smoke test finished; look for failed jobs above and in $MPR_RESULTS/logs"
    exit 0 ;;
  gputest)
    python test_revision.py --gpu; exit $? ;;
  stop)
    stop_all; echo "stopped."; exit 0 ;;
  status)
    export MPR_RESULTS="${MPR_RESULTS:-$PWD/results}"
    cat "$MPR_RESULTS/status.txt" 2>/dev/null || echo "no status yet"
    echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
    exit 0 ;;
  start) ;;
  *) echo "usage: bash revision/run_revision.sh [quick|gputest|start|status|stop] [run_revision.py options]"; exit 1 ;;
esac

export MPR_RESULTS="${MPR_RESULTS:-$PWD/results}"
if pgrep -f 'run_revision\.py' >/dev/null; then
  echo "already running -> bash revision/run_revision.sh status"; exit 1
fi
if pgrep -f 'run_access_v2\.py|run_campaign\.py' >/dev/null; then
  echo "WARNING: an old campaign is still running; the timing phase must run on an idle machine."
  echo "stop it first (bash run_access_v2.sh stop) and start again."; exit 1
fi
set -e
python test_revision.py
mkdir -p "$MPR_RESULTS"
nohup python -u run_revision.py "${@:2}" > "$MPR_RESULTS/scheduler.log" 2>&1 &
sleep 8
head -6 "$MPR_RESULTS/scheduler.log"
echo
echo "running in the background. Progress:"
echo "  bash revision/run_revision.sh status"
echo "  tail -f $MPR_RESULTS/scheduler.log"
