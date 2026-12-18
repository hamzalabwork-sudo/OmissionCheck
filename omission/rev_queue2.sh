#!/usr/bin/env bash
# Revision runs, second queue (Dec 2026): LI-Small detection (stopped by the memory guard) and HI-Medium.
cd ~/omission_ml/repo
mkdir -p logs
PY=~/omission_ml/venv/bin/python
( while true; do
    avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
    if [ "$avail" -lt 12 ]; then
      pid=$(pgrep -n -u "$USER" -f "omission.run")
      [ -n "$pid" ] && kill "$pid" && echo "$(date '+%F %T') avail ${avail}G: killed $pid" >> logs/rev_guard.out
      sleep 30
    fi
    sleep 5
  done ) &
GUARD=$!
OMISSION_DATASET=LI-Small nice -n 10 $PY -W ignore -m omission.run x2 > logs/rev_LISmall_x2.out 2>&1 &
sleep 60
OMISSION_DATASET=HI-Medium nice -n 10 $PY -W ignore -m omission.run x1 x4 x4exact x5 x2 > logs/rev_HIMedium.out 2>&1 &
wait $(jobs -p | grep -v "^$GUARD$")
kill $GUARD
echo "$(date '+%F %T') queue2 done" >> logs/rev_guard.out
