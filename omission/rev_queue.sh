#!/usr/bin/env bash
# Revision runs (Paper 2, Dec 2026). Detached; a guard kills this user's youngest omission.run job if memory is low.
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
export OMISSION_DATASET=HI-Small
( nice -n 10 $PY -W ignore -m omission.run x13 > logs/rev_x13.out 2>&1
  nice -n 10 $PY -W ignore -m omission.run x5b --models lomax operations > logs/rev_x5b_b.out 2>&1 ) &
nice -n 10 $PY -W ignore -m omission.run x5b --models exponential lognormal > logs/rev_x5b_a.out 2>&1 &
OMISSION_DATASET=LI-Small nice -n 10 $PY -W ignore -m omission.run x1 x4 x4exact x5 x2 > logs/rev_LISmall.out 2>&1 &
wait $(jobs -p | grep -v "^$GUARD$")
OMISSION_DATASET=HI-Medium nice -n 10 $PY -W ignore -m omission.run x1 x4 x4exact x5 x2 > logs/rev_HIMedium.out 2>&1
kill $GUARD
echo "$(date '+%F %T') queue done" >> logs/rev_guard.out
