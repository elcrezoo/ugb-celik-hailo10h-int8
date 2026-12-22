#!/bin/bash
# Runs the Hailo-10H evaluations for seeds 0, 1, 2 one after another on the Pi.
# Seed 0 may already be running (started by hand); seed 2 waits for its HEFs.
cd ~/ugb/scripts
log=~/ugb/results/queue.log
echo "queue start $(date +%T)" >> $log
for s in 0 1 2; do
  if grep -q "hailo_test_s$s.csv" ~/ugb/results/hailo_s$s.log 2>/dev/null; then echo "seed $s already done" >> $log; continue; fi
  while pgrep -f "eval_hailo.py --seeds $s " >/dev/null; do sleep 20; done      # already running
  if grep -q "hailo_test_s$s.csv" ~/ugb/results/hailo_s$s.log 2>/dev/null; then echo "seed $s done (was running)" >> $log; continue; fi
  until [ -f ~/ugb/hef/yolo11n_s${s}_clean.hef ] && [ -f ~/ugb/hef/yolo11n_s${s}_mixed.hef ]; do sleep 30; done
  echo "seed $s start $(date +%T)" >> $log
  ../.venv/bin/python eval_hailo.py --seeds $s --out hailo_test_s$s.csv --dets > ~/ugb/results/hailo_s$s.log 2>&1
  echo "seed $s exit $? $(date +%T)" >> $log
done
echo "queue done $(date +%T)" >> $log
touch ~/ugb/results/PI_DONE
