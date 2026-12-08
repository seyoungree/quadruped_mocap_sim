#!/usr/bin/env bash
# Run a training job in the background with unbuffered output in runs/<name>.log (survives ssh/tmux disconnects).
#   SMAL_NOTAIL=1 SMAL_SUBSTEPS=5 ./run_logged.sh fast dog --algo ppo --steps 4e6 --chunks 8 --envs 2048
# then:  tail -f runs/fast.log
set -e
name=$1; shift
mkdir -p runs
PYTHONUNBUFFERED=1 nohup python -I train_smal.py "$@" --out "runs/$name" > "runs/$name.log" 2>&1 &
echo "pid $!  ->  runs/$name.log   (tail -f runs/$name.log)"
