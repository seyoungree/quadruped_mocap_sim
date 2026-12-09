#!/usr/bin/env bash
# Evaluate + render every new checkpoint of a running train_smal.py job (uses the same SMAL_* env vars as the training run).
#   SMAL_NOTAIL=1 SMAL_SUBSTEPS=5 nohup ./watch_ckpt.sh runs/ppo_dog_s0 > runs/ppo_dog_s0.watch.log 2>&1 &
#   tail -f runs/ppo_dog_s0.watch.log        # one line per checkpoint: falls, speed vs ref, pelvis height vs ref
#   videos: runs/ppo_dog_s0/videos/chunk_<k>.mp4
run=$1; last=""; mkdir -p "$run/videos"
while true; do
  pkl=$(ls -t "$run"/*_saved.pkl 2>/dev/null | head -1)
  if [ -n "$pkl" ]; then
    m=$(stat -c %Y "$pkl"); sleep 20
    if [ "$m" = "$(stat -c %Y "$pkl")" ] && [ "$m" != "$last" ]; then          # file stopped changing and is new
      last=$m; k=$(($(wc -l < "$run/progress.csv" 2>/dev/null || echo 1) - 1)); tag="chunk_$k"
      python -I eval_mjx.py "$run" --tag "$tag" 2>&1 | grep -E "MJX eval|commanded|smoothness|per-clip|   clip|saved episode|Error|error"
      python -I render_skinned.py "$run/eval_mjx_qpos_$tag.npy" dog "$run/videos/$tag.mp4" 50 2>&1 | grep -E "wrote|Error|error"
    fi
  fi
  sleep 60
  if ! pgrep -f "train_smal.py.*$run" > /dev/null; then [ -n "$done" ] && { echo "training finished"; break; }; done=1; fi     # one extra pass to catch the final checkpoint
done
