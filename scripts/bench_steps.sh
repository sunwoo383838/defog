#!/bin/bash
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); OUT=$ROOT/runs/bench; P=${PYTHON:-python}
tag=$1; shift; mkdir -p $OUT
cd $ROOT/src
(while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done) > $OUT/$tag.mem &
mp=$!
t0=$(date +%s)
PYTHONUNBUFFERED=1 $P main.py general.wandb=disabled train.save_model=False train.max_steps=200 \
  general.check_val_every_n_epochs=100000 general.sample_every_val=100000000 \
  hydra.run.dir=$OUT/$tag "$@" > $OUT/$tag.log 2>&1
ec=$?; kill $mp
echo "$tag exit=$ec wall=$(( $(date +%s)-t0 ))s peakMiB=$(sort -n $OUT/$tag.mem | tail -1)" | tee -a $OUT/summary.txt
