#!/bin/bash
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd); P=${PYTHON:-python}
ds=$1; cond=$2; seed=$3
xf=()
case $cond in A) comm=none;; B) comm=oracle;; C) comm=onthefly;; D) comm=feature;;
  AnoX) comm=none; xf=(model.extra_features=null);; CnoX) comm=onthefly; xf=(model.extra_features=null);;
  DnoX) comm=feature; xf=(model.extra_features=null);; *) exit 2;; esac
case $ds in sbm) bs=16; steps=25000;; planar) bs=32; steps=50000;; *) exit 2;; esac
workers=0; [ $comm != none ] && workers=16
OUT=$ROOT/runs/${ds}_${cond}_s${seed}/train
mkdir -p $OUT
cd $ROOT/src
echo "start $(date -Is)" > $OUT/time.txt
PYTHONUNBUFFERED=1 $P main.py +experiment=${ds}_small dataset=$ds \
  general.name=${ds}_${cond}_s${seed} train.seed=$seed model.community=$comm model.louvain_workers=$workers \
  train.batch_size=$bs train.max_steps=$steps train.ckpt_every_n_steps=5000 \
  general.check_val_every_n_epochs=100000 general.sample_every_val=100000000 \
  "${xf[@]}" hydra.run.dir=$OUT > $OUT/train.log 2>&1 && rc=0 || rc=$?
echo "exit $rc end $(date -Is)" >> $OUT/time.txt
exit $rc
