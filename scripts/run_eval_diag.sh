#!/bin/bash
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd); P=${PYTHON:-python}
ds=$1; cond=$2; seed=$3; step=$4; mode=$5; T=${6:-100}; F=${7:-10}
case $cond in B) comm=oracle;; C) comm=onthefly;; *) exit 2;; esac
case $ds in sbm) bs=16;; planar) bs=32;; *) exit 2;; esac
RUN=$ROOT/runs/${ds}_${cond}_s${seed}
CKPT=$RUN/train/checkpoints/${ds}_${cond}_s${seed}/step=${step}.ckpt
OUT=$RUN/diag_sample_${mode}_step${step}_T${T}_f${F}
test -f $CKPT
mkdir -p $OUT
cd $ROOT/src
t0=$(date +%s)
PYTHONUNBUFFERED=1 $P main.py +experiment=${ds}_small dataset=$ds \
  general.name=${ds}_${cond}_s${seed}_diag_${mode} train.seed=$seed model.community=$comm \
  model.sample_community=$mode model.louvain_workers=16 general.dump_partitions=True \
  train.batch_size=$bs general.test_only="'$CKPT'" \
  general.final_model_samples_to_generate=40 general.num_sample_fold=$F \
  general.final_model_samples_to_save=0 general.final_model_chains_to_save=0 \
  hydra.run.dir=$OUT sample.sample_steps=$T 2>&1 | awk '{ print systime(), $0; fflush() }' > $OUT/eval.log && rc=0 || rc=$?
echo "{\"step\": $step, \"wall_s\": $(( $(date +%s) - t0 )), \"rc\": $rc}" > $OUT/time.json
exit $rc
