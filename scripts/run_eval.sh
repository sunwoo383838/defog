#!/bin/bash
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd); P=${PYTHON:-python}
ds=$1; cond=$2; seed=$3; step=$4; T=${5:-}; F=${6:-5}
xf=()
case $cond in A) comm=none;; B) comm=oracle;; C) comm=onthefly;; D) comm=feature;;
  AnoX) comm=none; xf=(model.extra_features=null);; CnoX) comm=onthefly; xf=(model.extra_features=null);;
  DnoX) comm=feature; xf=(model.extra_features=null);; *) exit 2;; esac
case $ds in sbm) bs=16;; planar) bs=32;; *) exit 2;; esac
workers=0; [ $comm != none ] && workers=16
RUN=$ROOT/runs/${ds}_${cond}_s${seed}
CKPT=$RUN/train/checkpoints/${ds}_${cond}_s${seed}/step=${step}.ckpt
OUT=$RUN/eval_step${step}; extra=()
if [ -n "$T" ]; then OUT=${OUT}_T${T}_f${F}; extra=(sample.sample_steps=$T); fi
test -f $CKPT
mkdir -p $OUT
cd $ROOT/src
t0=$(date +%s)
PYTHONUNBUFFERED=1 $P main.py +experiment=${ds}_small dataset=$ds \
  general.name=${ds}_${cond}_s${seed}_eval${step} train.seed=$seed model.community=$comm model.louvain_workers=$workers \
  train.batch_size=$bs general.test_only="'$CKPT'" \
  general.final_model_samples_to_generate=40 general.num_sample_fold=$F \
  general.final_model_samples_to_save=0 general.final_model_chains_to_save=0 \
  hydra.run.dir=$OUT "${xf[@]}" "${extra[@]}" 2>&1 | awk '{ print systime(), $0; fflush() }' > $OUT/eval.log
echo "{\"step\": $step, \"wall_s\": $(( $(date +%s) - t0 ))}" > $OUT/time.json
