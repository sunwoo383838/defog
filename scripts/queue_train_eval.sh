#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd); P=${PYTHON:-python}
T=$1; shift
for spec in "$@"; do
  IFS=: read ds cond seed <<< "$spec"
  run=${ds}_${cond}_s${seed}; RUN=$ROOT/runs/$run
  case $ds in sbm) steps=25000;; planar) steps=50000;; esac
  echo "$(date -Is) train $run"
  $ROOT/scripts/run_train.sh $ds $cond $seed; rc=$?
  if [ $rc != 0 ]; then
    echo "training failed (exit $rc); evaluation not started $(date -Is)" > $RUN/eval_skipped
    echo "$(date -Is) $run training failed rc=$rc"; continue
  fi
  echo "$(date -Is) eval $run step $steps T=$T"
  $ROOT/scripts/run_eval.sh $ds $cond $seed $steps $T 10; erc=$?
  echo "exit $erc end $(date -Is)" > $RUN/eval_step${steps}_T${T}_f10/eval_exit.txt
  (cd $ROOT && $P analysis/score_stats_report.py $run > $RUN/score_stats_report.txt 2>&1)
  echo "$(date -Is) $run done (eval rc=$erc)"
done
