#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd); P=${PYTHON:-python}
ds=$1; cond=$2; seed=$3; shift 3
RUN=$ROOT/runs/${ds}_${cond}_s${seed}
until grep -q "^exit" $RUN/train/time.txt 2>/dev/null; do sleep 30; done
rc=$(awk '/^exit/{print $2}' $RUN/train/time.txt | tail -1)
if [ "$rc" != 0 ]; then echo "training failed (exit $rc); evaluation not started $(date -Is)" > $RUN/eval_skipped; exit 1; fi
for st in "$@"; do $ROOT/scripts/run_eval.sh $ds $cond $seed $st; done
cd $ROOT && $P analysis/eval_report.py ${ds}_${cond}_s${seed} > $RUN/eval_report.txt 2>&1
REF=$ROOT/runs/diag_precision/${ds}_${cond}_s${seed}_fp16run_score_stats.json
if [ -f $REF ]; then refargs=(--ref $REF "failed fp16 run (5k, 10k)"); else refargs=(); fi
$P analysis/score_stats_report.py ${ds}_${cond}_s${seed} "${refargs[@]}" > $RUN/score_stats_report.txt 2>&1
echo done > $RUN/eval_done
