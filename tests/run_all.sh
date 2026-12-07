#!/bin/bash
set -e
P=${PYTHON:-python}; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=
for t in tests/test_a_baseline_equivalence.py tests/test_b_permutation.py tests/test_c_onthefly_vs_oracle.py tests/test_d_oracle_sampling.py; do
  $P $t 2>&1 | grep -E "^\[[abcd]\]|PASSED|Error|assert"
done
